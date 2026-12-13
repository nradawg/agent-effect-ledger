/**
 * The window between intent and result, which nothing local can close.
 *
 * Write the intent, perform the effect, write the result. Crash between
 * the first and the third and the ledger wakes up holding an intent with
 * no result — and there is no way, from inside this process, to tell
 * whether the email went out.
 *
 * Both defaults are wrong:
 *
 *   Retry it, and every crash after a successful send duplicates.
 *   Skip it, and every crash before one loses the send silently.
 *
 * So this module does neither. It asks the tool — the only party that can
 * know — and if the tool cannot say, it refuses to guess and surfaces the
 * effect for a human. An unresolved effect is a bad outcome; an
 * unresolved effect reported as success is a worse one.
 */

import { LedgerError, hashArgs } from './key.js';

export type EffectStatus = 'intent' | 'done' | 'failed';

export interface EffectRecord {
  key: string;
  status: EffectStatus;
  tool: string;
  argsHash: string;
  /** Present when status is 'done'. */
  result?: unknown;
  /** Present when status is 'failed'. */
  error?: string;
  /** How many times an intent has been written for this key. */
  attempts: number;
  /**
   * Fencing token of whoever currently holds the claim.
   *
   * Settling and discarding are conditional on it, so a caller that
   * stalled long enough for its lease to lapse cannot come back and
   * overwrite the record a newer claim is working on.
   */
  owner?: string;
  /** Epoch ms after which the claim is considered abandoned. */
  leaseUntil?: number;
}

export interface ClaimResult {
  /** The record now in the store — this attempt's, or the one that beat it. */
  record: EffectRecord;
  /** True when THIS caller wrote the intent and owns performing the effect. */
  won: boolean;
  /** The fencing token, when this caller won. */
  token?: string;
}

export interface ClaimOptions {
  /** How long this attempt's claim stays valid, in ms. */
  leaseMs: number;
  /** Clock, injectable so tests do not have to sleep. */
  now: number;
}

export interface LedgerStore {
  /**
   * Write an intent for `key` if no record exists, and report what is
   * there either way. This must be atomic.
   *
   * Read-then-write in the caller is two operations with a gap: two
   * workers replaying the same run both see nothing, both write an
   * intent, and both send. `INSERT … ON CONFLICT DO NOTHING RETURNING *`
   * is the shape; so is a conditional put. A loop is not.
   */
  claim(
    intent: Omit<EffectRecord, 'attempts' | 'owner' | 'leaseUntil'>,
    options: ClaimOptions,
  ): Promise<ClaimResult>;
  /**
   * Replace a record, only if `token` still holds the claim.
   *
   * Implementations MUST refuse to move a record out of 'done'. A
   * completed write whose acknowledgement was lost gets retried, and a
   * retry that is allowed to demote a record to 'failed' erases a result
   * the caller already received.
   */
  settle(record: EffectRecord, token: string): Promise<void>;
  /** Remove a record, only if `token` still holds the claim. */
  discard(key: string, token: string): Promise<void>;
  /**
   * Take over a record whose claim has lapsed, minting a NEW token.
   *
   * Reconciling under the previous owner's token fences nothing: the
   * stalled worker holds that same token and can settle over whatever the
   * reconciliation concluded. Takeover has to invalidate it, which means
   * the store mints the replacement — atomically, so two reconcilers
   * cannot both believe they own the record.
   *
   * Returns undefined when there is nothing to take: no record, a lease
   * still running, or an effect already done.
   */
  takeover(key: string, options: ClaimOptions): Promise<{ record: EffectRecord; token: string } | undefined>;
  /**
   * Operator escape hatch: replace or remove a record unconditionally.
   *
   * Every other write is fenced and monotonic. This one is not, because a
   * human resolving a stuck effect needs to be able to say what happened
   * regardless of what the ledger believes.
   */
  override(key: string, record: EffectRecord | undefined, expectAttempts?: number): Promise<void>;
  get(key: string): Promise<EffectRecord | undefined>;
}

/**
 * What a tool knows about an effect it was interrupted in the middle of.
 *
 * `performed` must carry the result, because the caller is about to
 * receive it as though the effect had just run.
 */
export type Reconciliation =
  | { state: 'performed'; result: unknown }
  | {
      state: 'not-performed';
      /**
       * And it CANNOT arrive later.
       *
       * Plain `not-performed` is a statement about the provider's records
       * right now, which is weaker than it sounds: a client timeout can
       * reject while the request is still queued on the far side, so the
       * probe truthfully reports nothing and the request lands a second
       * later. Set this only when the window is closed — the request id
       * was rejected, the idempotency window expired, the connection was
       * never established.
       */
      certain?: boolean;
    }
  | { state: 'unknown' };

export interface ManualOptions {
  /**
   * Proceed even against a live claim or a completed record.
   *
   * Named to be uncomfortable, because it can duplicate an effect that is
   * happening right now.
   */
  force?: boolean;
}

export interface LedgerOptions {
  /**
   * How long a claim is honoured before another caller may reconcile it.
   *
   * Too short and a slow provider call gets reconciled out from under
   * itself; too long and a crashed worker blocks the key. It should
   * exceed the tool's worst-case latency, not its median.
   */
  leaseMs?: number;
  /** How long to wait for an in-flight claim to finish before giving up. */
  waitMs?: number;
  /** Poll interval while waiting. */
  pollMs?: number;
  /** Clock, injectable for tests. */
  clock?: () => number;
}

/** Thrown when another caller holds the claim and did not finish in time. */
export class EffectInFlightError extends LedgerError {
  constructor(readonly record: EffectRecord) {
    super(
      `Effect ${record.key} (${record.tool}) is being performed by another caller whose claim ` +
        `runs to ${new Date(record.leaseUntil ?? 0).toISOString()}. Retry after that, or wait ` +
        'longer — starting a second attempt now would duplicate it.',
      'inFlight',
    );
    this.name = 'EffectInFlightError';
  }
}

/**
 * Thrown when the effect happened but recording it did not.
 *
 * The distinction matters: the caller's email WAS sent, and the result is
 * on this error. Treating a storage failure like a tool failure writes a
 * 'failed' record over a completed one and turns a success into an
 * unresolved effect.
 */
export class SettlementError extends LedgerError {
  constructor(
    readonly key: string,
    readonly result: unknown,
    readonly cause: unknown,
  ) {
    super(
      `Effect ${key} was performed successfully but its result could not be recorded. ` +
        'The effect HAS happened — do not retry it; record the result on this error.',
      'settlement',
    );
    this.name = 'SettlementError';
  }
}

export interface EffectSpec<T> {
  /** Names the tool. Recorded, and compared on replay. */
  tool: string;
  /** Hashed into the record and compared on replay. */
  args: unknown;
  /** Runs at most once per key, ever. */
  perform: () => Promise<T>;
  /**
   * Asked when a previous attempt left an intent with no result.
   *
   * The only honest source is the remote side: a provider's idempotency
   * lookup, a message id search, a "did this transfer settle" query. A
   * reconcile that guesses is worse than none, because it launders a
   * coin flip into an answer.
   */
  reconcile?: (record: EffectRecord) => Promise<Reconciliation>;
  /**
   * The tool hands the effect key to the provider as an idempotency key,
   * so a second call with the same key is collapsed on the FAR side.
   *
   * Without this, an abandoned claim can only be retried once the previous
   * performer is known to have stopped — and a lapsed lease does not
   * establish that. A worker paused by GC or a hung socket can still be
   * inside `perform` when its lease expires; a reconcile run at that
   * moment truthfully answers "not performed", because the request has
   * not arrived yet. Retrying on that answer sends twice.
   *
   * A local lease cannot retract a remote call. Only the provider can
   * collapse the duplicate, so only the provider's guarantee unlocks the
   * retry.
   */
  safeToRepeat?: boolean;
}

/**
 * Thrown when an effect's outcome cannot be established.
 *
 * Carries the record so an operator can look the effect up by key in
 * whatever system it targeted.
 */
export class UnresolvedEffectError extends LedgerError {
  constructor(
    readonly record: EffectRecord,
    detail = 'its outcome is unknown',
  ) {
    super(
      `Effect ${record.key} (${record.tool}) was started and ${detail}. ` +
        'Retrying may duplicate it and skipping may lose it, so neither is done ' +
        'automatically — resolve it and call settleManually() or discardManually().',
      'unresolved',
    );
    this.name = 'UnresolvedEffectError';
  }
}

/**
 * Thrown by `perform` to state that the effect definitely did not happen.
 *
 * A validation rejection, a refused connection, a 400. Without this every
 * failure has to be treated as maybe-performed, and a run that fails
 * fast on a typo needs a human to unstick it.
 */
export class EffectNotPerformed extends Error {
  constructor(
    message: string,
    readonly cause?: unknown,
  ) {
    super(message);
    this.name = 'EffectNotPerformed';
  }
}

export class EffectLedger {
  readonly #leaseMs: number;
  readonly #waitMs: number;
  readonly #pollMs: number;
  readonly #clock: () => number;

  constructor(
    private readonly store: LedgerStore,
    options: LedgerOptions = {},
  ) {
    this.#leaseMs = options.leaseMs ?? 30_000;
    this.#waitMs = options.waitMs ?? this.#leaseMs;
    this.#pollMs = options.pollMs ?? 25;
    this.#clock = options.clock ?? Date.now;
  }

  /**
   * Perform `spec` at most once for `key`, across retries and replays.
   *
   * The key comes from a `Causal` context, not from this call — see
   * key.ts for why a step index and an args hash each fail in one
   * direction.
   */
  async once<T>(key: string, spec: EffectSpec<T>): Promise<T> {
    if (typeof key !== 'string' || key.length === 0) {
      throw new LedgerError('An effect needs a key', 'badArgs');
    }
    if (typeof spec?.tool !== 'string' || spec.tool.length === 0) {
      throw new LedgerError(`Effect ${key} has no tool name`, 'badArgs');
    }
    const argsHash = hashArgs(spec.args);

    const claim = await this.store.claim(
      { key, status: 'intent', tool: spec.tool, argsHash },
      { leaseMs: this.#leaseMs, now: this.#clock() },
    );
    const existing = claim.record;
    if (typeof existing?.key !== 'string' || typeof existing.attempts !== 'number') {
      throw new LedgerError(`Store returned a malformed record for ${key}`, 'badStore');
    }

    if (!claim.won) {
      // A record already existed. Whatever it says, this call did not
      // start the effect, and must not start it now.
      this.assertSameEffect(existing, spec.tool, argsHash);
      if (existing.status === 'done') return existing.result as T;
      return this.contend(existing, spec, argsHash);
    }
    if (typeof claim.token !== 'string' || claim.token.length === 0) {
      throw new LedgerError(`Store granted a claim for ${key} without a token`, 'badStore');
    }

    let result: T;
    try {
      result = await spec.perform();
    } catch (error) {
      await this.recordFailure(existing, claim.token, error);
      throw error;
    }

    // Deliberately outside the try above. A storage error here is NOT a
    // tool failure: the effect happened, and writing 'failed' over it
    // would erase a result the caller is about to receive.
    try {
      await this.store.settle(
        { ...existing, status: 'done', result, error: undefined },
        claim.token,
      );
    } catch (cause) {
      throw new SettlementError(key, result, cause);
    }
    return result;
  }

  private async recordFailure(
    record: EffectRecord,
    token: string,
    error: unknown,
  ): Promise<void> {
    if (error instanceof EffectNotPerformed) {
      // The tool asserts nothing reached the far side, so the key is
      // released rather than left to haunt the next replay.
      try {
        await this.store.discard(record.key, token);
      } catch (fenced) {
        // Same as below: the claim was taken over while this attempt was
        // failing. The record is no longer this caller's to release, and
        // the caller is owed the tool's own error, not a fencing one that
        // hides the fact that nothing was sent.
        if (!(fenced instanceof LedgerError) || fenced.code !== 'fenced') throw fenced;
      }
      return;
    }
    // Everything else is maybe-performed. A timeout is the canonical case:
    // the request may well have been processed before the socket gave up.
    // The record stays, and reconcile decides later.
    //
    // The lease goes with it. This caller has stopped trying, so making
    // the next one wait out a lease nobody is using turns a resolvable
    // effect into a stall.
    try {
      await this.store.settle(
        {
          ...record,
          status: 'failed',
          error: error instanceof Error ? error.message : String(error),
          leaseUntil: undefined,
        },
        token,
      );
    } catch (fenced) {
      // The claim moved on while this attempt was failing. Whoever holds
      // it now has a fresher view than this stale failure report, and the
      // caller still gets the original error.
      if (!(fenced instanceof LedgerError) || fenced.code !== 'fenced') throw fenced;
    }
  }

  /**
   * Another caller holds the record. Wait for it, or reconcile it.
   *
   * Reconciling a claim that is still live is how a "safe" ledger sends
   * two emails: the winner is inside `perform`, the provider has not seen
   * the request yet, reconcile truthfully answers "not performed", the
   * loser deletes the record and sends — and then the winner's request
   * arrives too. So a live lease is waited out, never reconciled.
   */
  private async contend<T>(
    record: EffectRecord,
    spec: EffectSpec<T>,
    argsHash: string,
  ): Promise<T> {
    const deadline = this.#clock() + this.#waitMs;
    let current = record;

    while (this.leaseHeld(current) && this.#clock() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, this.#pollMs));
      const seen = await this.store.get(current.key);
      if (!seen) return this.once(record.key, spec);
      // Re-checked every lap, not once on the way in. The record can be
      // discarded and replaced by a different effect under the same key
      // while this loop is asleep, and returning that result would answer
      // a question this caller never asked.
      this.assertSameEffect(seen, spec.tool, argsHash);
      current = seen;
      if (current.status === 'done') return current.result as T;
    }
    if (this.leaseHeld(current)) throw new EffectInFlightError(current);
    return this.resolve(current, spec, argsHash);
  }

  private leaseHeld(record: EffectRecord): boolean {
    return (
      record.status !== 'done' &&
      typeof record.leaseUntil === 'number' &&
      record.leaseUntil > this.#clock()
    );
  }

  /**
   * Decide what to do with an intent or a failure left by an earlier run.
   */
  private async resolve<T>(
    record: EffectRecord,
    spec: EffectSpec<T>,
    argsHash: string,
  ): Promise<T> {
    if (!spec.reconcile) throw new UnresolvedEffectError(record);

    // A fresh token, minted by the store, which invalidates the previous
    // owner's. Reconciling under the stale token fences nothing — the
    // worker that stalled still holds it and can settle over this.
    const taken = await this.store.takeover(record.key, {
      leaseMs: this.#leaseMs,
      now: this.#clock(),
    });
    if (!taken) return this.once(record.key, spec);
    const token = taken.token;

    // The record that came back from takeover is the authoritative one —
    // an override or another attempt can have replaced the key between
    // the claim and now, and reconciling the OLD snapshot would settle a
    // different effect with this one's conclusion.
    this.assertSameEffect(taken.record, spec.tool, argsHash);

    const verdict = await spec.reconcile(taken.record);
    if (verdict?.state === 'performed') {
      // Spread the taken record, not the stale one. Writing the old
      // snapshot back would restore the previous owner and hand the
      // fencing token this takeover just invalidated back to a worker
      // that could then delete the reconciled result.
      await this.store.settle(
        { ...taken.record, status: 'done', result: verdict.result, error: undefined },
        token,
      );
      return verdict.result as T;
    }
    if (verdict?.state === 'not-performed') {
      // "Not performed" is a statement about the PROVIDER as of now, not
      // about whether the request can still arrive. A recorded timeout is
      // no safer than a lapsed claim: the client gave up, the request may
      // be queued on the far side, and the probe reports nothing because
      // it has not landed YET.
      //
      // So a second call needs one of two guarantees, and neither can be
      // inferred: the provider collapses repeats of this key, or the
      // probe can say the window is closed.
      //
      // `certain` is about the PROVIDER's window, and that is only enough
      // when the local attempt has finished. A lapsed 'intent' means the
      // previous worker never came back to report — it may be paused
      // inside `perform` and about to call. No probe of the far side can
      // see a request the near side has not sent yet, so only the
      // provider collapsing repeats makes a second call safe there.
      const finished = taken.record.status === 'failed';
      const unlocked = spec.safeToRepeat === true || (finished && verdict.certain === true);
      if (!unlocked) {
        throw new UnresolvedEffectError(
          taken.record,
          finished
            ? 'the provider has no record of it — but a request that has not arrived yet looks ' +
              'exactly the same. Set `safeToRepeat` if the tool sends this key as a ' +
              'provider-side idempotency key, or return `certain: true` when the probe can ' +
              'rule out a late arrival'
            : 'its claim lapsed without the previous attempt reporting back, so that attempt ' +
              'may still be inside the call. No probe of the provider can see a request that ' +
              'has not been sent yet — only `safeToRepeat` makes a second call safe here',
        );
      }
      await this.store.discard(taken.record.key, token);
      return this.once(record.key, spec);
    }
    throw new UnresolvedEffectError(taken.record);
  }

  /**
   * A replay that reaches this key with different arguments has diverged.
   *
   * Serving the old result would answer a question nobody asked; running
   * the new one would perform a second effect under a key that already
   * describes a first. Both are silent, so neither happens.
   */
  private assertSameEffect(record: EffectRecord, tool: string, argsHash: string): void {
    if (record.tool !== tool || record.argsHash !== argsHash) {
      throw new LedgerError(
        `Effect ${record.key} was recorded as ${record.tool}(${record.argsHash.slice(0, 12)}…) ` +
          `and is now ${tool}(${argsHash.slice(0, 12)}…). The replay took a different path, ` +
          'so the recorded result does not answer this call and performing it would duplicate ' +
          'the recorded effect.',
        'divergence',
      );
    }
  }

  /**
   * Record the outcome of an effect an operator resolved by hand.
   *
   * Refuses while a claim is live. An operator settling an effect that is
   * still being performed overwrites a result that is about to arrive, and
   * the caller who receives it never learns their answer was replaced.
   */
  async settleManually(key: string, result: unknown, options: ManualOptions = {}): Promise<void> {
    const record = await this.store.get(key);
    if (!record) throw new LedgerError(`No effect recorded for ${key}`, 'notClaimed');
    this.assertRecoverable(record, options, 'settle');
    await this.store.override(
      key,
      { ...record, status: 'done', result, error: undefined, owner: undefined, leaseUntil: undefined },
      record.attempts,
    );
  }

  /**
   * Release a key an operator established was never performed.
   *
   * Refuses while a claim is live, for the sharper version of the same
   * reason: discarding frees the key, another caller performs, and the
   * original remote call is still in flight. Fencing stops the first
   * worker from RECORDING its result; nothing can stop it from happening.
   */
  async discardManually(key: string, options: ManualOptions = {}): Promise<void> {
    const record = await this.store.get(key);
    if (!record) return;
    this.assertRecoverable(record, options, 'discard');
    await this.store.override(key, undefined, record.attempts);
  }

  private assertRecoverable(record: EffectRecord, options: ManualOptions, verb: string): void {
    if (options.force === true) return;
    if (this.leaseHeld(record)) {
      throw new LedgerError(
        `Cannot ${verb} ${record.key} by hand: a claim is live until ` +
          `${new Date(record.leaseUntil ?? 0).toISOString()} and the effect may be in progress. ` +
          'Wait for it, or pass { force: true } accepting that this can duplicate or discard a ' +
          'result that is about to arrive.',
        'inFlight',
      );
    }
    if (record.status === 'done' && verb === 'settle') {
      throw new LedgerError(
        `Effect ${record.key} is already recorded as done; pass { force: true } to replace it`,
        'fenced',
      );
    }
  }

  /** Every effect whose outcome is still unknown. */
  async pending(): Promise<EffectRecord[]> {
    const listable = this.store as LedgerStore & { list?: () => Promise<EffectRecord[]> };
    if (!listable.list) {
      throw new LedgerError('This store cannot list records', 'badStore');
    }
    const all = await listable.list();
    return all.filter((record) => record.status !== 'done');
  }
}
