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
}

export interface ClaimResult {
  /** The record now in the store — this attempt's, or the one that beat it. */
  record: EffectRecord;
  /** True when THIS caller wrote the intent and owns performing the effect. */
  won: boolean;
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
  claim(intent: Omit<EffectRecord, 'attempts'>): Promise<ClaimResult>;
  /** Replace a record. Only the owner of a claim calls this. */
  settle(record: EffectRecord): Promise<void>;
  /** Remove a record, so the next claim is fresh. */
  discard(key: string): Promise<void>;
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
  | { state: 'not-performed' }
  | { state: 'unknown' };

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
}

/**
 * Thrown when an effect's outcome cannot be established.
 *
 * Carries the record so an operator can look the effect up by key in
 * whatever system it targeted.
 */
export class UnresolvedEffectError extends LedgerError {
  constructor(readonly record: EffectRecord) {
    super(
      `Effect ${record.key} (${record.tool}) was started and its outcome is unknown. ` +
        'Retrying may duplicate it and skipping may lose it, so neither is done ' +
        'automatically — resolve it and call settle() or discard().',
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
  constructor(private readonly store: LedgerStore) {}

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

    const claim = await this.store.claim({ key, status: 'intent', tool: spec.tool, argsHash });
    const existing = claim.record;
    if (typeof existing?.key !== 'string' || typeof existing.attempts !== 'number') {
      throw new LedgerError(`Store returned a malformed record for ${key}`, 'badStore');
    }

    if (!claim.won) {
      // A record already existed. Whatever it says, this call did not
      // start the effect, and must not start it now.
      this.assertSameEffect(existing, spec.tool, argsHash);
      if (existing.status === 'done') return existing.result as T;
      return this.resolve(existing, spec);
    }

    try {
      const result = await spec.perform();
      await this.store.settle({ ...existing, status: 'done', result, error: undefined });
      return result;
    } catch (error) {
      if (error instanceof EffectNotPerformed) {
        // The tool asserts nothing reached the far side, so the key is
        // released rather than left to haunt the next replay.
        await this.store.discard(key);
        throw error;
      }
      // Everything else is maybe-performed. A timeout is the canonical
      // case: the request may well have been processed before the socket
      // gave up. The intent stays, and reconcile decides later.
      await this.store.settle({
        ...existing,
        status: 'failed',
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Decide what to do with an intent or a failure left by an earlier run.
   */
  private async resolve<T>(record: EffectRecord, spec: EffectSpec<T>): Promise<T> {
    if (!spec.reconcile) throw new UnresolvedEffectError(record);

    const verdict = await spec.reconcile(record);
    if (verdict?.state === 'performed') {
      await this.store.settle({ ...record, status: 'done', result: verdict.result, error: undefined });
      return verdict.result as T;
    }
    if (verdict?.state === 'not-performed') {
      // Safe to run: the far side never saw it. Clearing the record first
      // means the retry claims a genuinely fresh key.
      await this.store.discard(record.key);
      return this.once(record.key, spec);
    }
    throw new UnresolvedEffectError(record);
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

  /** Record the outcome of an effect an operator resolved by hand. */
  async settleManually(key: string, result: unknown): Promise<void> {
    const record = await this.store.get(key);
    if (!record) throw new LedgerError(`No effect recorded for ${key}`, 'notClaimed');
    await this.store.settle({ ...record, status: 'done', result, error: undefined });
  }

  /** Release a key an operator established was never performed. */
  async discardManually(key: string): Promise<void> {
    await this.store.discard(key);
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
