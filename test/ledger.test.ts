import { describe, expect, it, vi } from 'vitest';
import {
  Causal,
  EffectInFlightError,
  EffectLedger,
  EffectNotPerformed,
  LedgerError,
  SettlementError,
  UnresolvedEffectError,
  canonicalize,
  createMemoryStore,
  hashArgs,
  type EffectRecord,
  type LedgerStore,
} from '../src/index.js';

const send = (log: string[], what: string) => async () => {
  log.push(what);
  return `sent:${what}`;
};

// ---------------------------------------------------------------------------
// The two key derivations that look right
// ---------------------------------------------------------------------------

describe('causal keys', () => {
  it('suppresses a retry of the same effect', () => {
    // Replay re-issues from the top and must reproduce the keys exactly.
    const first = Causal.root('run-1');
    const second = Causal.root('run-1');
    expect([first.next(), first.next()]).toEqual([second.next(), second.next()]);
  });

  it('does NOT collide across forks — the step-index failure', () => {
    // Two branches both reach their own effect 0. Under step-index keys
    // they hash the same and one branch's send is dropped as a duplicate.
    const root = Causal.root('run-1');
    const left = root.fork('plan-a');
    const right = root.fork('plan-b');
    expect(left.next()).not.toBe(right.next());
  });

  it('does NOT collapse two identical sends — the args-hash failure', () => {
    // Same tool, same payload, deliberately twice. Under an args hash the
    // second is indistinguishable from a retry of the first.
    const ctx = Causal.root('run-1');
    expect(ctx.next()).not.toBe(ctx.next());
  });

  it('reproduces fork keys on replay', () => {
    const build = () => {
      const root = Causal.root('run-1');
      const branch = root.fork('plan-a');
      return [root.next(), branch.next(), branch.next()];
    };
    expect(build()).toEqual(build());
  });

  it('refuses two branches sharing a label', () => {
    // They would share every key underneath them.
    const root = Causal.root('run-1');
    root.fork('plan-a');
    expect(() => root.fork('plan-a')).toThrow(/already has a branch/);
  });

  it('keeps sibling ancestries distinct even when labels look alike', () => {
    const root = Causal.root('run-1');
    expect(root.fork('a/b').path).not.toBe(root.fork('a').fork('b').path);
  });

  it('separates runs', () => {
    expect(Causal.root('run-1').next()).not.toBe(Causal.root('run-2').next());
  });

  it('counts what it issued', () => {
    const ctx = Causal.root('run-1');
    ctx.next();
    ctx.next();
    expect(ctx.issued).toBe(2);
  });

  it('resumes mid-run when told where', () => {
    const fresh = Causal.root('run-1');
    fresh.next();
    fresh.next();
    const resumed = Causal.root('run-1');
    resumed.resumeAt(2);
    expect(resumed.next()).toBe(fresh.next());
  });

  it('rejects a nonsensical resume', () => {
    expect(() => Causal.root('run-1').resumeAt(-1)).toThrow(/non-negative integer/);
  });

  it('rejects an empty run id or fork label', () => {
    expect(() => Causal.root('')).toThrow(/run id is required/);
    expect(() => Causal.root('r').fork('')).toThrow(/non-empty label/);
  });
});

// ---------------------------------------------------------------------------
// Exactly once
// ---------------------------------------------------------------------------

describe('once', () => {
  it('performs an effect a single time across replays', async () => {
    const store = createMemoryStore();
    const ledger = new EffectLedger(store);
    const log: string[] = [];

    for (let replay = 0; replay < 3; replay++) {
      const ctx = Causal.root('run-1');
      const result = await ledger.once(ctx.next(), {
        tool: 'email.send',
        args: { to: 'a@b.c' },
        perform: send(log, 'welcome'),
      });
      expect(result).toBe('sent:welcome');
    }
    expect(log).toEqual(['welcome']);
  });

  it('performs both halves of a fork', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    const log: string[] = [];
    const root = Causal.root('run-1');

    for (const label of ['plan-a', 'plan-b']) {
      const branch = root.fork(label);
      await ledger.once(branch.next(), {
        tool: 'email.send',
        args: { to: 'a@b.c' },
        perform: send(log, label),
      });
    }
    expect(log).toEqual(['plan-a', 'plan-b']);
  });

  it('performs two deliberately identical sends', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    const log: string[] = [];
    const ctx = Causal.root('run-1');
    for (let i = 0; i < 2; i++) {
      await ledger.once(ctx.next(), {
        tool: 'sms.send',
        args: { body: 'reminder' },
        perform: send(log, 'reminder'),
      });
    }
    expect(log).toEqual(['reminder', 'reminder']);
  });

  it('lets exactly one of two concurrent workers perform the effect', async () => {
    const store = createMemoryStore();
    const ledger = new EffectLedger(store);
    const log: string[] = [];
    const key = Causal.root('run-1').next();
    const spec = {
      tool: 'email.send',
      args: {},
      perform: async () => {
        log.push('sent');
        await new Promise((resolve) => setTimeout(resolve, 5));
        return 'ok';
      },
      reconcile: async () => ({ state: 'performed', result: 'ok' }) as const,
    };
    await Promise.all([ledger.once(key, spec), ledger.once(key, spec)]);
    expect(log).toEqual(['sent']);
  });

  it('returns the recorded result without calling perform again', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    const key = Causal.root('run-1').next();
    await ledger.once(key, { tool: 't', args: 1, perform: async () => 'first' });
    const perform = vi.fn(async () => 'second');
    expect(await ledger.once(key, { tool: 't', args: 1, perform })).toBe('first');
    expect(perform).not.toHaveBeenCalled();
  });

  it('rejects an effect with no key or tool', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    await expect(ledger.once('', { tool: 't', args: 1, perform: async () => 1 })).rejects.toThrow(
      /needs a key/,
    );
    await expect(
      ledger.once('k', { tool: '', args: 1, perform: async () => 1 }),
    ).rejects.toThrow(/no tool name/);
  });
});

// ---------------------------------------------------------------------------
// The crash window
// ---------------------------------------------------------------------------

describe('intent without result', () => {
  const stranded = async (): Promise<{ store: ReturnType<typeof createMemoryStore>; key: string }> => {
    const store = createMemoryStore();
    const ledger = new EffectLedger(store);
    const key = Causal.root('run-1').next();
    await expect(
      ledger.once(key, {
        tool: 'email.send',
        args: { to: 'a@b.c' },
        perform: async () => {
          throw new Error('socket hang up');
        },
      }),
    ).rejects.toThrow(/socket hang up/);
    return { store, key };
  };

  it('refuses to guess when no reconcile is offered', async () => {
    // Retrying may duplicate and skipping may lose, so neither happens.
    const { store, key } = await stranded();
    const ledger = new EffectLedger(store);
    await expect(
      ledger.once(key, { tool: 'email.send', args: { to: 'a@b.c' }, perform: async () => 'x' }),
    ).rejects.toThrow(UnresolvedEffectError);
  });

  it('adopts the result when the tool says it landed', async () => {
    const { store, key } = await stranded();
    const ledger = new EffectLedger(store);
    const perform = vi.fn(async () => 'would duplicate');
    const result = await ledger.once(key, {
      tool: 'email.send',
      args: { to: 'a@b.c' },
      perform,
      reconcile: async () => ({ state: 'performed', result: 'message-9' }),
    });
    expect(result).toBe('message-9');
    expect(perform).not.toHaveBeenCalled();
    expect((await store.get(key))!.status).toBe('done');
  });

  it('retries when the tool can rule out a late arrival', async () => {
    const { store, key } = await stranded();
    const ledger = new EffectLedger(store);
    const log: string[] = [];
    const result = await ledger.once(key, {
      tool: 'email.send',
      args: { to: 'a@b.c' },
      perform: send(log, 'retry'),
      reconcile: async () => ({ state: 'not-performed', certain: true }),
    });
    expect(result).toBe('sent:retry');
    expect(log).toEqual(['retry']);
  });

  it('refuses a plain "not performed" after an ambiguous failure', async () => {
    // A client timeout can reject while the request is still queued on
    // the far side, so the probe reports nothing because it has not
    // landed YET. That is indistinguishable from never.
    const { store, key } = await stranded();
    const ledger = new EffectLedger(store);
    const perform = vi.fn(async () => 'would be the second send');
    await expect(
      ledger.once(key, {
        tool: 'email.send',
        args: { to: 'a@b.c' },
        perform,
        reconcile: async () => ({ state: 'not-performed' }),
      }),
    ).rejects.toThrow(/has not arrived yet looks exactly the same/);
    expect(perform).not.toHaveBeenCalled();
  });

  it('still refuses when the tool cannot tell', async () => {
    const { store, key } = await stranded();
    const ledger = new EffectLedger(store);
    await expect(
      ledger.once(key, {
        tool: 'email.send',
        args: { to: 'a@b.c' },
        perform: async () => 'x',
        reconcile: async () => ({ state: 'unknown' }),
      }),
    ).rejects.toThrow(/outcome is unknown/);
  });

  it('surfaces the record on the error so an operator can find it', async () => {
    const { store, key } = await stranded();
    const ledger = new EffectLedger(store);
    try {
      await ledger.once(key, { tool: 'email.send', args: { to: 'a@b.c' }, perform: async () => 1 });
      expect.unreachable();
    } catch (error) {
      const record = (error as UnresolvedEffectError).record;
      expect(record.key).toBe(key);
      expect(record.tool).toBe('email.send');
    }
  });

  it('releases the key when the tool states nothing was sent', async () => {
    // A 400 on a malformed payload should not need a human to unstick.
    const store = createMemoryStore();
    const ledger = new EffectLedger(store);
    const key = Causal.root('run-1').next();
    await expect(
      ledger.once(key, {
        tool: 'email.send',
        args: {},
        perform: async () => {
          throw new EffectNotPerformed('rejected: no recipient');
        },
      }),
    ).rejects.toThrow(EffectNotPerformed);
    expect(await store.get(key)).toBeUndefined();

    const log: string[] = [];
    await ledger.once(key, { tool: 'email.send', args: {}, perform: send(log, 'fixed') });
    expect(log).toEqual(['fixed']);
  });

  it('lets an operator settle or discard by hand', async () => {
    const { store, key } = await stranded();
    const ledger = new EffectLedger(store);
    await ledger.settleManually(key, 'resolved by hand');
    expect(await ledger.once(key, { tool: 'email.send', args: { to: 'a@b.c' }, perform: async () => 'no' })).toBe(
      'resolved by hand',
    );
    await ledger.discardManually(key);
    expect(await store.get(key)).toBeUndefined();
  });

  it('lists what is still unresolved', async () => {
    const { store } = await stranded();
    const ledger = new EffectLedger(store);
    expect(await ledger.pending()).toHaveLength(1);
  });
});

// ---------------------------------------------------------------------------
// Claim leases
// ---------------------------------------------------------------------------

describe('leases', () => {
  it('never reconciles a claim that is still live', async () => {
    // The winner is inside perform, the provider has not seen the request
    // yet, so reconcile truthfully answers "not performed". A loser that
    // acts on that deletes the record and sends — and then the winner's
    // request arrives too.
    const store = createMemoryStore();
    const ledger = new EffectLedger(store, { leaseMs: 1000, waitMs: 1000, pollMs: 5 });
    const log: string[] = [];
    const key = Causal.root('run-1').next();
    const spec = {
      tool: 'email.send',
      args: {},
      perform: async () => {
        await new Promise((resolve) => setTimeout(resolve, 60));
        log.push('sent');
        return 'ok';
      },
      reconcile: async () => ({ state: 'not-performed' }) as const,
    };
    const results = await Promise.all([ledger.once(key, spec), ledger.once(key, spec)]);
    expect(log).toEqual(['sent']);
    expect(results).toEqual(['ok', 'ok']);
  });

  it('gives up rather than duplicating when the holder never finishes', async () => {
    const store = createMemoryStore();
    const ledger = new EffectLedger(store, { leaseMs: 60_000, waitMs: 40, pollMs: 5 });
    const key = Causal.root('run-1').next();
    const never = new Promise<string>(() => {});
    const first = ledger.once(key, { tool: 't', args: 1, perform: () => never });
    await expect(
      ledger.once(key, { tool: 't', args: 1, perform: async () => 'second' }),
    ).rejects.toThrow(EffectInFlightError);
    void first;
  });

  it('reconciles once the lease has lapsed', async () => {
    let now = 1_000_000;
    const store = createMemoryStore();
    const ledger = new EffectLedger(store, {
      leaseMs: 100,
      waitMs: 0,
      pollMs: 1,
      clock: () => now,
    });
    const key = Causal.root('run-1').next();
    await store.claim(
      { key, status: 'intent', tool: 't', argsHash: hashArgs(1) },
      { leaseMs: 100, now },
    );
    now += 500;
    const result = await ledger.once(key, {
      tool: 't',
      args: 1,
      perform: async () => 'fresh',
      reconcile: async () => ({ state: 'performed', result: 'landed earlier' }),
    });
    expect(result).toBe('landed earlier');
  });

  it('will not retry a lapsed claim just because the provider has not seen it', async () => {
    // A worker paused by GC can still be inside perform when its lease
    // expires; the provider truthfully says "not performed" because the
    // request has not arrived yet. Retrying on that answer sends twice,
    // and no local lease can retract the first call.
    let now = 1_000_000;
    const store = createMemoryStore();
    const ledger = new EffectLedger(store, { leaseMs: 100, waitMs: 0, pollMs: 1, clock: () => now });
    const key = Causal.root('run-1').next();
    await store.claim(
      { key, status: 'intent', tool: 't', argsHash: hashArgs(1) },
      { leaseMs: 100, now },
    );
    now += 500;
    const perform = vi.fn(async () => 'would be the second send');
    await expect(
      ledger.once(key, {
        tool: 't',
        args: 1,
        perform,
        reconcile: async () => ({ state: 'not-performed' }),
      }),
    ).rejects.toThrow(/may still be inside the call/);
    expect(perform).not.toHaveBeenCalled();
  });

  it('counts attempts across takeovers', async () => {
    const store = createMemoryStore();
    await store.claim(
      { key: 'k', status: 'intent', tool: 't', argsHash: 'h' },
      { leaseMs: 10, now: 0 },
    );
    await store.takeover('k', { leaseMs: 10, now: 100 });
    expect((await store.get('k'))!.attempts).toBe(2);
  });

  it('retries a lapsed claim when the provider collapses repeats', async () => {
    let now = 1_000_000;
    const store = createMemoryStore();
    const ledger = new EffectLedger(store, { leaseMs: 100, waitMs: 0, pollMs: 1, clock: () => now });
    const key = Causal.root('run-1').next();
    await store.claim(
      { key, status: 'intent', tool: 't', argsHash: hashArgs(1) },
      { leaseMs: 100, now },
    );
    now += 500;
    const log: string[] = [];
    const result = await ledger.once(key, {
      tool: 't',
      args: 1,
      perform: send(log, 'idempotent'),
      reconcile: async () => ({ state: 'not-performed' }),
      safeToRepeat: true,
    });
    expect(result).toBe('sent:idempotent');
    expect(log).toEqual(['idempotent']);
  });

  it('mints a NEW token on takeover so the stalled worker is fenced out', async () => {
    // Reconciling under the previous owner's token fences nothing: that
    // worker still holds it and can settle over the conclusion.
    const store = createMemoryStore();
    const key = 'k';
    const stale = await store.claim(
      { key, status: 'intent', tool: 't', argsHash: 'h' },
      { leaseMs: 10, now: 0 },
    );
    const taken = await store.takeover(key, { leaseMs: 1000, now: 5000 });
    expect(taken).toBeDefined();
    expect(taken!.token).not.toBe(stale.token);
    await expect(
      store.settle({ ...stale.record, status: 'done', result: 'stale write' }, stale.token!),
    ).rejects.toThrow(/belongs to another caller/);
  });

  it('refuses to take over a claim that is still running', async () => {
    const store = createMemoryStore();
    await store.claim(
      { key: 'k', status: 'intent', tool: 't', argsHash: 'h' },
      { leaseMs: 1000, now: 0 },
    );
    expect(await store.takeover('k', { leaseMs: 1000, now: 500 })).toBeUndefined();
    expect(await store.takeover('k', { leaseMs: 1000, now: 5000 })).toBeDefined();
  });

  it('refuses to take over a completed effect', async () => {
    const store = createMemoryStore();
    const claim = await store.claim(
      { key: 'k', status: 'intent', tool: 't', argsHash: 'h' },
      { leaseMs: 10, now: 0 },
    );
    await store.settle({ ...claim.record, status: 'done', result: 1 }, claim.token!);
    expect(await store.takeover('k', { leaseMs: 1000, now: 5000 })).toBeUndefined();
  });

  it('will not change a completed result through settle', async () => {
    const store = createMemoryStore();
    const claim = await store.claim(
      { key: 'k', status: 'intent', tool: 't', argsHash: 'h' },
      { leaseMs: 1000, now: 0 },
    );
    await store.settle({ ...claim.record, status: 'done', result: 'first' }, claim.token!);
    await store.settle({ ...claim.record, status: 'done', result: 'second' }, claim.token!);
    expect((await store.get('k'))!.result).toBe('first');
  });

  it('catches divergence that appears WHILE waiting', async () => {
    // The record can be discarded and replaced under the same key while
    // the polling loop is asleep; returning that result answers a
    // question this caller never asked.
    const store = createMemoryStore();
    const ledger = new EffectLedger(store, { leaseMs: 5000, waitMs: 500, pollMs: 5 });
    const key = Causal.root('run-1').next();
    const claim = await store.claim(
      { key, status: 'intent', tool: 'email.send', argsHash: hashArgs({ to: 'a@b.c' }) },
      { leaseMs: 5000, now: Date.now() },
    );
    const waiting = ledger.once(key, {
      tool: 'email.send',
      args: { to: 'a@b.c' },
      perform: async () => 'mine',
    });
    await new Promise((resolve) => setTimeout(resolve, 20));
    await store.settle(
      { ...claim.record, tool: 'sms.send', status: 'done', result: 'someone else' },
      claim.token!,
    );
    await expect(waiting).rejects.toThrow(/took a different path/);
  });

  it('will not let a settle payload hand ownership to someone else', async () => {
    // Ownership comes from the token that was checked, not from the record
    // the caller supplied — otherwise a stale snapshot writes an old owner
    // back and undoes the fencing that just admitted it.
    const store = createMemoryStore();
    const claim = await store.claim(
      { key: 'k', status: 'intent', tool: 't', argsHash: 'h' },
      { leaseMs: 1000, now: 0 },
    );
    await store.settle({ ...claim.record, owner: 'someone-else' }, claim.token!);
    expect((await store.get('k'))!.owner).toBe(claim.token);
  });

  it('does not let a paused worker recreate an operator-discarded record', async () => {
    // Manual recovery has to stick. A settle that treats "no record" as
    // "nothing to fence against" resurrects exactly what was cleared.
    const store = createMemoryStore();
    const ledger = new EffectLedger(store);
    const claim = await store.claim(
      { key: 'k', status: 'intent', tool: 't', argsHash: 'h' },
      { leaseMs: 1000, now: 0 },
    );
    await ledger.discardManually('k');
    await expect(
      store.settle({ ...claim.record, status: 'done', result: 'zombie' }, claim.token!),
    ).rejects.toThrow(/no longer exists/);
    expect(await store.get('k')).toBeUndefined();
  });

  it('reconciles the record takeover returned, not the stale snapshot', async () => {
    // An override can replace the key between the claim and the takeover,
    // and reconciling the OLD snapshot settles a different effect with
    // this one's conclusion.
    let now = 1_000_000;
    const store = createMemoryStore();
    const ledger = new EffectLedger(store, { leaseMs: 100, waitMs: 0, pollMs: 1, clock: () => now });
    const key = Causal.root('run-1').next();
    const stale = await store.claim(
      { key, status: 'intent', tool: 'email.send', argsHash: hashArgs({ to: 'a@b.c' }) },
      { leaseMs: 100, now },
    );
    now += 500;
    await store.override(key, {
      ...stale.record,
      tool: 'wire.transfer',
      argsHash: hashArgs({ amount: 900 }),
      leaseUntil: undefined,
    });
    await expect(
      ledger.once(key, {
        tool: 'email.send',
        args: { to: 'a@b.c' },
        perform: async () => 'x',
        reconcile: async () => ({ state: 'performed', result: 'not mine' }),
      }),
    ).rejects.toThrow(/took a different path/);
  });

  it('will not demote a completed record', async () => {
    // A completed write whose acknowledgement was lost gets retried, and
    // a retry allowed to demote 'done' erases a result already returned.
    const store = createMemoryStore();
    const claim = await store.claim(
      { key: 'k', status: 'intent', tool: 't', argsHash: 'h' },
      { leaseMs: 1000, now: 0 },
    );
    await store.settle({ ...claim.record, status: 'done', result: 'kept' }, claim.token!);
    await store.settle({ ...claim.record, status: 'failed', error: 'late' }, claim.token!);
    expect((await store.get('k'))!.status).toBe('done');
    expect((await store.get('k'))!.result).toBe('kept');
  });

  it('reports a storage failure as a settlement failure, not a tool failure', async () => {
    // The email WAS sent. Writing 'failed' over it turns a success into an
    // unresolved effect and invites a duplicate.
    const inner = createMemoryStore();
    const flaky: LedgerStore = {
      claim: inner.claim,
      async settle() {
        throw new Error('write timeout');
      },
      discard: inner.discard,
      takeover: inner.takeover,
      override: inner.override,
      get: inner.get,
    };
    const ledger = new EffectLedger(flaky);
    try {
      await ledger.once('k', { tool: 't', args: 1, perform: async () => 'delivered' });
      expect.unreachable();
    } catch (error) {
      expect(error).toBeInstanceOf(SettlementError);
      expect((error as SettlementError).result).toBe('delivered');
    }
  });
});

// ---------------------------------------------------------------------------
// Divergence
// ---------------------------------------------------------------------------

describe('divergence', () => {
  it('refuses a replay that reaches the same key with different arguments', async () => {
    // Serving the old result answers a question nobody asked; performing
    // the new one duplicates under a key that already describes a first.
    const ledger = new EffectLedger(createMemoryStore());
    const key = Causal.root('run-1').next();
    await ledger.once(key, { tool: 'email.send', args: { to: 'a@b.c' }, perform: async () => 'ok' });
    await expect(
      ledger.once(key, { tool: 'email.send', args: { to: 'z@z.z' }, perform: async () => 'ok' }),
    ).rejects.toThrow(/took a different path/);
  });

  it('refuses a replay that reaches the same key with a different tool', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    const key = Causal.root('run-1').next();
    await ledger.once(key, { tool: 'email.send', args: 1, perform: async () => 'ok' });
    await expect(ledger.once(key, { tool: 'sms.send', args: 1, perform: async () => 'ok' })).rejects.toThrow(
      /took a different path/,
    );
  });
});

// ---------------------------------------------------------------------------
// Argument hashing
// ---------------------------------------------------------------------------

describe('hashArgs', () => {
  it('ignores key order', () => {
    // Insertion order would make an identical replay look diverged.
    expect(hashArgs({ a: 1, b: 2 })).toBe(hashArgs({ b: 2, a: 1 }));
  });

  it('keeps an explicit undefined distinct from an absent key', () => {
    // Object.hasOwn tells them apart, and patch-shaped APIs give them
    // different meanings — "leave this alone" versus "clear it".
    expect(hashArgs({ a: 1, b: undefined })).not.toBe(hashArgs({ a: 1 }));
    expect(hashArgs({ a: 1, b: undefined })).toBe(hashArgs({ b: undefined, a: 1 }));
  });

  it('hashes -0 and 0 alike, because they are ===', () => {
    // JSON.stringify writes them differently, so a replay passing one
    // where the run recorded the other would read as divergence.
    expect(hashArgs(-0)).toBe(hashArgs(0));
  });

  it('separates null from the string "null"', () => {
    expect(hashArgs(null)).not.toBe(hashArgs('null'));
    expect(hashArgs(1)).not.toBe(hashArgs('1'));
    expect(hashArgs([1, 2])).not.toBe(hashArgs('1,2'));
  });

  it('separates nesting that flattens to the same text', () => {
    expect(hashArgs({ a: { b: 1 } })).not.toBe(hashArgs({ 'a.b': 1 }));
  });

  it('refuses values that cannot be compared', () => {
    expect(() => hashArgs(NaN)).toThrow(/not equal to itself/);
    expect(() => hashArgs(Infinity)).toThrow(/cannot be hashed/);
    expect(() => hashArgs(() => 1)).toThrow(/cannot be part of/);
    const cycle: Record<string, unknown> = {};
    cycle['self'] = cycle;
    expect(() => hashArgs(cycle)).toThrow(/cycle/);
  });

  it('hashes a repeated (non-cyclic) reference fine', () => {
    const shared = { x: 1 };
    expect(() => hashArgs({ a: shared, b: shared })).not.toThrow();
  });

  it('separates a hole from an absent element', () => {
    // Array.map SKIPS holes, so `[]` and `[,]` canonicalize the same —
    // and a provider that serializes the second as `[null]` is being sent
    // a different argument than the hash claims.
    const sparse = [1, , 3] as unknown[];
    expect(hashArgs(sparse)).not.toBe(hashArgs([1, undefined, 3]));
    expect(hashArgs([])).not.toBe(hashArgs([, ] as unknown[]));
    expect(hashArgs([1, 2])).toBe(hashArgs([1, 2]));
  });

  it('refuses named properties hiding on an array', () => {
    const tagged = [1, 2] as unknown[] & { note?: string };
    tagged.note = 'invisible to index iteration';
    expect(() => hashArgs(tagged)).toThrow(/named properties/);
  });

  it('separates two different dates', () => {
    // Object.entries is empty for a Date, so running it through the plain
    // path collapses every Date to the same empty object.
    expect(hashArgs(new Date(0))).not.toBe(hashArgs(new Date(86_400_000)));
    expect(hashArgs(new Date(0))).toBe(hashArgs(new Date(0)));
  });

  it('separates maps, sets, and regexps by contents', () => {
    expect(hashArgs(new Map([['a', 1]]))).not.toBe(hashArgs(new Map([['a', 2]])));
    expect(hashArgs(new Set([1, 2]))).toBe(hashArgs(new Set([2, 1])));
    expect(hashArgs(new Set([1]))).not.toBe(hashArgs(new Set([2])));
    expect(hashArgs(/a/g)).not.toBe(hashArgs(/a/i));
    expect(hashArgs(new Map([['a', 1]]))).not.toBe(hashArgs({ a: 1 }));
  });

  it('separates binary payloads', () => {
    expect(hashArgs(new Uint8Array([1, 2]))).not.toBe(hashArgs(new Uint8Array([1, 3])));
    expect(hashArgs(new Uint8Array([1, 2]).buffer)).not.toBe(hashArgs(new Uint8Array([1, 2])));
  });

  it('refuses a class instance rather than collapsing it', () => {
    class Payment {
      constructor(readonly cents: number) {}
    }
    expect(() => hashArgs(new Payment(100))).toThrow(/cannot be hashed/);
    expect(() => hashArgs(new Date(NaN))).toThrow(/Invalid Date/);
  });

  it('refuses symbol-keyed properties instead of dropping them', () => {
    expect(() => hashArgs({ [Symbol('tag')]: 1, a: 1 })).toThrow(/symbol-keyed/);
  });

  it('handles a null-prototype object', () => {
    const bare = Object.create(null) as Record<string, unknown>;
    bare['a'] = 1;
    expect(hashArgs(bare)).toBe(hashArgs({ a: 1 }));
  });

  it('handles bigint', () => {
    expect(canonicalize(1n)).toBe('big:1');
    expect(hashArgs(1n)).not.toBe(hashArgs(1));
  });
});

// ---------------------------------------------------------------------------
// Store contract
// ---------------------------------------------------------------------------

describe('store contract', () => {
  it('rejects a store that returns a malformed record', async () => {
    const broken: LedgerStore = {
      async claim() {
        return { record: {} as EffectRecord, won: false };
      },
      async settle() {},
      async discard() {},
      async takeover() {
        return undefined;
      },
      async override() {},
      async get() {
        return undefined;
      },
    };
    await expect(
      new EffectLedger(broken).once('k', { tool: 't', args: 1, perform: async () => 1 }),
    ).rejects.toThrow(/malformed record/);
  });

  it('reports a store that cannot list', async () => {
    const minimal: LedgerStore = {
      async claim(intent) {
        return { record: { ...intent, attempts: 1 }, won: true, token: 't' };
      },
      async settle() {},
      async discard() {},
      async takeover() {
        return undefined;
      },
      async override() {},
      async get() {
        return undefined;
      },
    };
    await expect(new EffectLedger(minimal).pending()).rejects.toThrow(/cannot list/);
  });

  it('refuses to settle a key it never claimed', async () => {
    await expect(new EffectLedger(createMemoryStore()).settleManually('nope', 1)).rejects.toThrow(
      LedgerError,
    );
  });
});

// ---------------------------------------------------------------------------
// A superseded attempt still reports its own error
// ---------------------------------------------------------------------------

describe('superseded attempt', () => {
  it('raises the tool\'s "not performed", not a fencing error, when the claim was taken over', async () => {
    let now = 1_000;
    const store = createMemoryStore();
    const ledger = new EffectLedger(store, { leaseMs: 100, waitMs: 0, pollMs: 1, clock: () => now });

    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const stalled = ledger
      .once('k', {
        tool: 'email.send',
        args: {},
        perform: async () => {
          await gate;
          throw new EffectNotPerformed('connection refused');
        },
      })
      .catch((error: unknown) => error);
    await vi.waitFor(() => expect(store.records.has('k')).toBe(true));

    // The lease lapses and a second caller, with a provider-side
    // guarantee, takes the key over and completes it.
    now = 2_000;
    const second = await ledger.once('k', {
      tool: 'email.send',
      args: {},
      perform: async () => 'second',
      reconcile: async () => ({ state: 'not-performed' }),
      safeToRepeat: true,
    });
    expect(second).toBe('second');

    // The first caller finally fails. It no longer owns the record, and
    // must be told what its tool said — not that it was fenced.
    release();
    const error = await stalled;
    expect(error).toBeInstanceOf(EffectNotPerformed);
    expect((await store.get('k'))?.result).toBe('second');
  });
});
