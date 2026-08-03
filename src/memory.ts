/**
 * A reference store, and a demonstration of what `claim` has to be.
 *
 * The check and the insert run with no `await` between them. On a
 * single-threaded runtime that is what makes them one operation — and it
 * is the whole requirement. A store that reads, awaits, and then writes
 * lets two workers replaying the same run both see nothing and both send.
 */

import { LedgerError } from './key.js';
import type { ClaimOptions, ClaimResult, EffectRecord, LedgerStore } from './ledger.js';

export interface MemoryStore extends LedgerStore {
  list(): Promise<EffectRecord[]>;
  readonly records: ReadonlyMap<string, EffectRecord>;
}

let counter = 0;

function mintToken(key: string): string {
  return `${key}:${++counter}`;
}

export function createMemoryStore(): MemoryStore {
  const records = new Map<string, EffectRecord>();

  const held = (record: EffectRecord, now: number): boolean =>
    record.status !== 'done' && typeof record.leaseUntil === 'number' && record.leaseUntil > now;

  /**
   * A write is refused unless the caller still holds the claim.
   *
   * Without the check, a worker that stalled past its lease — long enough
   * for another to take the key over — can come back and overwrite the
   * newer attempt's record with its own stale conclusion.
   */
  const owned = (record: EffectRecord, token: string): boolean =>
    record.owner === undefined || record.owner === token;

  return {
    records,
    async claim(intent, options: ClaimOptions): Promise<ClaimResult> {
      const existing = records.get(intent.key);
      if (existing) {
        // An expired lease does NOT grant permission to perform. It grants
        // permission to reconcile: the previous holder may have reached
        // the provider before it went away.
        return { record: { ...existing }, won: false };
      }
      const token = mintToken(intent.key);
      const record: EffectRecord = {
        ...intent,
        attempts: 1,
        owner: token,
        leaseUntil: options.now + options.leaseMs,
      };
      records.set(intent.key, record);
      return { record: { ...record }, won: true, token };
    },
    async settle(record, token) {
      const existing = records.get(record.key);
      if (existing && !owned(existing, token)) {
        throw new LedgerError(
          `Cannot settle ${record.key}: the claim now belongs to another caller`,
          'fenced',
        );
      }
      // Completed is final. A completed write whose acknowledgement was
      // lost gets retried, and a retry allowed to change a 'done' record —
      // to 'failed', or to a different result — erases an answer the
      // caller already received. Only `override` can move it.
      if (existing?.status === 'done') return;
      records.set(record.key, { ...record });
    },
    async takeover(key, options: ClaimOptions) {
      const existing = records.get(key);
      // Nothing to take: no record, an effect already settled, or a claim
      // that is still running and whose owner may be mid-call.
      if (!existing || existing.status === 'done' || held(existing, options.now)) return undefined;
      const token = mintToken(key);
      const record: EffectRecord = {
        ...existing,
        attempts: existing.attempts + 1,
        owner: token,
        leaseUntil: options.now + options.leaseMs,
      };
      records.set(key, record);
      return { record: { ...record }, token };
    },
    async override(key, record) {
      if (record === undefined) records.delete(key);
      else records.set(key, { ...record });
    },
    async discard(key, token) {
      const existing = records.get(key);
      if (!existing) return;
      if (!owned(existing, token)) {
        throw new LedgerError(
          `Cannot discard ${key}: the claim now belongs to another caller`,
          'fenced',
        );
      }
      // No guard on 'done' here. The automatic paths never reach discard
      // with a completed record, and an operator clearing one by hand is
      // doing so deliberately — refusing would leave them no way to undo
      // a settlement they made in error.
      records.delete(key);
    },
    async get(key) {
      const found = records.get(key);
      return found ? { ...found } : undefined;
    },
    async list() {
      return [...records.values()].map((record) => ({ ...record }));
    },
  };
}

/** Exposed so a caller can reason about lease expiry without a clock hack. */
export function leaseHeldAt(record: EffectRecord, now: number): boolean {
  return (
    record.status !== 'done' && typeof record.leaseUntil === 'number' && record.leaseUntil > now
  );
}
