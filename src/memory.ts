/**
 * A reference store, and a demonstration of what `claim` has to be.
 *
 * The check and the insert run with no `await` between them. On a
 * single-threaded runtime that is what makes them one operation — and it
 * is the whole requirement. A store that reads, awaits, and then writes
 * lets two workers replaying the same run both see nothing and both send.
 */

import type { ClaimResult, EffectRecord, LedgerStore } from './ledger.js';

export interface MemoryStore extends LedgerStore {
  list(): Promise<EffectRecord[]>;
  readonly records: ReadonlyMap<string, EffectRecord>;
}

export function createMemoryStore(): MemoryStore {
  const records = new Map<string, EffectRecord>();

  return {
    records,
    async claim(intent): Promise<ClaimResult> {
      const existing = records.get(intent.key);
      if (existing) {
        // A failed record gets its attempt counted, because a caller
        // reading the ledger later needs to see how many times this was
        // tried before someone gave up on it.
        return { record: existing, won: false };
      }
      const record: EffectRecord = { ...intent, attempts: 1 };
      records.set(intent.key, record);
      return { record, won: true };
    },
    async settle(record) {
      records.set(record.key, { ...record });
    },
    async discard(key) {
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
