/**
 * Where the idempotency key comes from, and why the obvious two are wrong.
 *
 * A key derived from the STEP INDEX — "this is effect 7 of the run" —
 * survives retries and breaks on forks. Two branches exploring different
 * plans both reach their own effect 7, both hash to the same key, and the
 * second one is suppressed as a duplicate. The email that branch B was
 * supposed to send is silently never sent, and the ledger reports success.
 *
 * A key derived from the ARGUMENTS — hash of tool plus payload — survives
 * forks and breaks on repetition. An agent that deliberately sends the
 * same reminder twice sends it once, because the second call is
 * indistinguishable from a retry of the first.
 *
 * Neither failure shows up in a test that only retries. Both are silent.
 *
 * The key that gets both right is CAUSAL: where in the tree of decisions
 * this effect sits. Same path and same position means the same effect,
 * which is exactly what a replay reproduces and what a fork does not.
 */

import { createHash } from 'node:crypto';

export class LedgerError extends Error {
  constructor(
    message: string,
    readonly code:
      | 'badArgs'
      | 'duplicateBranch'
      | 'divergence'
      | 'unresolved'
      | 'notClaimed'
      | 'inFlight'
      | 'settlement'
      | 'fenced'
      | 'badStore',
  ) {
    super(message);
    this.name = 'LedgerError';
  }
}

/**
 * Deterministic JSON for hashing arguments.
 *
 * `JSON.stringify` orders keys by insertion, so `{a:1,b:2}` and `{b:2,a:1}`
 * serialize differently and would look like a diverged replay. Everything
 * that could hash two equal values differently, or two different values
 * the same, is pinned here.
 */
export function canonicalize(value: unknown, seen = new Set<object>()): string {
  if (value === null) return 'null';
  if (value === undefined) return 'undef';

  const type = typeof value;
  if (type === 'boolean') return value ? 'true' : 'false';
  if (type === 'bigint') return `big:${(value as bigint).toString()}`;
  if (type === 'string') return `s:${JSON.stringify(value)}`;
  if (type === 'number') return number(value as number);
  if (type === 'function' || type === 'symbol') {
    throw new LedgerError(`A ${type} cannot be part of an idempotency key`, 'badArgs');
  }

  const object = value as object;
  // A cycle would recurse until the stack gives out, which reads as a
  // crash in the ledger rather than a bad argument from the caller.
  if (seen.has(object)) {
    throw new LedgerError('Arguments contain a cycle and cannot be hashed', 'badArgs');
  }
  seen.add(object);
  try {
    return structure(object, seen);
  } finally {
    seen.delete(object);
  }
}

function number(value: number): string {
  if (Number.isNaN(value)) {
    throw new LedgerError('NaN cannot be hashed: it is not equal to itself', 'badArgs');
  }
  if (!Number.isFinite(value)) {
    throw new LedgerError(`${value} cannot be hashed as an argument`, 'badArgs');
  }
  // -0 and 0 are `===` but serialize differently under JSON.stringify, so
  // a replay passing one where the run recorded the other would look like
  // divergence.
  return `n:${Object.is(value, -0) ? '0' : String(value)}`;
}

/**
 * Structured values, each with its own tag.
 *
 * `Object.entries` is empty for a Date, a Map, a Set, and a RegExp — they
 * keep their contents somewhere it does not look. Running every non-array
 * object through it collapses `new Date(2020, 0, 1)` and
 * `new Date(1999, 5, 5)` to the same empty object, so a replay that
 * diverged on a timestamp is accepted as identical and handed the result
 * of an effect it never asked for.
 *
 * Anything not listed here is refused rather than guessed at. A class
 * instance with getters, a Proxy, a Buffer view with an offset — each has
 * a plausible encoding and no obvious one, and the wrong choice is
 * invisible until it collides.
 */
function structure(object: object, seen: Set<object>): string {
  if (Array.isArray(object)) {
    // Index by index, not `.map`. Map SKIPS holes, so `[]` and `[,]` both
    // canonicalize to `[]` — and a provider that serializes the second as
    // `[null]` is being sent a different argument than the hash claims.
    const items: string[] = [];
    for (let i = 0; i < object.length; i++) {
      items.push(i in object ? canonicalize(object[i], seen) : 'hole');
    }
    // Named properties on an array are invisible to index iteration, so
    // they would drop out of the hash entirely.
    if (Object.keys(object).length !== items.filter((item) => item !== 'hole').length) {
      throw new LedgerError(
        'An array carries named properties, which cannot be part of an idempotency key',
        'badArgs',
      );
    }
    return `[${items.join(',')}]`;
  }
  if (object instanceof Date) {
    const time = object.getTime();
    if (Number.isNaN(time)) {
      throw new LedgerError('An Invalid Date cannot be hashed', 'badArgs');
    }
    return `date:${time}`;
  }
  if (object instanceof RegExp) return `re:${JSON.stringify(`${object.source}/${object.flags}`)}`;
  if (object instanceof URL) return `url:${JSON.stringify(object.href)}`;
  if (object instanceof Map) {
    // Insertion order is not identity: two maps with the same pairs added
    // in different orders are the same argument.
    const pairs = [...object.entries()]
      .map(([key, entryValue]) => `${canonicalize(key, seen)}=>${canonicalize(entryValue, seen)}`)
      .sort();
    return `map:{${pairs.join(',')}}`;
  }
  if (object instanceof Set) {
    return `set:[${[...object].map((item) => canonicalize(item, seen)).sort().join(',')}]`;
  }
  if (object instanceof ArrayBuffer) {
    return `bin:${Buffer.from(object).toString('base64')}`;
  }
  if (ArrayBuffer.isView(object)) {
    const view = object as ArrayBufferView;
    const bytes = Buffer.from(view.buffer, view.byteOffset, view.byteLength);
    return `bin:${object.constructor.name}:${bytes.toString('base64')}`;
  }

  const prototype = Object.getPrototypeOf(object) as object | null;
  if (prototype !== Object.prototype && prototype !== null) {
    throw new LedgerError(
      `A ${object.constructor?.name ?? 'non-plain'} instance cannot be hashed: its contents ` +
        'are not enumerable properties, so it would collide with every other instance of its ' +
        'type. Convert it to a plain object first.',
      'badArgs',
    );
  }
  // Object.entries ignores symbol keys, so they would drop out of the hash
  // without a word and two different arguments would look identical.
  if (Object.getOwnPropertySymbols(object).length > 0) {
    throw new LedgerError(
      'Arguments carry symbol-keyed properties, which cannot be part of an idempotency key',
      'badArgs',
    );
  }

  // Presence is preserved: `{a: 1, b: undefined}` and `{a: 1}` hash
  // differently. `Object.hasOwn` tells them apart, and patch-shaped APIs
  // routinely give omission and explicit-undefined different meanings —
  // "leave this field alone" versus "clear it". Collapsing them lets a
  // replay that meant one receive the result of the other.
  const entries = Object.entries(object as Record<string, unknown>).sort(([a], [b]) =>
    a < b ? -1 : a > b ? 1 : 0,
  );
  return `{${entries.map(([key, entryValue]) => `${JSON.stringify(key)}:${canonicalize(entryValue, seen)}`).join(',')}}`;
}

/** SHA-256 of the canonical form, hex. */
export function hashArgs(args: unknown): string {
  return createHash('sha256').update(canonicalize(args), 'utf8').digest('hex');
}

function segment(text: string): string {
  // Path segments are joined with '/', so a label containing one could
  // make two different ancestries produce the same path.
  return text.replace(/[\\/]/g, (match) => (match === '/' ? '\\s' : '\\\\'));
}

/**
 * A position in the causal tree: a path, and a counter within it.
 *
 * Contexts are NOT thread-safe by accident — `next()` mutates the counter,
 * and that is the point. Two effects issued from the same context get
 * different ordinals in the order they were issued, which is what makes
 * "send the same reminder twice" two effects rather than one.
 */
export class Causal {
  #path: string;
  #ordinal = 0;
  readonly #branches = new Set<string>();

  private constructor(path: string) {
    this.#path = path;
  }

  /** The root of a run. Replaying the run starts here with the same id. */
  static root(runId: string): Causal {
    if (typeof runId !== 'string' || runId.length === 0) {
      throw new LedgerError('A run id is required to root a causal context', 'badArgs');
    }
    return new Causal(segment(runId));
  }

  get path(): string {
    return this.#path;
  }

  /** Effects issued from this context so far. */
  get issued(): number {
    return this.#ordinal;
  }

  /**
   * A branch of this context, identified by a caller-supplied label.
   *
   * The label is required rather than auto-numbered, and duplicates are
   * refused. Auto-numbering is the step-index bug wearing a different
   * hat: two branches created in a different order across a replay swap
   * identities, and every effect underneath them swaps with them.
   */
  fork(label: string): Causal {
    if (typeof label !== 'string' || label.length === 0) {
      throw new LedgerError('A fork needs a non-empty label', 'badArgs');
    }
    if (this.#branches.has(label)) {
      throw new LedgerError(
        `This context already has a branch labelled ${JSON.stringify(label)}; two branches ` +
          'sharing a label share every key underneath them, so one branch\'s effects would ' +
          'be suppressed as duplicates of the other\'s',
        'duplicateBranch',
      );
    }
    this.#branches.add(label);
    return new Causal(`${this.#path}/${segment(label)}`);
  }

  /**
   * The next effect key from this context.
   *
   * Deliberately independent of the tool and its arguments. Including them
   * would mean a replay that computed a slightly different payload gets a
   * NEW key and performs the effect a second time — the exact duplicate
   * this module exists to prevent. Arguments are recorded and compared
   * instead, so a divergent replay is reported rather than re-sent.
   */
  next(): string {
    const ordinal = this.#ordinal++;
    return createHash('sha256').update(`${this.#path}#${ordinal}`, 'utf8').digest('hex').slice(0, 32);
  }

  /**
   * Restore the counter when resuming a run mid-flight.
   *
   * Replay normally re-issues every effect from the top, and the ledger
   * serves the recorded results. A caller that instead skips ahead has to
   * say how far, or the next key collides with a completed effect.
   */
  resumeAt(ordinal: number): void {
    if (!Number.isSafeInteger(ordinal) || ordinal < 0) {
      throw new LedgerError(`resumeAt needs a non-negative integer, got ${ordinal}`, 'badArgs');
    }
    this.#ordinal = ordinal;
  }
}
