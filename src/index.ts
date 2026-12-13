/**
 * agent-effect-ledger — send the email once, however the run gets there.
 *
 * An agent loop retries, forks, and replays. Each of those wants a
 * different answer to "have I already done this?", and the two obvious
 * key derivations each get one of them wrong, silently:
 *
 *   STEP INDEX survives retries and breaks on forks. Two branches both
 *   reach their own effect 7, collide, and one branch's send is dropped
 *   as a duplicate.
 *
 *   ARGUMENT HASH survives forks and breaks on repetition. An agent that
 *   deliberately sends the same reminder twice sends it once.
 *
 * A CAUSAL key — where in the tree of decisions this effect sits — gets
 * both right, because a replay reproduces the path and a fork does not.
 *
 * And one thing no key can fix: crash between writing the intent and
 * writing the result, and nothing in this process knows whether the email
 * went out. Retrying duplicates, skipping loses. So the ledger asks the
 * tool, and when the tool cannot say, it says so rather than guessing.
 */

export * from './key.js';
export * from './ledger.js';
export * from './memory.js';
export * from './tools.js';
