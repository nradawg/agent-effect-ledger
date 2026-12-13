# agent-effect-ledger

Send the email once, however the run gets there.

```ts
import { Causal, EffectLedger, createMemoryStore } from 'agent-effect-ledger';

const ledger = new EffectLedger(createMemoryStore());
const ctx = Causal.root(runId);

await ledger.once(ctx.next(), {
  tool: 'email.send',
  args: { to: user.email },
  perform: () => mailer.send(user.email),
  reconcile: async (record) => {
    const found = await mailer.lookup(record.key);
    return found ? { state: 'performed', result: found.id } : { state: 'unknown' };
  },
});
```

## Both obvious keys are wrong, and each fails silently

An agent loop retries, forks, and replays. Each wants a different answer to *have I already done this?*

**A step index** — "this is effect 7 of the run" — survives retries and breaks on forks. Two branches exploring different plans both reach their own effect 7, both hash to the same key, and the second is suppressed as a duplicate. The email branch B was supposed to send is never sent, and the ledger reports success.

**An argument hash** — tool plus payload — survives forks and breaks on repetition. An agent that deliberately sends the same reminder twice sends it once, because the second call is indistinguishable from a retry of the first.

Neither shows up in a test that only retries. Both are silent.

A **causal** key is *where in the tree of decisions this effect sits*: a path, and a position within it. A replay reproduces the path; a fork does not.

```ts
const root  = Causal.root('run-1');
const left  = root.fork('plan-a');
const right = root.fork('plan-b');

left.next() !== right.next();   // forks do not collide
ctx.next()  !== ctx.next();     // two identical sends are two effects
```

Fork labels are required rather than auto-numbered. Auto-numbering is the step-index bug in a different hat: two branches created in a different order across a replay swap identities, and every effect underneath them swaps too. Two branches sharing a label is refused outright.

**Arguments are not in the key.** Including them means a replay that computed a slightly different payload gets a *new* key and performs the effect a second time. Instead the tool and argument hash are recorded and compared — a replay that reaches the same key with different arguments is reported as divergence, not re-sent.

## The window nothing local can close

Write the intent, perform the effect, write the result. Crash between the first and the third and the ledger wakes holding an intent with no result. Nothing in the process knows whether the email went out.

Both defaults are wrong: retry and every crash after a successful send duplicates; skip and every crash before one loses the send.

So the ledger asks the tool, through a `reconcile` probe that queries the far side — a provider's idempotency lookup, a message-id search, a *did this transfer settle* query. And when the tool cannot say, it refuses to guess and raises `UnresolvedEffectError` with the record. An unresolved effect is a bad outcome; an unresolved effect reported as success is worse.

### "Not performed" is weaker than it sounds

It is a statement about the provider *right now*, not about whether the request can still arrive. A client timeout rejects while the request sits queued on the far side; the probe truthfully reports nothing, because it has not landed **yet**.

So a second call needs a guarantee, and neither can be inferred:

| Previous attempt | What unlocks a retry |
|---|---|
| Threw `EffectNotPerformed` (tool asserts nothing was sent) | nothing needed — the key is released immediately |
| Returned and recorded a failure | `safeToRepeat`, or `reconcile` returning `certain: true` |
| Never reported back (lapsed claim) | `safeToRepeat` only |

That last row is the sharp one. A worker paused by GC or a hung socket can still be inside `perform` when its lease expires — and **no probe of the provider can see a request the near side has not sent yet**. Only the provider collapsing repeats of the same key makes a second call safe.

## Leases, and why fencing is not enough

`claim` is atomic: insert-if-absent, returning whatever is there. It also mints a **lease** and a **fencing token**.

A caller that loses the claim does *not* reconcile. It waits. Reconciling a live claim is how a careful ledger sends two emails: the winner is inside `perform`, the provider has not seen the request, reconcile truthfully answers *not performed*, the loser deletes the record and sends — and then the winner's request arrives too.

Once a lease lapses, `takeover` mints a **new** token atomically. Reconciling under the previous owner's token fences nothing: the stalled worker still holds it and can settle over the conclusion. And ownership is derived from the token the store checked, never from the record the caller passed in, so a stale snapshot cannot write an old owner back.

**Fencing stops a stale worker from recording a result. It cannot retract a remote call.** That asymmetry is why the table above exists.

## Settlement is separate from performance

```ts
result = await spec.perform();       // tool failure
await store.settle(...);             // storage failure — different thing entirely
```

A storage error after a successful send is not a tool failure. Treating it as one writes `failed` over a completed effect and turns a success into an unresolved one, inviting a duplicate. It raises `SettlementError`, which carries the result and says plainly that the effect *has* happened.

Completed is final. A completed write whose acknowledgement was lost gets retried, and a retry allowed to change a `done` record erases an answer the caller already received. Only the explicit operator path can move it.

## Argument hashing

`Object.entries` is empty for a `Date`, a `Map`, a `Set`, and a `RegExp` — running every object through it collapses every `Date` to the same value, and a replay that diverged on a timestamp is handed the result of an effect it never asked for. Each structured type gets its own tag; anything else is refused rather than guessed at.

Also pinned: key order does not matter, `-0` and `0` hash alike (they are `===`), an explicit `undefined` property is **distinct** from an absent one (patch-shaped APIs give them different meanings), array holes are distinct from `undefined` elements, and `NaN`, cycles, functions, symbol keys, and named properties on arrays are all rejected rather than silently dropped.

## The call id is not the key either

A tool call arrives with an id the provider minted — `toolu_01…`, `call_…` — and it looks like an idempotency key. It is correlation: which result answers which call. A replay that re-samples the model gets a fresh id for the same decision, so a ledger keyed on it sends again, and a ledger that hashes it into the arguments calls every replay divergence.

`runToolCalls` takes the shapes the APIs actually return and keys each call by position — which turn, which call within it:

```ts
import { fromAnthropic, runToolCalls, toAnthropicToolResults } from 'agent-effect-ledger';

const run = Causal.root(runId);

for (let turn = 0; ; turn++) {
  const response = await anthropic.messages.create({ model, tools, messages, max_tokens });
  messages.push({ role: 'assistant', content: response.content });
  const calls = fromAnthropic(response);
  if (calls.length === 0) break;

  const outcomes = await runToolCalls(ledger, run.fork(`turn-${turn}`), calls, {
    'crm.lookup': { readOnly: true, perform: ({ name }) => crm.find(name) },
    'email.send': {
      perform: ({ to, body }, effect) => mailer.send(to, body, { idempotencyKey: effect.key }),
      safeToRepeat: true,
      reconcile: async (record) => {
        const found = await mailer.lookup(record.key);
        return found ? { state: 'performed', result: found.id } : { state: 'not-performed' };
      },
    },
  });
  messages.push({ role: 'user', content: toAnthropicToolResults(outcomes) });
}
```

`fromOpenAI` reads Chat Completions `tool_calls` and Responses API `function_call` items the same way, with `toOpenAIToolMessages` and `toOpenAIFunctionOutputs` on the way back. OpenAI arguments are a JSON *string*; they are parsed before hashing, so a replay that emits `{"cc":…,"to":…}` where the run recorded `{"to":…,"cc":…}` is the same call rather than divergence.

### The retry the ledger never sees

Hand a model `request timed out` as an ordinary tool error and it does the reasonable thing: it calls the tool again. That is a new turn, a new position, a new key — and if the first request landed, a second email, sent by a loop that never retried anything.

So each call comes back as one of three outcomes, and they are worded differently to the model:

| `status` | Means | The model is told |
|---|---|---|
| `done` | It happened — now, or in an earlier attempt (`replayed: true`) | the result |
| `not-performed` | The tool vouches nothing was sent: `EffectNotPerformed`, an unknown tool name, a failed `readOnly` call | the error; it may try again |
| `unresolved` | It may have happened: a timeout, a claim still in flight, a crash window nothing could reconcile | that the outcome is unknown and **not** to call it again |

Per-call failures do not throw, because the other calls in the turn still need their results delivered. Divergence does — it is not about one call, it means the replay is no longer the run it claims to be.

`examples/agent-loop.mjs` is the whole loop with a scripted model: it sends two emails, is killed before the transcript is saved, replays from the top under fresh call ids, and has still sent two.

```bash
npm run build && node examples/agent-loop.mjs
```

## Known limitations

**A replay has to reproduce the model's decisions, not just the run id.** Positional keys assume turn 3 of the replay is turn 3 of the run. Re-sample the model at a non-zero temperature and it may ask for something else; that is reported as divergence rather than performed, but it is not repaired. Replay from a saved transcript where there is one, and let the ledger cover the turn that was in flight.


**`safeToRepeat` is a promise the ledger cannot verify.** It asserts the tool sends the effect key to the provider as an idempotency key. If it does not, a lapsed claim will duplicate, and nothing here will notice.

**Ordinals shift if a replay skips an effect.** Keys are positional within a context, so a replay that conditionally skips one re-numbers everything after it. Divergence detection catches this — the tool and argument hash will not match — but it surfaces as an error, not a repair. Give conditional work its own `fork` label.

**No durable store ships with this package.** `createMemoryStore` is the reference implementation and the worked example of what `claim`, `takeover`, `settle`, and `discard` must guarantee. A real store needs `INSERT … ON CONFLICT DO NOTHING RETURNING`, or a conditional put — a read-then-write loop reintroduces every race this module closes.

**`force` on manual recovery can duplicate a live effect.** It is named to be uncomfortable for that reason.

## What the adversarial review caught

Five rounds. Every round found a way for the same email to go out twice:

- A losing caller reconciled a claim that was still live, got a truthful *not performed*, and sent.
- Reconciliation reused the stalled worker's own fencing token, so it fenced nobody.
- A recorded timeout was treated as safer than a lapsed claim — it is not; the request may still be queued.
- Takeover reconciled the pre-takeover snapshot and settled it, writing the old owner back and undoing the token it had just minted.
- A worker paused past its lease resumed and `settle` **recreated** the record an operator had just discarded, because "no record" was read as "nothing to fence against".
- Manual settle and discard were unconditional, so an operator could overwrite a result arriving that instant.
- `Array.prototype.map` skips holes, so `[]` and `[,]` hashed identically.

And one found later, the same way: a worker whose claim had been taken over, and whose tool then reported `EffectNotPerformed`, was handed the store's fencing error instead — so its caller could no longer tell *nothing was sent* from *something went wrong*.

## Test

```bash
npm install
npm test   # 80 tests: forks, replays, leases, takeover races, divergence, argument collisions, tool-call adapters
```

## License

MIT
