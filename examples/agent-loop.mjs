// A whole agent loop, crashed and replayed, with no API key.
//
//   npm run build && node examples/agent-loop.mjs
//
// The "model" is scripted, but it answers in the Anthropic Messages shape
// and — like the real one — mints a fresh tool_use id every time it is
// asked. That is the detail that breaks a ledger keyed on the call id.

import {
  Causal,
  EffectLedger,
  EffectNotPerformed,
  createMemoryStore,
  fromAnthropic,
  runToolCalls,
  toAnthropicToolResults,
} from '../dist/index.js';

// Stands in for a durable store: it outlives the "process" that crashes.
const ledger = new EffectLedger(createMemoryStore());

const outbox = [];
const handlers = {
  'crm.lookup': {
    readOnly: true,
    perform: async ({ name }) => ({ email: `${name}@example.com` }),
  },
  'email.send': async ({ to, subject }, effect) => {
    if (!to.includes('@')) throw new EffectNotPerformed(`"${to}" is not an address`);
    // effect.key is what a real mailer would be sent as its idempotency key.
    outbox.push({ to, subject, idempotencyKey: effect.key });
    return { messageId: `msg-${outbox.length}` };
  },
};

let minted = 0;
const toolUse = (name, input) => ({ type: 'tool_use', id: `toolu_${++minted}`, name, input });

/** Turn N of the script, given the transcript so far. */
function model(messages) {
  const turn = messages.filter((message) => message.role === 'assistant').length;
  if (turn === 0) return { role: 'assistant', content: [toolUse('crm.lookup', { name: 'ada' })] };
  if (turn === 1) {
    return {
      role: 'assistant',
      content: [
        { type: 'text', text: 'Found her. Sending the invite and the reminder.' },
        toolUse('email.send', { to: 'ada@example.com', subject: 'Invite' }),
        toolUse('email.send', { to: 'ada@example.com', subject: 'Reminder' }),
      ],
    };
  }
  return { role: 'assistant', content: [{ type: 'text', text: 'Both sent.' }] };
}

async function run(runId, { crashAfterTurn } = {}) {
  const root = Causal.root(runId);
  const messages = [{ role: 'user', content: 'Invite Ada, and send her a reminder.' }];
  for (let turn = 0; ; turn++) {
    const response = model(messages);
    messages.push(response);
    const calls = fromAnthropic(response);
    if (calls.length === 0) return messages;

    // One causal context per model response: the key is (turn, position).
    const outcomes = await runToolCalls(ledger, root.fork(`turn-${turn}`), calls, handlers);
    for (const outcome of outcomes) {
      console.log(
        `  turn ${turn}  ${outcome.call.id.padEnd(8)} ${outcome.call.name.padEnd(11)}`,
        outcome.replayed ? 'served from ledger' : outcome.status,
      );
    }
    if (turn === crashAfterTurn) throw new Error('process killed before the transcript was saved');
    messages.push({ role: 'user', content: toAnthropicToolResults(outcomes) });
  }
}

console.log('first attempt');
await run('run-42', { crashAfterTurn: 1 }).catch((error) => console.log(`  ✗ ${error.message}`));

console.log('replay, from the top, same run id');
await run('run-42');

console.log(`\nemails actually sent: ${outbox.length}`);
for (const mail of outbox) console.log(`  ${mail.subject} → ${mail.to}  (key ${mail.idempotencyKey})`);
if (outbox.length !== 2) {
  console.error('expected exactly two emails');
  process.exit(1);
}
