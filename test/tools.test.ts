import { describe, expect, it } from 'vitest';
import {
  Causal,
  EffectLedger,
  EffectNotPerformed,
  LedgerError,
  SettlementError,
  UnresolvedEffectError,
  createMemoryStore,
  describeOutcome,
  fromAnthropic,
  fromOpenAI,
  runToolCalls,
  toAnthropicToolResults,
  toOpenAIFunctionOutputs,
  toOpenAIToolMessages,
  type LedgerStore,
} from '../src/index.js';

const anthropicTurn = (id: string, input: unknown = { to: 'ada@example.com' }) => ({
  role: 'assistant',
  content: [
    { type: 'text', text: 'Sending that now.' },
    { type: 'tool_use', id, name: 'email.send', input },
  ],
});

// ---------------------------------------------------------------------------
// Reading the provider shapes
// ---------------------------------------------------------------------------

describe('fromAnthropic', () => {
  it('reads tool_use blocks from a message or its content, in order', () => {
    const message = {
      role: 'assistant',
      content: [
        { type: 'text', text: 'two things' },
        { type: 'tool_use', id: 'toolu_1', name: 'a', input: { x: 1 } },
        { type: 'tool_use', id: 'toolu_2', name: 'b', input: {} },
      ],
    };
    const expected = [
      { id: 'toolu_1', name: 'a', input: { x: 1 } },
      { id: 'toolu_2', name: 'b', input: {} },
    ];
    expect(fromAnthropic(message)).toEqual(expected);
    expect(fromAnthropic(message.content)).toEqual(expected);
  });

  it('is empty for a turn with no tool calls, and refuses a block with no id', () => {
    expect(fromAnthropic({ role: 'assistant', content: 'done' })).toEqual([]);
    expect(fromAnthropic(undefined)).toEqual([]);
    expect(() => fromAnthropic([{ type: 'tool_use', name: 'a', input: {} }])).toThrow(LedgerError);
  });
});

describe('fromOpenAI', () => {
  it('reads Chat Completions tool_calls and parses the argument string', () => {
    const message = {
      role: 'assistant',
      content: null,
      tool_calls: [
        { id: 'call_1', type: 'function', function: { name: 'email.send', arguments: '{"to":"a"}' } },
        { id: 'call_2', type: 'function', function: { name: 'noop', arguments: '' } },
      ],
    };
    const expected = [
      { id: 'call_1', name: 'email.send', input: { to: 'a' } },
      { id: 'call_2', name: 'noop', input: {} },
    ];
    expect(fromOpenAI(message)).toEqual(expected);
    expect(fromOpenAI(message.tool_calls)).toEqual(expected);
    expect(fromOpenAI({ id: 'chatcmpl-1', choices: [{ index: 0, message }] })).toEqual(expected);
    expect(fromOpenAI({ id: 'chatcmpl-2', choices: [] })).toEqual([]);
  });

  it('reads Responses API function_call items, correlating on call_id', () => {
    const response = {
      output: [
        { type: 'reasoning', id: 'rs_1', summary: [] },
        { type: 'function_call', id: 'fc_1', call_id: 'call_9', name: 'email.send', arguments: '{"to":"a"}' },
      ],
    };
    expect(fromOpenAI(response)).toEqual([{ id: 'call_9', name: 'email.send', input: { to: 'a' } }]);
  });

  it('refuses arguments that are not JSON rather than passing the text through', () => {
    const broken = [{ id: 'call_1', type: 'function', function: { name: 'x', arguments: '{"to":' } }];
    expect(() => fromOpenAI(broken)).toThrow(/call_1.*not valid JSON/);
  });
});

// ---------------------------------------------------------------------------
// The provider's call id is not the key
// ---------------------------------------------------------------------------

describe('runToolCalls', () => {
  it('performs once when a replay re-samples the model and gets fresh call ids', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    const sent: string[] = [];
    const handlers = {
      'email.send': async (input: { to: string }) => {
        sent.push(input.to);
        return { messageId: `m-${sent.length}` };
      },
    };

    const first = await runToolCalls(
      ledger,
      Causal.root('run-1').fork('turn-0'),
      fromAnthropic(anthropicTurn('toolu_AAA')),
      handlers,
    );
    const replay = await runToolCalls(
      ledger,
      Causal.root('run-1').fork('turn-0'),
      fromAnthropic(anthropicTurn('toolu_BBB')),
      handlers,
    );

    expect(sent).toEqual(['ada@example.com']);
    expect(first[0]).toMatchObject({ status: 'done', replayed: false });
    expect(replay[0]).toMatchObject({ status: 'done', replayed: true, result: { messageId: 'm-1' } });
    expect(replay[0]?.key).toBe(first[0]?.key);
    // The result still answers the id THIS response used.
    expect(toAnthropicToolResults(replay)).toEqual([
      { type: 'tool_result', tool_use_id: 'toolu_BBB', content: '{"messageId":"m-1"}' },
    ]);
  });

  it('does not read reordered OpenAI argument text as divergence', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    let sends = 0;
    const handlers = { 'email.send': async () => `sent-${++sends}` };
    const turn = (id: string, args: string) => [
      { id, type: 'function', function: { name: 'email.send', arguments: args } },
    ];

    await runToolCalls(ledger, Causal.root('r').fork('t0'), fromOpenAI(turn('call_1', '{"to":"a","cc":"b"}')), handlers);
    const replay = await runToolCalls(
      ledger,
      Causal.root('r').fork('t0'),
      fromOpenAI(turn('call_2', '{ "cc": "b", "to": "a" }')),
      handlers,
    );

    expect(sends).toBe(1);
    expect(toOpenAIToolMessages(replay)).toEqual([
      { role: 'tool', tool_call_id: 'call_2', content: 'sent-1' },
    ]);
    expect(toOpenAIFunctionOutputs(replay)).toEqual([
      { type: 'function_call_output', call_id: 'call_2', output: 'sent-1' },
    ]);
  });

  it('treats the same call twice in one turn as two effects', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    let sends = 0;
    const calls = [
      { id: 'a', name: 'remind', input: { who: 'ada' } },
      { id: 'b', name: 'remind', input: { who: 'ada' } },
    ];
    const outcomes = await runToolCalls(ledger, Causal.root('r').fork('t0'), calls, {
      remind: async () => ++sends,
    });
    expect(sends).toBe(2);
    expect(outcomes[0]?.key).not.toBe(outcomes[1]?.key);
  });

  it('keys by the order the model emitted the calls, not the order they finish', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    const calls = [
      { id: 'a', name: 'slow', input: {} },
      { id: 'b', name: 'fast', input: {} },
    ];
    const seen: string[] = [];
    const handlers = {
      slow: async (_: unknown, effect: { key: string }) => {
        await new Promise((resolve) => setTimeout(resolve, 15));
        seen.push('slow');
        return effect.key;
      },
      fast: async (_: unknown, effect: { key: string }) => {
        seen.push('fast');
        return effect.key;
      },
    };
    const outcomes = await runToolCalls(ledger, Causal.root('r').fork('t0'), calls, handlers);

    const expected = Causal.root('r').fork('t0');
    expect(seen).toEqual(['fast', 'slow']);
    expect(outcomes.map((outcome) => outcome.call.id)).toEqual(['a', 'b']);
    // The handler is handed the same key the outcome reports — the one to
    // forward as a provider-side idempotency key.
    expect(outcomes.map((outcome) => outcome.result)).toEqual([expected.next(), expected.next()]);
  });

  it('tells the model NOT to retry a failure that may have landed', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    let attempts = 0;
    const handlers = {
      'email.send': async () => {
        attempts++;
        throw new Error('socket hang up');
      },
    };
    const turn = () => Causal.root('r').fork('t0');

    const [outcome] = await runToolCalls(ledger, turn(), fromAnthropic(anthropicTurn('toolu_1')), handlers);
    expect(outcome).toMatchObject({ status: 'unresolved', replayed: false });

    const [block] = toAnthropicToolResults([outcome!]);
    expect(block).toMatchObject({ tool_use_id: 'toolu_1', is_error: true });
    expect(block?.content).toMatch(/unknown — it may already have taken effect/);
    expect(block?.content).toMatch(/Do not call it again/);
    expect(block?.content).toMatch(/socket hang up/);

    // A replay of the turn does not quietly have another go.
    const [again] = await runToolCalls(ledger, turn(), fromAnthropic(anthropicTurn('toolu_2')), handlers);
    expect(attempts).toBe(1);
    expect(again?.status).toBe('unresolved');
    expect(again?.error).toBeInstanceOf(UnresolvedEffectError);
  });

  it('offers a retry only when the tool vouches that nothing was sent', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    let attempts = 0;
    const handlers = {
      'email.send': async () => {
        if (++attempts === 1) throw new EffectNotPerformed('recipient rejected');
        return 'sent';
      },
    };
    const turn = () => Causal.root('r').fork('t0');

    const [refused] = await runToolCalls(ledger, turn(), fromAnthropic(anthropicTurn('toolu_1')), handlers);
    expect(refused?.status).toBe('not-performed');
    expect(describeOutcome(refused!)).toBe('email.send was not performed: recipient rejected');
    expect(toAnthropicToolResults([refused!])[0]?.is_error).toBe(true);

    // The key was released, so the replay performs.
    const [sent] = await runToolCalls(ledger, turn(), fromAnthropic(anthropicTurn('toolu_2')), handlers);
    expect(sent).toMatchObject({ status: 'done', result: 'sent', replayed: false });
  });

  it('reports a tool the model invented as not performed, and records nothing', async () => {
    const store = createMemoryStore();
    const ledger = new EffectLedger(store);
    const calls = [
      { id: 'a', name: 'email.sned', input: {} },
      // Inherited members of the handler map are not tools.
      { id: 'b', name: 'constructor', input: {} },
    ];
    const outcomes = await runToolCalls(ledger, Causal.root('r').fork('t0'), calls, {
      'email.send': async () => 'sent',
    });
    expect(outcomes.map((outcome) => outcome.status)).toEqual(['not-performed', 'not-performed']);
    expect(describeOutcome(outcomes[0]!)).toMatch(/No tool named "email.sned"/);
    expect(store.records.size).toBe(0);
  });

  it('runs a read-only tool every time without re-keying the effects after it', async () => {
    const store = createMemoryStore();
    const ledger = new EffectLedger(store);
    let searches = 0;
    let sends = 0;
    const calls = [
      { id: 'a', name: 'search', input: { q: 'ada' } },
      { id: 'b', name: 'email.send', input: { to: 'ada' } },
    ];
    const send = async () => `sent-${++sends}`;
    const search = async () => `hits-${++searches}`;

    const first = await runToolCalls(ledger, Causal.root('r').fork('t0'), calls, {
      search: { perform: search, readOnly: true },
      'email.send': send,
    });
    // Same turn, with `search` no longer marked read-only.
    expect(store.records.size).toBe(1);
    const second = await runToolCalls(ledger, Causal.root('r').fork('t0'), calls, {
      search,
      'email.send': send,
    });

    expect(searches).toBe(2);
    expect(sends).toBe(1);
    expect(second[1]).toMatchObject({ result: 'sent-1', replayed: true });
    expect(second[1]?.key).toBe(first[1]?.key);
  });

  it('passes reconcile and safeToRepeat through to the ledger', async () => {
    const store = createMemoryStore();
    const ledger = new EffectLedger(store);
    const turn = () => Causal.root('r').fork('t0');
    const calls = [{ id: 'toolu_1', name: 'pay', input: { cents: 500 } }];
    let attempts = 0;

    await runToolCalls(ledger, turn(), calls, {
      pay: async () => {
        attempts++;
        throw new Error('timeout');
      },
    });
    const [outcome] = await runToolCalls(ledger, turn(), calls, {
      pay: {
        perform: async () => `charge-${++attempts}`,
        reconcile: async (record, call) => {
          expect(record.tool).toBe('pay');
          expect(call.id).toBe('toolu_1');
          return { state: 'performed', result: 'charge-found' };
        },
      },
    });

    expect(attempts).toBe(1);
    expect(outcome).toMatchObject({ status: 'done', result: 'charge-found', replayed: true });
  });

  it('throws divergence for the turn, after the other calls have finished', async () => {
    const ledger = new EffectLedger(createMemoryStore());
    const turn = () => Causal.root('r').fork('t0');
    const sent: string[] = [];
    const handlers = {
      'email.send': async (input: { to: string }) => {
        await new Promise((resolve) => setTimeout(resolve, 5));
        sent.push(input.to);
        return 'sent';
      },
    };

    await runToolCalls(ledger, turn(), [{ id: 'a', name: 'email.send', input: { to: 'ada' } }], handlers);
    const replay = runToolCalls(
      ledger,
      turn(),
      [
        { id: 'b', name: 'email.send', input: { to: 'grace' } },
        { id: 'c', name: 'email.send', input: { to: 'lin' } },
      ],
      handlers,
    );

    await expect(replay).rejects.toMatchObject({ code: 'divergence' });
    // The diverged call was not performed; its sibling was not abandoned mid-flight.
    expect(sent).toEqual(['ada', 'lin']);
  });

  it('reports an effect whose result could not be recorded as done — it happened', async () => {
    const inner = createMemoryStore();
    const store: LedgerStore = {
      ...inner,
      settle: async () => {
        throw new Error('disk full');
      },
    };
    const ledger = new EffectLedger(store);
    const [outcome] = await runToolCalls(
      ledger,
      Causal.root('r').fork('t0'),
      [{ id: 'a', name: 'email.send', input: {} }],
      { 'email.send': async () => 'sent' },
    );
    expect(outcome).toMatchObject({ status: 'done', result: 'sent' });
    expect(outcome?.error).toBeInstanceOf(SettlementError);
    expect(toAnthropicToolResults([outcome!])[0]).toEqual({
      type: 'tool_result',
      tool_use_id: 'a',
      content: 'sent',
    });
  });
});
