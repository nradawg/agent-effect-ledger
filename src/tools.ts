/**
 * The shapes a model actually hands you, run through the ledger.
 *
 * A tool call arrives with an id the provider minted: `toolu_01…` from
 * Anthropic, `call_…` from OpenAI. It looks like an idempotency key and
 * is the wrong one. A replay that re-samples the model gets a fresh id
 * for the same decision, so a ledger keyed on it performs the effect
 * again; a ledger that hashes it into the arguments reports every replay
 * as divergence. The id is correlation — it says which result answers
 * which call — and nothing else.
 *
 * So the key is the call's POSITION: which turn, and which call within
 * it. The id is carried through to the result and kept out of both the
 * key and the argument hash.
 *
 * The other thing an agent loop adds is a retry the ledger never sees.
 * Hand a model "request timed out" as an ordinary tool error and it does
 * the reasonable thing: calls the tool again. That is a new turn, a new
 * position, a new key — and a second email if the first one landed. So a
 * failure that may have reached the far side is reported to the model as
 * exactly that, with an instruction not to repeat it, and only a failure
 * the tool vouches for (`EffectNotPerformed`) is offered as retryable.
 */

import { type Causal, LedgerError } from './key.js';
import {
  type EffectLedger,
  EffectNotPerformed,
  type EffectRecord,
  type Reconciliation,
  SettlementError,
} from './ledger.js';

/** One tool call, whichever provider it came from. */
export interface ToolCall {
  /** The provider's id for the call. Correlation only — never the key. */
  id: string;
  name: string;
  /** Parsed arguments. */
  input: unknown;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

/**
 * Tool calls from an Anthropic Messages API response.
 *
 * Accepts the message itself or its `content` array, and keeps the
 * `tool_use` blocks in the order the model emitted them.
 */
export function fromAnthropic(message: unknown): ToolCall[] {
  const content = isObject(message) && !Array.isArray(message) ? message.content : message;
  if (!Array.isArray(content)) return [];
  const calls: ToolCall[] = [];
  for (const block of content) {
    if (!isObject(block) || block.type !== 'tool_use') continue;
    if (typeof block.id !== 'string' || typeof block.name !== 'string') {
      throw new LedgerError('A tool_use block is missing its id or name', 'badArgs');
    }
    calls.push({ id: block.id, name: block.name, input: block.input });
  }
  return calls;
}

/**
 * Tool calls from an OpenAI response.
 *
 * Accepts a Chat Completions response or its assistant message
 * (`tool_calls`), a bare `tool_calls` array, or a Responses API response
 * or `output` array (`function_call` items).
 *
 * Arguments arrive as a JSON STRING and are parsed here, because the
 * string is not the argument: `{"to":"a","cc":"b"}` and
 * `{"cc":"b","to":"a"}` are the same call, and hashing the text would
 * report a replay that reordered two keys as divergence.
 */
export function fromOpenAI(message: unknown): ToolCall[] {
  let source = message;
  // A whole Chat Completions response: the calls are on the first choice.
  if (isObject(source) && Array.isArray(source.choices)) {
    const choice: unknown = source.choices[0];
    source = isObject(choice) ? choice.message : undefined;
  }
  const items =
    isObject(source) && !Array.isArray(source) ? (source.tool_calls ?? source.output) : source;
  if (!Array.isArray(items)) return [];
  const calls: ToolCall[] = [];
  for (const item of items) {
    if (!isObject(item)) continue;
    const fn = isObject(item.function) ? item.function : item.type === 'function_call' ? item : undefined;
    if (!fn) continue;
    const id = typeof item.call_id === 'string' ? item.call_id : item.id;
    if (typeof id !== 'string' || typeof fn.name !== 'string') {
      throw new LedgerError('A tool call is missing its id or function name', 'badArgs');
    }
    calls.push({ id, name: fn.name, input: parseArguments(id, fn.name, fn.arguments) });
  }
  return calls;
}

function parseArguments(id: string, name: string, raw: unknown): unknown {
  if (typeof raw !== 'string') return raw;
  if (raw.trim() === '') return {};
  try {
    return JSON.parse(raw) as unknown;
  } catch {
    // Not passed through as a string. A handler that received the raw
    // text would have to guess at it, and the hash would pin a typo.
    throw new LedgerError(
      `Tool call ${id} (${name}) carries arguments that are not valid JSON`,
      'badArgs',
    );
  }
}

/** What a handler is told about the effect it is performing. */
export interface ToolEffect {
  /**
   * The effect key. Send it to the provider as the idempotency key — that
   * is the promise `safeToRepeat` makes.
   */
  key: string;
  call: ToolCall;
}

export interface ToolHandler {
  /**
   * `input` is whatever the model sent, which no type here can vouch for.
   * It is `any` rather than `unknown` so a handler can declare the shape
   * it validates against without a cast at every registration.
   */
  perform: (input: any, effect: ToolEffect) => Promise<unknown>;
  /** See `EffectSpec.reconcile`. */
  reconcile?: (record: EffectRecord, call: ToolCall) => Promise<Reconciliation>;
  /** See `EffectSpec.safeToRepeat`. */
  safeToRepeat?: boolean;
  /**
   * The tool changes nothing — a search, a lookup.
   *
   * It runs every time and is never recorded. It still takes a position,
   * so marking a tool read-only later does not re-key the effects after it.
   */
  readOnly?: boolean;
}

export type ToolHandlers = Record<string, ToolHandler | ToolHandler['perform']>;

export interface ToolOutcome {
  call: ToolCall;
  /** The effect key this call was performed under. */
  key: string;
  /**
   * `done` — the effect happened, now or in an earlier attempt.
   * `not-performed` — it did not, and the tool or the ledger vouches for
   *   that: `EffectNotPerformed`, an unknown tool, arguments that cannot
   *   be hashed. Safe to offer the model another go.
   * `unresolved` — it may have. A timeout, a claim still in flight, a
   *   crash window nothing could reconcile. NOT safe to repeat.
   */
  status: 'done' | 'not-performed' | 'unresolved';
  result?: unknown;
  error?: unknown;
  /** True when the result was served from the ledger rather than performed by this call. */
  replayed: boolean;
}

/**
 * Run one turn's tool calls through the ledger.
 *
 * `turn` is the causal context for THIS model response — `run.fork('turn-3')`,
 * not the run's root — so calls are keyed by turn and by position within
 * it. Keys are issued up front, in the order the model emitted the calls,
 * and the calls then run concurrently: the order they finish in does not
 * move any of them.
 *
 * Per-call failures come back as outcomes rather than throwing, because
 * the other calls in the turn still need their results delivered. The
 * exception is divergence, which is not about one call: the replay took a
 * different path than the run it is replaying, and no result recorded for
 * this turn answers it. That is thrown, once every call has stopped.
 */
export async function runToolCalls(
  ledger: EffectLedger,
  turn: Causal,
  calls: readonly ToolCall[],
  handlers: ToolHandlers,
): Promise<ToolOutcome[]> {
  const keyed = calls.map((call) => ({ call, key: turn.next() }));
  let diverged: LedgerError | undefined;

  const outcomes = await Promise.all(
    keyed.map(async ({ call, key }): Promise<ToolOutcome> => {
      const entry = Object.hasOwn(handlers, call.name) ? handlers[call.name] : undefined;
      const handler = typeof entry === 'function' ? { perform: entry } : entry;
      let performed = false;
      try {
        if (!handler) throw new EffectNotPerformed(`No tool named ${JSON.stringify(call.name)}`);
        const perform = (): Promise<unknown> => {
          performed = true;
          return handler.perform(call.input, { key, call });
        };
        const reconcile = handler.reconcile;
        const result = handler.readOnly
          ? await perform()
          : await ledger.once(key, {
              tool: call.name,
              args: call.input,
              perform,
              reconcile: reconcile ? (record) => reconcile(record, call) : undefined,
              safeToRepeat: handler.safeToRepeat,
            });
        return { call, key, status: 'done', result, replayed: !performed };
      } catch (error) {
        if (error instanceof SettlementError) {
          // The effect HAPPENED. Telling the model otherwise invites it to
          // do it again; the storage failure rides along for the caller.
          return { call, key, status: 'done', result: error.result, error, replayed: false };
        }
        if (error instanceof LedgerError && error.code === 'divergence') diverged ??= error;
        const vouched =
          error instanceof EffectNotPerformed ||
          (error instanceof LedgerError && error.code === 'badArgs') ||
          handler?.readOnly === true;
        return {
          call,
          key,
          status: vouched ? 'not-performed' : 'unresolved',
          error,
          replayed: false,
        };
      }
    }),
  );

  if (diverged) throw diverged;
  return outcomes;
}

function text(value: unknown): string {
  if (typeof value === 'string') return value;
  if (value === undefined) return 'ok';
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

/**
 * What the model is told. The wording of the `unresolved` case is the
 * point of this module: it has to stop the model from retrying something
 * the ledger could not prove was safe to retry.
 */
export function describeOutcome(outcome: ToolOutcome): string {
  if (outcome.status === 'done') return text(outcome.result);
  const reason = outcome.error instanceof Error ? outcome.error.message : text(outcome.error);
  if (outcome.status === 'not-performed') {
    return `${outcome.call.name} was not performed: ${reason}`;
  }
  return (
    `The outcome of ${outcome.call.name} is unknown — it may already have taken effect. ` +
    `Do not call it again for this request; tell the user it needs to be checked. (${reason})`
  );
}

/** `tool_result` blocks for the next Anthropic user message, in call order. */
export function toAnthropicToolResults(outcomes: readonly ToolOutcome[]): Array<{
  type: 'tool_result';
  tool_use_id: string;
  content: string;
  is_error?: true;
}> {
  return outcomes.map((outcome) => ({
    type: 'tool_result',
    tool_use_id: outcome.call.id,
    content: describeOutcome(outcome),
    ...(outcome.status === 'done' ? {} : { is_error: true as const }),
  }));
}

/** `role: 'tool'` messages for OpenAI Chat Completions, in call order. */
export function toOpenAIToolMessages(
  outcomes: readonly ToolOutcome[],
): Array<{ role: 'tool'; tool_call_id: string; content: string }> {
  return outcomes.map((outcome) => ({
    role: 'tool',
    tool_call_id: outcome.call.id,
    content: describeOutcome(outcome),
  }));
}

/** `function_call_output` items for the OpenAI Responses API, in call order. */
export function toOpenAIFunctionOutputs(
  outcomes: readonly ToolOutcome[],
): Array<{ type: 'function_call_output'; call_id: string; output: string }> {
  return outcomes.map((outcome) => ({
    type: 'function_call_output',
    call_id: outcome.call.id,
    output: describeOutcome(outcome),
  }));
}
