/**
 * Wire translation for Google-hosted Anthropic models on Vertex AI: the request
 * body Vertex accepts, the two endpoint shapes (global and regional), the SSE
 * event stream it answers with, and the failure envelope it refuses with.
 *
 * Everything here is pure: the adapter feeds it bytes and yields the chunks it
 * returns, so the protocol is testable without a harness or a network.
 *
 * Vertex serves Claude through the publisher endpoint rather than Anthropic's
 * own API, which changes three things this module owns: the path
 * (`…/publishers/anthropic/models/{model}:streamRawPredict`), a body carrying
 * `anthropic_version` and no `model` field, and a bearer token instead of an
 * `x-api-key` header.
 *
 * @module dsh-google-vertex/wire
 */

import { systemParts as collectSystemParts, takeCounters, toolInput } from './wire-shared.ts'
// The three provider-neutral codes are the harness's own; imported for local use
// and re-exported so callers keep importing them from here.
import {
  CONTEXT_WINDOW_EXCEEDED_CODE,
  EMPTY_RESPONSE_CODE,
  QUOTA_EXCEEDED_CODE,
} from '@deepseek-ai/dsh-llm'
export { CONTEXT_WINDOW_EXCEEDED_CODE, EMPTY_RESPONSE_CODE, QUOTA_EXCEEDED_CODE }
import type {
  ContentBlock,
  FinishReason,
  GenerateOptions,
  LlmFailure,
  StreamChunk,
  TokenUsage,
  ToolSchema,
} from './host.ts'

/** Vertex's Anthropic API version marker; required in every request body. */
const VERTEX_ANTHROPIC_VERSION = 'vertex-2023-10-16'

/** Endpoint host used when no region is configured. */
export const DEFAULT_LOCATION = 'global'

/**
 * Default bound on the interval between two stream reads, in milliseconds.
 * Matches the shipped remote adapters (`llm-deepseek/src/common/defaults.ts`).
 */
export const DEFAULT_STREAM_IDLE_TIMEOUT_MS = 300_000

/** Largest delay `setTimeout` schedules without clamping it to one millisecond. */
export const MAX_TIMER_DELAY_MS = 2_147_483_647

/**
 * Host for a location. `global` has no region prefix: the documented global
 * endpoint is `aiplatform.googleapis.com`, and `global-aiplatform…` is not a
 * host Vertex answers on.
 * @param location - configured or defaulted region, or `global`.
 * @returns the origin, without a trailing slash.
 */
export function endpointOrigin(location: string): string {
  return location === DEFAULT_LOCATION
    ? 'https://aiplatform.googleapis.com'
    : `https://${location}-aiplatform.googleapis.com`
}

/**
 * The streaming publisher path for one model.
 * @param project - Google Cloud project id.
 * @param location - region, or `global`.
 * @param model - publisher model id, e.g. `claude-sonnet-4-5`.
 * @returns the absolute request URL.
 */
export function endpointFor(project: string, location: string, model: string): string {
  const path = `/v1/projects/${encodeURIComponent(project)}/locations/${encodeURIComponent(location)}`
    + `/publishers/anthropic/models/${encodeURIComponent(model)}:streamRawPredict`
  return `${endpointOrigin(location)}${path}`
}

/** Cache marker Vertex honours on tools, system blocks, and message blocks. */
interface CacheControl {
  readonly type: 'ephemeral'
}

/** One text block on the wire. */
interface WireTextBlock {
  type: 'text'
  text: string
  cache_control?: CacheControl
}

/** One tool-result block on the wire. */
interface WireToolResultBlock {
  type: 'tool_result'
  tool_use_id: string
  content: string
  is_error?: boolean
  cache_control?: CacheControl
}

/** One tool-use block on the wire. */
interface WireToolUseBlock {
  type: 'tool_use'
  id: string
  name: string
  input: unknown
  cache_control?: CacheControl
}

/** One signed thinking block on the wire. */
interface WireThinkingBlock {
  type: 'thinking'
  thinking: string
  signature: string
}

/** One opaque redacted thinking block on the wire. */
interface WireRedactedThinkingBlock {
  type: 'redacted_thinking'
  data: string
}

/** Any wire content block this adapter emits. */
type WireContentBlock =
  | WireTextBlock
  | WireToolResultBlock
  | WireToolUseBlock
  | WireThinkingBlock
  | WireRedactedThinkingBlock

/** One wire message. */
export interface WireMessage {
  role: 'user' | 'assistant'
  content: WireContentBlock[]
}

/** One wire tool declaration. */
interface WireTool {
  name: string
  description: string
  input_schema: Record<string, unknown>
  cache_control?: CacheControl
}

/** Supported adaptive thinking effort tiers for Anthropic on Vertex AI. */
type AnthropicEffort = 'low' | 'medium' | 'high' | 'xhigh' | 'max'

const ANTHROPIC_EFFORTS: ReadonlySet<string> = new Set<AnthropicEffort>(['low', 'medium', 'high', 'xhigh', 'max'])

/** The request body `:streamRawPredict` accepts. */
interface WireRequestBody {
  anthropic_version: string
  stream: true
  max_tokens: number
  messages: WireMessage[]
  system?: WireTextBlock[]
  tools?: WireTool[]
  thinking?: { type: 'adaptive' }
  output_config?: { effort: AnthropicEffort }
  temperature?: number
  stop_sequences?: string[]
}

/** What the adapter needs to build a request and address the endpoint. */
export interface VertexWireConfig {
  project: string
  location: string
  /** Output cap materialized when a caller omits `maxTokens`. */
  maxTokens: number
}

/**
 * One cache breakpoint is only useful where Vertex can store a prefix, which is
 * every block type this adapter emits: the request never carries the provider's
 * own non-cacheable blocks.
 */
const CACHE_CONTROL: CacheControl = { type: 'ephemeral' }

/**
 * Flatten a tool-role message's content to the text Vertex accepts.
 *
 * The Gemini route sends a tool result the same way, so this is exported rather
 * than written twice.
 */
export function resultText(blocks: readonly ContentBlock[]): string {
  const parts: string[] = []
  for (const block of blocks) {
    if (block.type === 'text' && typeof block.text === 'string') parts.push(block.text)
    else if (block.type === 'tool-call') parts.push(`[tool call] ${String(block.name)}(${String(block.arguments)})`)
  }
  const joined = parts.join('')
  // An empty tool result is still a result: the provider rejects empty content.
  return joined.length > 0 ? joined : '(no output)'
}

/** Ensure a tool's JSON Schema is one Anthropic accepts. */
function inputSchema(parameters: Record<string, unknown>): Record<string, unknown> {
  return {
    type: 'object',
    ...parameters,
    properties: typeof parameters['properties'] === 'object' && parameters['properties'] !== null
      ? parameters['properties']
      : {},
  }
}

/** Read validated signed thinking/redacted_thinking replay blocks for an assistant message. */
function readAnthropicReplay(message: GenerateOptions['messages'][number], model: string): WireContentBlock[] | undefined {
  const source = message.source
  if (typeof source !== 'object' || source === null) return undefined
  const envelope = source.replayState as Record<string, unknown> | undefined
  if (typeof envelope !== 'object' || envelope === null) return undefined
  const response = envelope['response'] as Record<string, unknown> | undefined
  if (typeof response !== 'object' || response === null) return undefined
  if (response['kind'] !== 'google-vertex-anthropic' || response['version'] !== 1) return undefined
  if (model.length > 0 && response['model'] !== model) return undefined
  const raw = envelope['blocks']
  if (!Array.isArray(raw) || raw.length === 0) return undefined

  const replayed: WireContentBlock[] = []
  let visibleCount = 0
  for (const value of raw) {
    if (typeof value !== 'object' || value === null) return undefined
    const item = value as Record<string, unknown>
    switch (item['type']) {
      case 'thinking':
        if (typeof item['thinking'] !== 'string' || typeof item['signature'] !== 'string' || item['signature'].length === 0) {
          return undefined
        }
        replayed.push({ type: 'thinking', thinking: item['thinking'], signature: item['signature'] })
        break
      case 'redacted_thinking':
        if (typeof item['data'] !== 'string' || item['data'].length === 0) return undefined
        replayed.push({ type: 'redacted_thinking', data: item['data'] })
        break
      case 'text':
        if (typeof item['text'] === 'string' && item['text'].length > 0) {
          replayed.push({ type: 'text', text: item['text'] })
          visibleCount++
        }
        break
      case 'tool_use':
        if (typeof item['id'] !== 'string' || typeof item['name'] !== 'string' || typeof item['input'] !== 'object' || item['input'] === null) {
          return undefined
        }
        replayed.push({ type: 'tool_use', id: item['id'], name: item['name'], input: item['input'] })
        visibleCount++
        break
      default:
        return undefined
    }
  }
  const harnessVisibleCount = message.content.filter(
    block => (block.type === 'text' && typeof block.text === 'string' && block.text.length > 0) || block.type === 'tool-call',
  ).length
  if (visibleCount !== harnessVisibleCount) return undefined
  return replayed
}

/** Project one non-system harness message onto its wire content. */
function messageContent(message: GenerateOptions['messages'][number], model: string): WireContentBlock[] {
  if (message.role === 'assistant') {
    const replayed = readAnthropicReplay(message, model)
    if (replayed !== undefined) return replayed
  }
  const content: WireContentBlock[] = []
  for (const block of message.content) {
    switch (block.type) {
      case 'text':
        if (typeof block.text === 'string' && block.text.length > 0) content.push({ type: 'text', text: block.text })
        break
      case 'tool-call':
        content.push({
          type: 'tool_use',
          id: String(block.id),
          name: String(block.name),
          input: toolInput(String(block.arguments)),
        })
        break
      default:
        // Reasoning blocks without matching signed replayState belong to another
        // route or model and cannot be replayed verbatim to Anthropic.
        break
    }
  }
  return content
}

/**
 * Project one harness `tool`-role message onto the `tool_result` block Vertex
 * requires in the user turn that follows the assistant's `tool_use`.
 *
 * The harness attributes a tool result to the call on the message itself
 * (`toolCallId`, `isError`); the provider reads both from the block.
 */
function toolResultContent(message: GenerateOptions['messages'][number], model: string): WireContentBlock[] {
  const callId = message.toolCallId
  if (callId === undefined || callId.length === 0) return messageContent(message, model)
  return [{
    type: 'tool_result',
    tool_use_id: callId,
    content: resultText(message.content as readonly ContentBlock[]),
    ...message.isError === true ? { is_error: true } : {},
  }]
}

/**
 * Build the request body for one model call.
 *
 * History is projected block by block, consecutive same-role messages are
 * merged (the provider reads one turn per role), and three cache breakpoints are
 * placed: end of tools, end of system, and the final cacheable block of the conversation.
 * Those three make the static prefix and every earlier turn cacheable while the
 * growing tail is re-read.
 * @param options - the harness request.
 * @param config - project, location, and default output cap.
 * @returns the wire body.
 */
export function buildRequestBody(options: GenerateOptions, config: VertexWireConfig): WireRequestBody {
  const model = options.model
  const messages: WireMessage[] = []
  for (const message of options.messages) {
    if (message.role === 'system' || message.role === 'developer') continue
    const role = message.role === 'assistant' ? 'assistant' : 'user'
    const content = message.role === 'tool' ? toolResultContent(message, model) : messageContent(message, model)
    if (content.length === 0) continue
    const previous = messages.at(-1)
    if (previous !== undefined && previous.role === role) previous.content.push(...content)
    else messages.push({ role, content })
  }

  const systemParts = collectSystemParts(options)
  const system: WireTextBlock[] = systemParts.map(text => ({ type: 'text', text }))
  const tools: WireTool[] = (options.tools ?? []).map((tool: ToolSchema) => ({
    name: tool.name,
    description: tool.description,
    input_schema: inputSchema(tool.parameters),
  }))

  const lastTool = tools.at(-1)
  if (lastTool !== undefined) lastTool.cache_control = CACHE_CONTROL
  const lastSystem = system.at(-1)
  if (lastSystem !== undefined) lastSystem.cache_control = CACHE_CONTROL
  const lastMessage = messages.at(-1)
  if (lastMessage !== undefined) {
    // Anthropic rejects cache_control placed directly on thinking/redacted_thinking blocks.
    for (let i = lastMessage.content.length - 1; i >= 0; i--) {
      const candidate = lastMessage.content[i]
      if (candidate !== undefined && candidate.type !== 'thinking' && candidate.type !== 'redacted_thinking') {
        candidate.cache_control = CACHE_CONTROL
        break
      }
    }
  }

  const rawEffort = typeof options.reasoningEffort === 'string' ? options.reasoningEffort.toLowerCase() : undefined
  const effort = rawEffort !== undefined && ANTHROPIC_EFFORTS.has(rawEffort)
    ? rawEffort as AnthropicEffort
    : undefined
  const thinkingEnabled = effort !== undefined

  return {
    anthropic_version: VERTEX_ANTHROPIC_VERSION,
    stream: true,
    max_tokens: options.maxTokens ?? config.maxTokens,
    messages,
    ...system.length === 0 ? {} : { system },
    ...tools.length === 0 ? {} : { tools },
    ...thinkingEnabled ? { thinking: { type: 'adaptive' as const }, output_config: { effort } } : {},
    ...!thinkingEnabled && options.temperature !== undefined ? { temperature: options.temperature } : {},
    ...options.stop === undefined || options.stop.length === 0 ? {} : { stop_sequences: [...options.stop] },
  }
}

/** Raw usage counters as Vertex reports them. */
interface WireUsage {
  input_tokens?: number
  output_tokens?: number
  cache_read_input_tokens?: number
  cache_creation_input_tokens?: number
}

/**
 * Map Vertex's usage counters onto harness accounting.
 *
 * Vertex splits prompt tokens the way the harness does (`input_tokens` counts
 * only uncached input, with cache reads and writes reported separately), so the
 * fields transfer without arithmetic, and the total is their sum.
 * @param usage - the latest cumulative counters seen on the stream.
 * @returns disjoint harness counts.
 */
export function mapUsage(usage: WireUsage): TokenUsage {
  const input = usage.input_tokens ?? 0
  const output = usage.output_tokens ?? 0
  const cacheRead = usage.cache_read_input_tokens ?? 0
  const cacheWrite = usage.cache_creation_input_tokens ?? 0
  return {
    inputTokens: input,
    outputTokens: output,
    totalTokens: input + output + cacheRead + cacheWrite,
    ...cacheRead > 0 ? { cacheReadTokens: cacheRead } : {},
    ...cacheWrite > 0 ? { cacheWriteTokens: cacheWrite } : {},
  }
}

/**
 * Map one provider stop reason onto the harness vocabulary.
 *
 * `pause_turn` needs no case of its own: it cannot recur here, because this
 * adapter declares no server-executed tools, so the answer is complete, which
 * is what the default already reports for any reason the provider adds.
 * @param reason - the `stop_reason` Vertex reported, if any.
 * @returns the harness finish reason.
 */
export function mapStopReason(reason: string | undefined): FinishReason {
  switch (reason) {
    case 'max_tokens':
      return { kind: 'max-tokens' }
    case 'tool_use':
      return { kind: 'tool-calls' }
    case 'refusal':
      return {
        kind: 'error',
        failure: { message: 'google-vertex: the model refused to answer', code: 'REFUSAL' },
      }
    case 'model_context_window_exceeded':
      return {
        kind: 'error',
        failure: {
          message: 'google-vertex: the request exceeded the model context window',
          code: CONTEXT_WINDOW_EXCEEDED_CODE,
        },
      }
    default:
      return { kind: 'stop' }
  }
}

/**
 * Extract the provider's message, and Google's canonical `status` when the
 * envelope carries one, from a failure body.
 */
function failureDetail(body: string): { message: string; status: string } {
  try {
    const parsed: unknown = JSON.parse(body)
    if (typeof parsed === 'object' && parsed !== null) {
      const error = (parsed as Record<string, unknown>)['error']
      if (typeof error === 'object' && error !== null) {
        const fields = error as Record<string, unknown>
        const status = typeof fields['status'] === 'string' ? fields['status'] : ''
        if (typeof fields['message'] === 'string') return { message: fields['message'], status }
      }
      const message = (parsed as Record<string, unknown>)['message']
      if (typeof message === 'string') return { message, status: '' }
    }
  } catch {
    // Not JSON: the raw body is the most specific thing available.
  }
  return { message: body.slice(0, 300).replace(/\s+/g, ' ').trim(), status: '' }
}

/**
 * Classify a refused HTTP response.
 *
 * Two refusals carry a code of their own because the harness treats them
 * differently: an oversized request must not be retried, and an exhausted quota
 * is a capacity problem rather than an invalid one. Google names the quota in
 * the envelope's `status` (`RESOURCE_EXHAUSTED`), so that is read as well as
 * the message, exactly as {@link failureForEvent} reads an in-band envelope.
 * @param status - HTTP status.
 * @param body - response body text.
 * @param subject - route description named in the failure.
 * @param headers - HTTP response headers carrying an optional Retry-After.
 * @returns the failure to report.
 */
export function failureForStatus(status: number, body: string, subject: string, headers?: Headers): LlmFailure {
  const detail = failureDetail(body)
  const message = `google-vertex: ${subject}: HTTP ${status}${detail.message.length > 0 ? `: ${detail.message}` : ''}`
  const retry = headers?.get('retry-after')?.trim()
  const delay = retry === undefined ? NaN : /^\d+(?:\.\d+)?$/u.test(retry)
    ? Number(retry) * 1000 : /^[A-Za-z]/u.test(retry) ? Date.parse(retry) - Date.now() : NaN
  return {
    message, code: codeForDetail(`${detail.status} ${detail.message}`) ?? codeForStatus(status), status,
    ...(Number.isFinite(delay) && delay > 0 ? { providerRetryAfterMs: delay } : {}),
  }
}

/**
 * Canonical code for one HTTP status, shared by a refused response and by an
 * in-band error envelope naming the same condition numerically.
 * @param status - HTTP status, or the provider's numeric error code.
 * @returns the harness code.
 */
function codeForStatus(status: number): string {
  return status === 400 || status === 413 || status === 422
    ? 'INVALID_REQUEST'
    : status === 401 || status === 403
      ? 'AUTH'
      : status === 404
        ? 'NOT_FOUND'
        : status === 408 || status === 504
          ? 'TIMEOUT'
          : status === 429
            ? 'RATE_LIMIT'
            : status >= 500
              ? 'SERVER'
              : 'TRANSPORT'
}

/**
 * Canonical code for a refusal whose own words name a cause.
 * @param detail - the provider's message or error status text.
 * @returns the code, or undefined when the text names no special cause.
 */
function codeForDetail(detail: string): string | undefined {
  if (/prompt is too long|input (?:is )?too long|maximum context length|context length|too many tokens|exceeds the maximum/i.test(detail)) {
    return CONTEXT_WINDOW_EXCEEDED_CODE
  }
  if (/try again later|rate limit/i.test(detail)) return 'RATE_LIMIT'
  if (/RESOURCE_EXHAUSTED|quota/i.test(detail)) return QUOTA_EXCEEDED_CODE
  return undefined
}

/** Canonical code for Anthropic's named error type. */
function codeForErrorType(type: string): string {
  return type === 'overloaded_error'
    ? 'SERVER'
    : type === 'rate_limit_error'
      ? 'RATE_LIMIT'
      : type === 'authentication_error' || type === 'permission_error'
        ? 'AUTH'
        : type === 'invalid_request_error'
          ? 'INVALID_REQUEST'
          : 'SERVER'
}

/**
 * Canonical code for Google's `{code, message, status}` error envelope, which
 * classifies exactly as a refused body does: a named cause first, then the
 * numeric code.
 * @param fields - the envelope's own members.
 * @param message - its message, already read.
 * @returns the harness code.
 */
function codeForGoogleError(fields: Record<string, unknown>, message: string): string {
  const status = typeof fields['status'] === 'string' ? fields['status'] : ''
  const detail = codeForDetail(`${status} ${message}`)
  return detail ?? codeForStatus(typeof fields['code'] === 'number' ? fields['code'] : 500)
}

/**
 * Classify a stream-level `error` payload.
 *
 * Both publishers deliver one mid-stream: Anthropic's envelope names the
 * condition in `type`, and Google's in a canonical `status` plus a numeric
 * `code`. A provider error is what turns a mid-stream refusal into a terminal
 * failure instead of a truncated response.
 * @param error - the payload's `error` member.
 * @returns the failure to report.
 */
export function failureForEvent(error: unknown): LlmFailure {
  const fields = (typeof error === 'object' && error !== null ? error : {}) as Record<string, unknown>
  const message = typeof fields['message'] === 'string' ? fields['message'] : 'the provider reported an error'
  const type = fields['type']
  const code = typeof type === 'string'
    ? codeForErrorType(type)
    : codeForGoogleError(fields, message)
  return { message: `google-vertex: ${message}`, code }
}

/**
 * Decode one SSE record (everything up to a blank line) into its JSON payload.
 *
 * `event:` lines are ignored because every Vertex payload carries its own
 * `type`; `data:` lines are concatenated, which is what the SSE specification
 * requires for a multi-line payload.
 * @param record - one raw record, without its trailing blank line.
 * @returns the parsed payload, or undefined for a comment, ping, or malformed record.
 */
export function parseSseRecord(record: string): Record<string, unknown> | undefined {
  let payload = ''
  let found = false
  const length = record.length
  for (let cursor = 0; cursor <= length;) {
    let end = record.indexOf('\n', cursor)
    if (end === -1) end = length
    if (record.startsWith('data:', cursor)) {
      const value = record.slice(record.charCodeAt(cursor + 5) === 0x20 ? cursor + 6 : cursor + 5, end)
      payload = found ? `${payload}\n${value}` : value
      found = true
    }
    if (end === length) break
    cursor = end + 1
  }
  if (!found || payload.length === 0) return undefined
  try {
    const parsed: unknown = JSON.parse(payload)
    return typeof parsed === 'object' && parsed !== null ? parsed as Record<string, unknown> : undefined
  } catch {
    return undefined
  }
}

/**
 * Reassembles SSE records from arbitrarily split transport chunks.
 *
 * Line endings are normalized as text arrives, so a `\r\n` split across two
 * chunks still frames one record: a chunk-final CR is carried over and resolved
 * against the next chunk's first byte rather than normalized chunk by chunk.
 */
export class SseBuffer {
  #buffer = ''
  /** A trailing CR held back: the next chunk may carry the LF that pairs with it. */
  #pendingCr = false

  /**
   * Absorb one decoded chunk.
   * @param text - newly decoded text.
   * @returns every complete record it completes, in order.
   */
  push(text: string): string[] {
    // A CR at the end of a chunk cannot be classified yet: it is either the
    // first half of a CRLF whose LF opens the next chunk, or a lone CR. Holding
    // it back is what keeps a split CRLF one line ending: normalizing the
    // chunk on its own would turn the pair into two, framing a phantom record
    // and cutting a multi-line payload in half.
    let chunk = text
    if (this.#pendingCr) {
      // The held CR is a line ending either way; its LF, if this chunk opens
      // with one, is consumed by the pair and not a second ending.
      chunk = `\n${chunk.startsWith('\n') ? chunk.slice(1) : chunk}`
      this.#pendingCr = false
    }
    this.#pendingCr = chunk.endsWith('\r')
    const content = this.#pendingCr ? chunk.slice(0, -1) : chunk
    // The regex engine is only worth starting when the chunk carries a CR; a
    // body served with bare LF (the common case) is scanned once and kept.
    this.#buffer += content.includes('\r') ? content.replace(/\r\n?/g, '\n') : content
    const records = this.#buffer.split('\n\n')
    this.#buffer = records.pop() ?? ''
    return records
  }

  /**
   * Release whatever a completed body ended with.
   * @returns the trailing record, or undefined when the body ended on a boundary.
   */
  flush(): string | undefined {
    // A held CR was a lone line ending after all: the body ended before any LF.
    const rest = this.#pendingCr ? `${this.#buffer}\n` : this.#buffer
    this.#buffer = ''
    this.#pendingCr = false
    return rest.trim().length > 0 ? rest : undefined
  }
}

/** Per-read watchdog hooks the shared pump calls around every outstanding read. */
interface SsePumpHooks {
  /** Arm the idle bound for the read about to start. */
  armIdle(): void
  /** Clear the armed idle bound; called as soon as a read resolves, and on exit. */
  clearIdle(): void
}

/**
 * Frames one streaming response body into SSE records, one transport read at a
 * time.
 *
 * Both publisher routes answer with the same framing and differ only in what
 * the payload means, so the read loop, the decoder and record buffers, and the
 * end-of-body flush live here once. The adapter supplies the idle watchdog.
 *
 * This is a reader rather than an async generator because a generator costs a
 * suspended frame, a promise, and a microtask per framed record; the adapter
 * drives this directly, so a record is framed, parsed, and translated in the
 * same turn.
 *
 * The idle bound covers one outstanding read: it is armed before every read and
 * cleared as soon as that read resolves: a consumer holding a yielded event is
 * not a stalled provider. A read that throws is left for the caller to
 * classify.
 */
export class SseRecordReader {
  readonly #body: AsyncIterator<Uint8Array>
  readonly #hooks: SsePumpHooks
  readonly #buffer = new SseBuffer()
  readonly #decoder = new TextDecoder()
  #done = false

  /**
   * @param body - the response body's byte stream.
   * @param hooks - the caller's idle-watchdog controls.
   */
  constructor(body: AsyncIterable<Uint8Array>, hooks: SsePumpHooks) {
    this.#body = body[Symbol.asyncIterator]()
    this.#hooks = hooks
  }

  /**
   * Await the next transport read and frame the records it completes.
   * @returns the records this read completed (an empty array when it completed
   * none, including the final read that drains the decoder), or undefined once
   * the body has ended and been drained.
   */
  async read(): Promise<readonly string[] | undefined> {
    if (this.#done) return undefined
    this.#hooks.armIdle()
    const next = await this.#body.next()
    this.#hooks.clearIdle()
    if (next.done !== true) {
      return this.#buffer.push(this.#decoder.decode(next.value, { stream: true }))
    }
    this.#done = true
    // The decoder holds a partial character and the buffer a partial record;
    // both belong to the body that just ended.
    const records = this.#buffer.push(this.#decoder.decode())
    const trailing = this.#buffer.flush()
    if (trailing !== undefined) records.push(trailing)
    return records
  }

  /**
   * Release the body iterator, so a caller that stops early tears down the
   * transport instead of leaving it reading into a buffer nobody drains.
   */
  async close(): Promise<void> {
    if (this.#done) return
    this.#done = true
    await this.#body.return?.()
  }
}

/** One content block being assembled from the stream. */
interface PartialBlock {
  blockType: 'text' | 'tool-call' | 'reasoning' | 'redacted-thinking'
  outIndex: number
  text: string
  thinking: string
  signature: string
  data: string
  arguments: string
  id: string
  name: string
  /** True for a provider block this adapter declines to project (server tools, citations). */
  ignored: boolean
}

/** The index of a stream event, or undefined when absent. */
function eventIndex(event: Record<string, unknown>): number | undefined {
  const index = event['index']
  return typeof index === 'number' && Number.isSafeInteger(index) && index >= 0 ? index : undefined
}

/**
 * Translate Vertex's Anthropic event stream into harness chunks.
 *
 * The translator is stateful because the two protocols disagree about
 * granularity: Vertex announces a content block and then streams deltas, while
 * the harness wants a start, the deltas, and an authoritative close. Signed
 * `thinking` and `redacted_thinking` blocks are preserved in `replayState` so
 * subsequent turns (including tool round-trips) replay verbatim.
 */
export class StreamTranslator {
  readonly #model: string
  readonly #blocks = new Map<number, PartialBlock>()
  readonly #replayBlocks: WireContentBlock[] = []
  #hasSignedThinking = false
  #nextOutIndex = 0
  #usage: WireUsage = {}
  #usageReported = false
  #stopReason: string | undefined
  #blocksEmitted = false
  #done = false

  constructor(model = '') {
    this.#model = model
  }

  /**
   * Feed one decoded event.
   * @param event - the parsed SSE payload.
   * @returns the chunks this event completes, in order.
   */
  handle(event: Record<string, unknown>): StreamChunk[] {
    if (this.#done) return []
    switch (event['type']) {
      case 'message_start': {
        const message = event['message']
        if (typeof message === 'object' && message !== null) {
          this.#mergeUsage((message as Record<string, unknown>)['usage'])
        }
        return []
      }
      case 'content_block_start':
        return this.#startBlock(event)
      case 'content_block_delta':
        return this.#delta(event)
      case 'content_block_stop': {
        const index = eventIndex(event)
        if (index === undefined) return []
        const partial = this.#blocks.get(index)
        this.#blocks.delete(index)
        if (partial === undefined || partial.ignored) return []
        if (partial.blockType === 'redacted-thinking') {
          if (partial.data.length > 0) {
            this.#replayBlocks.push({ type: 'redacted_thinking', data: partial.data })
            this.#hasSignedThinking = true
          }
          return []
        }
        this.#blocksEmitted = true
        if (partial.blockType === 'reasoning') {
          if (partial.signature.length > 0) {
            this.#replayBlocks.push({ type: 'thinking', thinking: partial.thinking, signature: partial.signature })
            this.#hasSignedThinking = true
          }
          return [{
            type: 'block-end',
            index: partial.outIndex,
            block: { type: 'reasoning', text: partial.thinking },
          }]
        }
        if (partial.blockType === 'text') {
          if (partial.text.length > 0) this.#replayBlocks.push({ type: 'text', text: partial.text })
          return [{
            type: 'block-end',
            index: partial.outIndex,
            block: { type: 'text', text: partial.text },
          }]
        }
        const argsText = partial.arguments.length > 0 ? partial.arguments : '{}'
        this.#replayBlocks.push({
          type: 'tool_use',
          id: partial.id,
          name: partial.name,
          input: toolInput(argsText),
        })
        return [{
          type: 'block-end',
          index: partial.outIndex,
          block: {
            type: 'tool-call',
            id: partial.id,
            name: partial.name,
            arguments: argsText,
          },
        }]
      }
      case 'message_delta': {
        const delta = event['delta']
        if (typeof delta === 'object' && delta !== null) {
          const reason = (delta as Record<string, unknown>)['stop_reason']
          if (typeof reason === 'string') this.#stopReason = reason
        }
        this.#mergeUsage(event['usage'])
        return []
      }
      case 'message_stop':
        return this.#finish()
      case 'error':
        this.#done = true
        return [{ type: 'finish', reason: { kind: 'error', failure: failureForEvent(event['error']) } }]
      default:
        return []
    }
  }

  /** Start one content block, or mark it as one this adapter does not project. */
  #startBlock(event: Record<string, unknown>): StreamChunk[] {
    const index = eventIndex(event)
    const raw = event['content_block']
    if (index === undefined || typeof raw !== 'object' || raw === null) return []
    const block = raw as Record<string, unknown>
    switch (block['type']) {
      case 'text': {
        const outIndex = this.#nextOutIndex++
        const initialText = typeof block['text'] === 'string' ? block['text'] : ''
        this.#blocks.set(index, {
          blockType: 'text',
          outIndex,
          text: initialText,
          thinking: '',
          signature: '',
          data: '',
          arguments: '',
          id: '',
          name: '',
          ignored: false,
        })
        return [
          { type: 'block-start', index: outIndex, blockType: 'text' },
          ...initialText.length > 0 ? [{ type: 'text-delta' as const, index: outIndex, text: initialText }] : [],
        ]
      }
      case 'thinking': {
        const outIndex = this.#nextOutIndex++
        const initialThinking = typeof block['thinking'] === 'string' ? block['thinking'] : ''
        const initialSignature = typeof block['signature'] === 'string' ? block['signature'] : ''
        this.#blocks.set(index, {
          blockType: 'reasoning',
          outIndex,
          text: '',
          thinking: initialThinking,
          signature: initialSignature,
          data: '',
          arguments: '',
          id: '',
          name: '',
          ignored: false,
        })
        return [
          { type: 'block-start', index: outIndex, blockType: 'reasoning' },
          ...initialThinking.length > 0 ? [{ type: 'reasoning-delta' as const, index: outIndex, text: initialThinking }] : [],
        ]
      }
      case 'redacted_thinking': {
        const data = typeof block['data'] === 'string' ? block['data'] : ''
        this.#blocks.set(index, {
          blockType: 'redacted-thinking',
          outIndex: -1,
          text: '',
          thinking: '',
          signature: '',
          data,
          arguments: '',
          id: '',
          name: '',
          ignored: false,
        })
        return []
      }
      case 'tool_use': {
        const outIndex = this.#nextOutIndex++
        const input = block['input']
        const complete = typeof input === 'object' && input !== null && Object.keys(input).length > 0
        const partial: PartialBlock = {
          blockType: 'tool-call',
          outIndex,
          text: '',
          thinking: '',
          signature: '',
          data: '',
          arguments: complete ? JSON.stringify(input) : '',
          id: typeof block['id'] === 'string' && block['id'].length > 0 ? block['id'] : `toolu_${index}`,
          name: typeof block['name'] === 'string' ? block['name'] : '',
          ignored: false,
        }
        this.#blocks.set(index, partial)
        return [
          { type: 'block-start', index: outIndex, blockType: 'tool-call' },
          {
            type: 'tool-call-delta',
            index: outIndex,
            id: partial.id,
            name: partial.name,
            argumentsDelta: partial.arguments,
          },
        ]
      }
      default:
        this.#blocks.set(index, {
          blockType: 'text',
          outIndex: -1,
          text: '',
          thinking: '',
          signature: '',
          data: '',
          arguments: '',
          id: '',
          name: '',
          ignored: true,
        })
        return []
    }
  }

  /** Absorb one content delta. */
  #delta(event: Record<string, unknown>): StreamChunk[] {
    const index = eventIndex(event)
    const raw = event['delta']
    if (index === undefined || typeof raw !== 'object' || raw === null) return []
    const partial = this.#blocks.get(index)
    if (partial === undefined || partial.ignored) return []
    const delta = raw as Record<string, unknown>
    switch (delta['type']) {
      case 'text_delta': {
        const text = typeof delta['text'] === 'string' ? delta['text'] : ''
        if (text.length === 0) return []
        partial.text += text
        return [{ type: 'text-delta', index: partial.outIndex, text }]
      }
      case 'thinking_delta': {
        const thinking = typeof delta['thinking'] === 'string' ? delta['thinking'] : ''
        if (thinking.length === 0) return []
        partial.thinking += thinking
        return [{ type: 'reasoning-delta', index: partial.outIndex, text: thinking }]
      }
      case 'signature_delta': {
        const sig = typeof delta['signature'] === 'string' ? delta['signature'] : ''
        if (sig.length > 0) partial.signature += sig
        return []
      }
      case 'input_json_delta': {
        const fragment = typeof delta['partial_json'] === 'string' ? delta['partial_json'] : ''
        if (fragment.length === 0) return []
        partial.arguments += fragment
        return [{ type: 'tool-call-delta', index: partial.outIndex, id: partial.id, argumentsDelta: fragment }]
      }
      default:
        return []
    }
  }

  /** Terminal chunks: usage, then the mapped finish reason (with signed thinking replayState). */
  #finish(): StreamChunk[] {
    this.#done = true
    const reason = mapStopReason(this.#stopReason)
    if (!this.#blocksEmitted && reason.kind !== 'error') {
      return [{
        type: 'finish',
        reason: {
          kind: 'error',
          failure: {
            message: 'google-vertex: the model completed the response with no content',
            code: EMPTY_RESPONSE_CODE,
          },
        },
      }]
    }
    const replayState = this.#hasSignedThinking
      ? { response: { kind: 'google-vertex-anthropic', version: 1, model: this.#model }, blocks: this.#replayBlocks }
      : undefined
    return [
      ...this.#usageReported ? [{ type: 'usage' as const, usage: mapUsage(this.#usage) }] : [],
      { type: 'finish', reason, ...replayState === undefined ? {} : { replayState } },
    ]
  }

  /** Merge the newest cumulative usage counters. */
  #mergeUsage(raw: unknown): void {
    const merged = takeCounters(raw, [
      'input_tokens',
      'output_tokens',
      'cache_read_input_tokens',
      'cache_creation_input_tokens',
    ]) as Partial<WireUsage>
    // Only a counter the provider actually sent counts as a report.
    if (Object.keys(merged).length === 0) return
    this.#usageReported = true
    this.#usage = { ...this.#usage, ...merged }
  }

  /** True once a terminal event arrived, so the adapter can tell truncation. */
  get terminal(): boolean {
    return this.#done
  }
}
