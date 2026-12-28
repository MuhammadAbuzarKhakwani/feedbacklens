/**
 * Minimal client for the Feedback Insight JSON API (the Gradio app's `gr.api` endpoints).
 *
 * Gradio's HTTP API is two requests: POST the inputs to get an event id, then
 * read a short server-sent-event stream for the result. Doing that with `fetch`
 * keeps the bundle small; no client library is needed.
 */

export const API_BASE: string = (
  import.meta.env?.VITE_API_URL ?? 'https://johnthedon-feedbacklens.hf.space'
).replace(/\/$/, '')

export const LIMITS = { maxChars: 5000, minSummaryWords: 40, maxBatch: 25, maxTopics: 8 } as const

export type SentimentLabel = 'positive' | 'neutral' | 'negative'

export interface Report {
  text: string
  words: number
  language: { code: string; name: string; confidence: number }
  sentiment: { label: string; confidence: number; scores: Record<string, number> }
  topics: { label: string; score: number }[]
  summary: {
    text: string
    original_words: number
    summary_words: number
    compression: number
    truncated: boolean
  } | null
  notes: string[]
}

export interface BatchItem {
  index: number
  text: string
  error: string | null
  report: Report | null
}

export interface Batch {
  total: number
  succeeded: number
  failed: number
  sentiment_counts: Record<string, number>
  topic_counts: Record<string, number>
  items: BatchItem[]
}

/** Every endpoint answers with this envelope; `result` is null exactly when `ok` is false. */
export interface Answer<T> {
  ok: boolean
  error: string | null
  used_cpu: boolean
  result: T | null
}

const UNREACHABLE =
  'The analysis service could not be reached. It may be waking up; please try again in a moment.'

/** Parse a Gradio SSE body and return the payload of its final event. */
export function parseEventStream(body: string): { event: string; data: unknown } {
  let event = ''
  let data: unknown = null
  for (const block of body.split(/\r?\n\r?\n/)) {
    const eventLine = /^event:\s*(.+)$/m.exec(block)
    const dataLine = /^data:\s*(.*)$/m.exec(block)
    if (!eventLine) continue
    event = eventLine[1].trim()
    try {
      data = dataLine ? JSON.parse(dataLine[1]) : null
    } catch {
      data = null
    }
  }
  return { event, data }
}

async function call<T>(endpoint: string, inputs: unknown[], signal?: AbortSignal): Promise<Answer<T>> {
  const failure = (error: string): Answer<T> => ({ ok: false, error, used_cpu: false, result: null })
  try {
    const url = `${API_BASE}/gradio_api/call/${endpoint}`
    const started = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data: inputs }),
      signal,
    })
    if (!started.ok) return failure(UNREACHABLE)
    const { event_id } = (await started.json()) as { event_id?: string }
    if (!event_id) return failure(UNREACHABLE)

    const stream = await fetch(`${url}/${event_id}`, { signal })
    if (!stream.ok) return failure(UNREACHABLE)
    const { event, data } = parseEventStream(await stream.text())
    if (event === 'complete' && Array.isArray(data) && isAnswer<T>(data[0])) return data[0]
    return failure('The analysis did not finish. Please try again.')
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    return failure(UNREACHABLE)
  }
}

function isAnswer<T>(value: unknown): value is Answer<T> {
  return typeof value === 'object' && value !== null && typeof (value as Answer<T>).ok === 'boolean'
}

export function analyze(text: string, topics: string, includeSummary: boolean, signal?: AbortSignal) {
  return call<Report>('analyze', [text, topics, includeSummary], signal)
}

export function analyzeBatch(reviews: string, topics: string, signal?: AbortSignal) {
  return call<Batch>('analyze_batch', [reviews, topics], signal)
}
