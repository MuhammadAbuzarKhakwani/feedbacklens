import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'
import { analyze, parseEventStream } from './api.ts'

const realFetch = globalThis.fetch
afterEach(() => {
  globalThis.fetch = realFetch
})

/** Replace fetch with canned responses: the first for the POST, the second for the event stream. */
function mockFetch(...responses: (Response | Error)[]) {
  const calls: string[] = []
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    calls.push(String(input))
    const next = responses.shift()
    if (next instanceof Error) throw next
    return next ?? new Response('', { status: 500 })
  }) as typeof fetch
  return calls
}

test('parseEventStream returns the final event', () => {
  const body = 'event: heartbeat\ndata: null\n\nevent: complete\ndata: [{"ok": true}]\n\n'
  assert.deepEqual(parseEventStream(body), { event: 'complete', data: [{ ok: true }] })
})

test('parseEventStream tolerates Windows line endings and bad JSON', () => {
  assert.deepEqual(parseEventStream('event: error\r\ndata: not json\r\n\r\n'), { event: 'error', data: null })
  assert.deepEqual(parseEventStream(''), { event: '', data: null })
})

test('analyze posts the inputs and returns the answer', async () => {
  const answer = { ok: true, error: null, used_cpu: false, result: { words: 3 } }
  const calls = mockFetch(
    Response.json({ event_id: 'abc' }),
    new Response(`event: complete\ndata: ${JSON.stringify([answer])}\n\n`),
  )
  assert.deepEqual(await analyze('Nice phone indeed', 'price, delivery', true), answer)
  assert.match(calls[0], /\/gradio_api\/call\/analyze$/)
  assert.match(calls[1], /\/gradio_api\/call\/analyze\/abc$/)
})

test('a server error becomes a friendly failure, not an exception', async () => {
  mockFetch(new Response('', { status: 503 }))
  const answer = await analyze('Nice phone indeed', 'price, delivery', true)
  assert.equal(answer.ok, false)
  assert.equal(answer.result, null)
  assert.match(answer.error ?? '', /could not be reached/)
})

test('a network failure becomes a friendly failure', async () => {
  mockFetch(new TypeError('Failed to fetch'))
  assert.equal((await analyze('Nice phone indeed', 'price, delivery', true)).ok, false)
})

test('an error event from the server is reported', async () => {
  mockFetch(Response.json({ event_id: 'abc' }), new Response('event: error\ndata: null\n\n'))
  const answer = await analyze('Nice phone indeed', 'price, delivery', true)
  assert.equal(answer.ok, false)
  assert.match(answer.error ?? '', /did not finish/)
})

test('an aborted request rejects so a newer request can take over', async () => {
  mockFetch(new DOMException('aborted', 'AbortError'))
  await assert.rejects(analyze('Nice phone indeed', 'price, delivery', true), { name: 'AbortError' })
})
