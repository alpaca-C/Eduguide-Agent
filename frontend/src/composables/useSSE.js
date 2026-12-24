import { notifyUnauthorized } from './useAPI'

// POST a JSON body and consume the SSE response. An AbortSignal lets the
// caller stop generation; the abort surfaces as an AbortError so stores can
// distinguish "user stopped" from a network failure.
export async function streamSSE(url, body, onEvent, { signal } = {}) {
  const res = await fetch(url, {
    method: 'POST',
    // Session cookie — required for every /api/ route.
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok) {
    if (res.status === 401) notifyUnauthorized()
    let msg = `HTTP ${res.status}`
    try { msg = (await res.json()).detail || msg } catch { /* keep */ }
    throw new Error(msg)
  }
  await readSSE(res, onEvent)
}

export async function readSSE(response, onEvent) {
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const result = await reader.read()
    if (result.done) break

    buffer += decoder.decode(result.value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() || ''

    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed.startsWith('data: ')) continue
      try {
        const evt = JSON.parse(trimmed.slice(6))
        onEvent(evt)
      } catch {
        // Skip malformed SSE events
      }
    }
  }
}
