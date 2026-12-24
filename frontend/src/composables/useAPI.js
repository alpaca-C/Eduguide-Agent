import { ref } from 'vue'

// Base path for API requests — configurable via env
const BASE = '/api'

// Shared loading state
export const processing = ref(false)

// The auth store registers a callback so a 401 from any request can drop
// the UI back to the login screen instead of surfacing "Request failed".
let unauthorizedHandler = null
export function setUnauthorizedHandler(fn) {
  unauthorizedHandler = fn
}

export function notifyUnauthorized() {
  if (unauthorizedHandler) unauthorizedHandler()
}

export async function get(path) {
  return request(path, { method: 'GET' })
}

export async function post(path, body) {
  return request(path, {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function patch(path, body) {
  return request(path, {
    method: 'PATCH',
    body: JSON.stringify(body),
  })
}

export async function del(path) {
  return request(path, { method: 'DELETE' })
}

async function request(path, options = {}) {
  const url = path.startsWith('http') ? path : BASE + path
  const res = await fetch(url, {
    ...options,
    // The session lives in an HttpOnly cookie; without this the browser
    // omits it and every API call looks unauthenticated.
    credentials: 'include',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
  })
  if (res.status === 401) notifyUnauthorized()
  if (!res.ok) {
    let err
    try { err = await res.json() } catch { err = { detail: res.statusText } }
    throw new Error(err.detail || 'Request failed')
  }
  return res.json()
}
