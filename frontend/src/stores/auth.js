import { defineStore } from 'pinia'
import { ref } from 'vue'
import { get, post } from '@/composables/useAPI'

// The backend owns identity: the session is an HttpOnly cookie, so this
// store never persists a user id or token in localStorage.
export const useAuthStore = defineStore('auth', () => {
  const user = ref(null)
  const ready = ref(false)

  async function fetchMe() {
    try {
      const data = await get('/auth/me')
      user.value = data.user || null
    } catch {
      user.value = null
    } finally {
      ready.value = true
    }
  }

  async function login(username, password) {
    const data = await post('/auth/login', { username, password })
    user.value = data.user || null
    return user.value
  }

  async function register(username, password) {
    const data = await post('/auth/register', { username, password })
    user.value = data.user || null
    return user.value
  }

  async function logout() {
    try {
      await post('/auth/logout', {})
    } catch {
      // A failed revoke must still drop local state; the cookie is cleared
      // server-side on the next successful request.
    }
    user.value = null
  }

  // Called by the shared 401 handler: an expired session drops the UI back
  // to the login screen instead of leaving every page erroring.
  function clear() {
    user.value = null
  }

  return { user, ready, fetchMe, login, register, logout, clear }
})
