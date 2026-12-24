import { defineStore } from 'pinia'
import { ref } from 'vue'
import { get, post } from '@/composables/useAPI'

export const useBilibiliStore = defineStore('bilibili', () => {
  const loggedIn = ref(false)
  const user = ref(null)
  const checking = ref(false)

  async function checkStatus() {
    checking.value = true
    try {
      const data = await get('/bilibili/status')
      loggedIn.value = !!data.logged_in
      user.value = data.logged_in
        ? { uname: data.uname || '', mid: data.mid }
        : null
    } catch (e) {
      console.error('Failed to check Bilibili status', e)
    } finally {
      checking.value = false
    }
  }

  async function startLogin() {
    return post('/bilibili/qrcode', {})
  }

  async function pollLogin(qrcodeKey) {
    return get(`/bilibili/qrcode/poll?qrcode_key=${encodeURIComponent(qrcodeKey)}`)
  }

  async function logout() {
    await post('/bilibili/logout', {})
    loggedIn.value = false
    user.value = null
  }

  return { loggedIn, user, checking, checkStatus, startLogin, pollLogin, logout }
})
