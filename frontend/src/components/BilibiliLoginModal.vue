<script setup>
import { ref, watch, onBeforeUnmount } from 'vue'
import { useBilibiliStore } from '@/stores/bilibili'
import { useAppStore } from '@/stores/app'

const props = defineProps({
  open: { type: Boolean, default: false },
})
const emit = defineEmits(['update:open'])

const auth = useBilibiliStore()
const app = useAppStore()

const qr = ref(null)
const state = ref('idle') // idle | loading | waiting | scanned | expired | error
const message = ref('')
let timer = null

watch(() => props.open, (open) => {
  if (open) {
    if (!auth.loggedIn) refresh()
  } else {
    stopPolling()
  }
})

onBeforeUnmount(stopPolling)

function close() {
  stopPolling()
  emit('update:open', false)
}

function stopPolling() {
  if (timer) {
    clearInterval(timer)
    timer = null
  }
}

async function refresh() {
  stopPolling()
  qr.value = null
  state.value = 'loading'
  message.value = '正在生成二维码...'
  try {
    qr.value = await auth.startLogin()
    state.value = 'waiting'
    message.value = '等待扫码'
    timer = setInterval(poll, 2000)
  } catch (e) {
    state.value = 'error'
    message.value = e.message
  }
}

async function poll() {
  if (!qr.value) return
  try {
    const res = await auth.pollLogin(qr.value.qrcode_key)
    if (res.status === 'scanned') {
      state.value = 'scanned'
      message.value = '已扫码，请在手机上确认登录'
    } else if (res.status === 'success') {
      stopPolling()
      state.value = 'success'
      auth.loggedIn = true
      auth.user = res.user || null
      const name = res.user?.uname
      app.toast(name ? `B 站登录成功：${name}` : 'B 站登录成功', 'success')
    } else if (res.status === 'expired') {
      stopPolling()
      state.value = 'expired'
      message.value = '二维码已过期，请刷新'
    }
  } catch (e) {
    stopPolling()
    state.value = 'error'
    message.value = e.message
  }
}

async function doLogout() {
  try {
    await auth.logout()
    app.toast('已退出 B 站登录', 'info')
    await refresh()
  } catch (e) {
    app.toast(`退出失败: ${e.message}`, 'error')
  }
}
</script>

<template>
  <Teleport to="body">
    <div v-if="open" class="login-overlay" @click.self="close">
      <div class="login-modal">
        <header class="settings-header">
          <h3>B 站登录</h3>
          <button class="settings-close" @click="close">×</button>
        </header>

        <div class="login-body">
          <template v-if="auth.loggedIn">
            <div class="login-check">✓</div>
            <p class="login-title">已登录</p>
            <p class="login-sub">{{ auth.user?.uname || 'B 站账号' }}</p>
            <button class="btn-sm btn-cancel" @click="doLogout">退出登录</button>
          </template>

          <template v-else>
            <div class="login-qr-wrap">
              <img v-if="qr" :src="qr.image" class="login-qr" alt="B 站登录二维码" />
              <div v-else class="login-qr-placeholder">
                <span class="spinner" />
              </div>
            </div>

            <p class="login-title">{{ message }}</p>
            <p v-if="state === 'waiting'" class="login-sub">请使用手机 B 站 App 扫码</p>
            <p v-if="state === 'scanned'" class="login-sub">确认后会自动完成登录</p>

            <button
              v-if="state === 'expired' || state === 'error'"
              class="btn-sm"
              @click="refresh"
            >
              刷新二维码
            </button>

            <p class="login-hint">登录凭证只保存在本机，不会上传到任何外部服务</p>
          </template>
        </div>
      </div>
    </div>
  </Teleport>
</template>
