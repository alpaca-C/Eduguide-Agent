<script setup>
import { onMounted } from 'vue'
import { useAppStore } from '@/stores/app'
import { useAuthStore } from '@/stores/auth'
import { setUnauthorizedHandler } from '@/composables/useAPI'
import NavBar from '@/components/NavBar.vue'
import ToastContainer from '@/components/ToastContainer.vue'
import LoadingOverlay from '@/components/LoadingOverlay.vue'
import SettingsModal from '@/components/SettingsModal.vue'
import LoginView from '@/components/LoginView.vue'

const app = useAppStore()
const auth = useAuthStore()

// Any 401 from the API or an SSE stream means the server-side session is
// gone. Drop to the login screen rather than leaving pages half-loaded.
setUnauthorizedHandler(() => auth.clear())

onMounted(async () => {
  app.applyTheme()
  await auth.fetchMe()
})
</script>

<template>
  <div v-if="!auth.ready" class="app-loading">
    <span class="app-loading-text">正在连接…</span>
  </div>
  <LoginView v-else-if="!auth.user" />
  <div v-else class="app">
    <NavBar />
    <main class="main-content">
      <router-view />
    </main>
    <ToastContainer />
    <LoadingOverlay />
    <SettingsModal />
  </div>
</template>

<style scoped>
.app-loading {
  height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--bg);
}
.app-loading-text { font-size: 13px; color: var(--text-muted); }
</style>
