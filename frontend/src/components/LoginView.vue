<script setup>
import { computed, ref } from 'vue'
import { useAuthStore } from '@/stores/auth'

const auth = useAuthStore()

const mode = ref('login') // 'login' | 'register'
const username = ref('')
const password = ref('')
const error = ref('')
const busy = ref(false)

const isRegister = computed(() => mode.value === 'register')
const title = computed(() => (isRegister.value ? '创建账号' : '登录'))
const submitLabel = computed(() => (isRegister.value ? '注册并登录' : '登录'))

function toggleMode() {
  mode.value = isRegister.value ? 'login' : 'register'
  error.value = ''
}

async function submit() {
  if (busy.value) return
  error.value = ''
  busy.value = true
  try {
    if (isRegister.value) {
      await auth.register(username.value.trim(), password.value)
    } else {
      await auth.login(username.value.trim(), password.value)
    }
    password.value = ''
  } catch (e) {
    error.value = e.message || '请求失败'
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="auth-screen">
    <form class="auth-card" @submit.prevent="submit">
      <div class="auth-brand">
        <span class="auth-logo">📚</span>
        <div>
          <h1>EduGuide 学习助手</h1>
          <p>上传教材，问答、笔记、出题一站完成</p>
        </div>
      </div>

      <h2>{{ title }}</h2>

      <label class="auth-field">
        <span>用户名</span>
        <input
          v-model="username"
          autocomplete="username"
          maxlength="32"
          placeholder="3-32 位字母、数字、下划线"
          required
        />
      </label>

      <label class="auth-field">
        <span>密码</span>
        <input
          v-model="password"
          type="password"
          :autocomplete="isRegister ? 'new-password' : 'current-password'"
          maxlength="128"
          placeholder="至少 8 位"
          required
        />
      </label>

      <p v-if="error" class="auth-error">{{ error }}</p>

      <button class="auth-submit" type="submit" :disabled="busy">
        {{ busy ? '请稍候…' : submitLabel }}
      </button>

      <button class="auth-switch" type="button" @click="toggleMode">
        {{ isRegister ? '已有账号？直接登录' : '首次使用？创建账号' }}
      </button>

      <p class="auth-hint">
        第一个注册的账号是管理员；之后如需新用户，请由管理员在后台创建。
      </p>
    </form>
  </div>
</template>

<style scoped>
.auth-screen {
  height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--bg);
  padding: 24px;
}
.auth-card {
  width: 100%;
  max-width: 380px;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 28px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.auth-brand { display: flex; align-items: center; gap: 12px; margin-bottom: 6px; }
.auth-logo { font-size: 30px; }
.auth-brand h1 { font-size: 18px; font-weight: 600; color: var(--text); }
.auth-brand p { font-size: 12px; color: var(--text-muted); margin-top: 2px; }
.auth-card h2 { font-size: 15px; font-weight: 600; color: var(--text); }
.auth-field { display: flex; flex-direction: column; gap: 6px; }
.auth-field span { font-size: 12px; color: var(--text-muted); }
.auth-field input {
  background: var(--bg-input);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  color: var(--text);
  font-size: 14px;
  padding: 10px 12px;
  outline: none;
  transition: var(--transition);
}
.auth-field input:focus { border-color: var(--primary); }
.auth-error { font-size: 12px; color: var(--danger); }
.auth-submit {
  background: var(--primary);
  border: none;
  border-radius: var(--radius-sm);
  color: #fff;
  cursor: pointer;
  font-size: 14px;
  font-weight: 600;
  padding: 11px;
  transition: var(--transition);
}
.auth-submit:hover:not(:disabled) { background: var(--primary-hover); }
.auth-submit:disabled { opacity: 0.6; cursor: default; }
.auth-switch {
  background: transparent;
  border: none;
  color: var(--primary);
  cursor: pointer;
  font-size: 12px;
  padding: 2px;
}
.auth-hint { font-size: 11px; line-height: 1.6; color: var(--text-dim); }
</style>
