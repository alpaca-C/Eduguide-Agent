<script setup>
import { useRoute } from 'vue-router'
import { computed } from 'vue'
import { useAppStore } from '@/stores/app'
import { useAuthStore } from '@/stores/auth'

const route = useRoute()
const app = useAppStore()
const auth = useAuthStore()
const active = computed(() => route.name)
const username = computed(() => auth.user?.username || '')

const items = [
  { id: 'qa', icon: '💬', label: '知识问答' },
  { id: 'docs', icon: '📁', label: '资料管理' },
  { id: 'videos', icon: '📝', label: '学习笔记' },
  { id: 'quiz', icon: '🧠', label: '出题' },
  { id: 'practice', icon: '✍️', label: '练习' },
]
</script>

<template>
  <nav class="nav-bar">
    <router-link
      v-for="item in items" :key="item.id"
      :to="{ name: item.id }"
      class="nav-item"
      :class="{ active: active === item.id }"
    >
      <span class="nav-icon">{{ item.icon }}</span>
      <span class="nav-label">{{ item.label }}</span>
    </router-link>
    <div class="nav-spacer" />
    <button class="nav-item" @click="app.showSettings = !app.showSettings">
      <span class="nav-icon">⚙</span>
      <span class="nav-label">设置</span>
    </button>
    <button
      class="nav-item nav-user"
      :title="username ? `${username} · 点击退出登录` : '退出登录'"
      @click="auth.logout()"
    >
      <span class="nav-icon">{{ username ? username.slice(0, 1).toUpperCase() : '👤' }}</span>
      <span class="nav-label">退出</span>
    </button>
  </nav>
</template>
