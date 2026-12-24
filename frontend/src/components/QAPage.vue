<script setup>
import { computed, ref, nextTick, onMounted, watch } from 'vue'
import { useChatStore } from '@/stores/chat'
import { useAppStore } from '@/stores/app'
import { useDocsStore } from '@/stores/docs'
import { post } from '@/composables/useAPI'
import { escapeHtml as escapeHtmlFn } from '@/composables/useMarkdown'
import { readSSE } from '@/composables/useSSE'
import { renderMarkdown } from '@/composables/useMarkdown'
import ChatMessage from '@/components/ChatMessage.vue'

const chat = useChatStore()
const app = useAppStore()
const docs = useDocsStore()

const messages = ref([])
const input = ref('')
const thinking = ref('')
const sending = ref(false)
// Incremented whenever the user starts a new request, switches session, or
// starts a new conversation.  A request whose id no longer matches must not
// touch the UI any more — its answer keeps streaming in the background and
// will be picked up from the backend when the user opens that session.
const activeRequestId = ref(0)
const chatContainer = ref(null)
const docFilter = ref([])
const tutorMode = ref(false)

// Textbook scope picker (multi-select).  Empty selection = search every book,
// which is also what the backend assumes when doc_filter is absent.
const docPickerOpen = ref(false)
const docScopeLabel = computed(() => {
  if (!docFilter.value.length) return '全部教材'
  if (docFilter.value.length === 1) return docFilter.value[0]
  return `已选 ${docFilter.value.length} 本`
})

// Set when the backend pauses before retrieval because the question says
// "这两本书" without naming them.  Shape: { question, candidates, ... }
const docScopePrompt = ref(null)
const docScopeSelection = ref([])

// ── Session attachments (working memory only) ──────────────────────
const attachments = ref([])
const fileInput = ref(null)
const uploading = ref(false)
const uploadError = ref('')
const maxMb = ref(10)

// Set when the backend pauses the answer to ask for web-search permission.
// Shape: { question, queries, attachmentIds, attachmentNames }
const webSearchPrompt = ref(null)
const ALLOWED_EXT = ['.pdf', '.txt', '.md', '.docx', '.pptx', '.png', '.jpg', '.jpeg', '.webp']

onMounted(() => {
  chat.refreshSessions()
  // The session id survives a page refresh but the messages do not: without
  // this the restored conversation looks empty.
  if (chat.sessionId) loadSession(chat.sessionId)
  else loadAttachments()
  docs.loadCatalog()
})

// Invalidate whatever request is in flight for the conversation being left
// behind.  Its stream is not aborted (the backend still saves the answer),
// it just stops writing into the UI.
function supersedeActiveRequest() {
  activeRequestId.value += 1
  sending.value = false
  thinking.value = ''
  webSearchPrompt.value = null
  docScopePrompt.value = null
}

// Load messages when session changes
watch(() => chat.sessionId, async () => {
  if (chat.sessionId && chat.chatHistory.length) {
    messages.value = chat.chatHistory.map(m => ({
      role: m.role, content: m.content, images: m.images || [],
    }))
  }
  loadAttachments()
})

function scrollDown() {
  nextTick(() => {
    if (chatContainer.value) {
      chatContainer.value.scrollTop = chatContainer.value.scrollHeight
    }
  })
}

// ── Attachments ────────────────────────────────────────────────────

function formatSize(bytes) {
  if (bytes == null) return ''
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

async function loadAttachments() {
  if (!chat.sessionId) {
    attachments.value = []
    return
  }
  try {
    const res = await fetch(
      `/api/chat/attachments?session_id=${encodeURIComponent(chat.sessionId)}`,
      { credentials: 'include' },
    )
    if (!res.ok) return
    const data = await res.json()
    attachments.value = data.attachments || []
  } catch { /* ignore */ }
}

function openFilePicker() {
  uploadError.value = ''
  fileInput.value?.click()
}

async function onFilesSelected(e) {
  const files = Array.from(e.target.files || [])
  e.target.value = ''
  if (!files.length) return

  uploadError.value = ''
  const limit = maxMb.value * 1024 * 1024
  const accepted = []
  const rejected = []
  for (const f of files) {
    const dot = f.name.lastIndexOf('.')
    const ext = dot >= 0 ? f.name.slice(dot).toLowerCase() : ''
    if (!ALLOWED_EXT.includes(ext)) {
      rejected.push(`${f.name}（格式不支持）`)
    } else if (f.size > limit) {
      rejected.push(`${f.name}（${formatSize(f.size)}，超过 ${maxMb.value} MB）`)
    } else {
      accepted.push(f)
    }
  }
  if (rejected.length) {
    uploadError.value = `未上传：${rejected.join('、')}。`
  }
  if (!accepted.length) return

  uploading.value = true
  try {
    const fd = new FormData()
    for (const f of accepted) fd.append('files', f)
    if (chat.sessionId) fd.append('session_id', chat.sessionId)

    const res = await fetch('/api/chat/attachments', {
      method: 'POST',
      credentials: 'include',
      body: fd,
    })
    if (!res.ok) {
      let detail = `上传失败（${res.status}）`
      try { const j = await res.json(); detail = j.detail || detail } catch { /* ignore */ }
      throw new Error(detail)
    }
    const data = await res.json()
    if (data.max_mb) maxMb.value = data.max_mb
    if (!chat.sessionId && data.session_id) chat.sessionId = data.session_id
    attachments.value = data.attachments || []
  } catch (err) {
    uploadError.value = (uploadError.value ? uploadError.value + ' ' : '') + err.message
  } finally {
    uploading.value = false
  }
}

async function removeAttachment(id) {
  if (!chat.sessionId) return
  try {
    const res = await fetch(
      `/api/chat/attachments/${encodeURIComponent(id)}?session_id=${encodeURIComponent(chat.sessionId)}`,
      { method: 'DELETE', credentials: 'include' },
    )
    if (!res.ok) {
      let detail = '删除失败'
      try { const j = await res.json(); detail = j.detail || detail } catch { /* ignore */ }
      throw new Error(detail)
    }
    attachments.value = attachments.value.filter(a => a.id !== id)
  } catch (err) {
    uploadError.value = err.message
  }
}

// ── Chat ───────────────────────────────────────────────────────────

async function sendMessage(opts = {}) {
  const isResend = !!opts.resend
  const question = isResend ? (opts.question || '') : input.value.trim()
  const attachmentIds = isResend
    ? (opts.attachmentIds || [])
    : attachments.value.map(a => a.id)
  const attachmentNames = isResend
    ? (opts.attachmentNames || [])
    : attachments.value.map(a => a.filename)

  if ((!question && !attachmentIds.length) || sending.value) return
  if (!isResend) input.value = ''
  const requestId = ++activeRequestId.value
  const isActive = () => requestId === activeRequestId.value
  sending.value = true
  uploadError.value = ''
  webSearchPrompt.value = null
  docScopePrompt.value = null

  const displayText = question || '请分析我上传的附件'
  if (!isResend) {
    messages.value.push({ role: 'user', content: displayText, attachments: attachmentNames })
  }
  thinking.value = '思考中...'
  scrollDown()

  let replyText = ''
  let replyStarted = false
  let finalSid = ''
  let needsConfirmation = false
  let adoptedSessionId = ''

  // The backend creates the session id itself and sends it with the first
  // status event.  Adopt it right away so the new conversation shows up in
  // the sidebar while the answer is still being generated.  If the user has
  // already switched away, only refresh the sidebar and leave the current
  // view alone.
  function adoptSession(sid) {
    if (!sid || sid === adoptedSessionId) return
    adoptedSessionId = sid
    if (isActive() && chat.sessionId !== sid) chat.sessionId = sid
    chat.refreshSessions()
  }

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        session_id: chat.sessionId,
        doc_filter: docFilter.value,
        tutor_mode: tutorMode.value,
        attachment_ids: attachmentIds,
        web_search_permission: opts.permission || 'ask',
        skip_doc_clarification: !!opts.skipClarify,
      }),
    })

    if (!res.ok) {
      let detail = `请求失败（${res.status}）`
      try { const j = await res.json(); detail = j.detail || detail } catch { /* ignore */ }
      throw new Error(detail)
    }

    await readSSE(res, (evt) => {
      if (evt.session_id) adoptSession(evt.session_id)
      if (!isActive()) return
      if (evt.type === 'status') {
        thinking.value = evt.text
      } else if (evt.type === 'confirm_web_search') {
        needsConfirmation = true
        if (evt.session_id) finalSid = evt.session_id
        webSearchPrompt.value = {
          question: evt.question || displayText,
          queries: evt.queries || [],
          attachmentIds,
          attachmentNames,
        }
      } else if (evt.type === 'doc_scope_required') {
        needsConfirmation = true
        if (evt.session_id) finalSid = evt.session_id
        docScopeSelection.value = []
        docScopePrompt.value = {
          question: evt.question || displayText,
          candidates: evt.candidates || [],
          attachmentIds,
          attachmentNames,
        }
      } else if (evt.type === 'reply_start') {
        thinking.value = ''
        replyStarted = true
        messages.value.push({ role: 'assistant', content: '', streaming: true, images: [] })
      } else if (evt.type === 'reply_chunk') {
        replyText += evt.text
        const last = messages.value[messages.value.length - 1]
        if (last) { last.content = replyText; last.streaming = true }
        scrollDown()
      } else if (evt.type === 'done') {
        finalSid = evt.session_id
        const last = messages.value[messages.value.length - 1]
        if (last) {
          last.content = replyText
          last.images = evt.images || []
          last.booksUsed = evt.books_used || []
          delete last.streaming
        }
      }
    })

    if (isActive() && finalSid) chat.sessionId = finalSid
    if (finalSid) chat.refreshSessions()  // update sidebar with the new session

    if (!isActive()) {
      // The user switched conversations while this answer was streaming.
      // The turn is still being saved by the backend; if they are now looking
      // at this very session, reload it so the answer appears once it lands.
      if (finalSid && chat.sessionId === finalSid && !sending.value) {
        await loadSession(finalSid)
      }
      return
    }

    // Paused for user approval — the confirm panel takes over from here.
    if (needsConfirmation) {
      thinking.value = ''
      sending.value = false
      scrollDown()
      return
    }

    if (!replyStarted) {
      thinking.value = ''
      messages.value.push({ role: 'assistant', content: '抱歉，无法生成回答。' })
    }

    const lastAssistant = messages.value[messages.value.length - 1]
    chat.chatHistory.push(
      {
        role: 'user',
        content: attachmentNames.length
          ? `${displayText}\n\n📎 附件：${attachmentNames.join('、')}`
          : displayText,
      },
      {
        role: 'assistant',
        content: replyText || '...',
        images: lastAssistant?.images || [],
      },
    )
  } catch (e) {
    if (!isActive()) return
    thinking.value = ''
    messages.value.push({ role: 'assistant', content: `错误: ${e.message}` })
  }
  if (!isActive()) return
  sending.value = false
  scrollDown()
}

async function respondDocScope() {
  const prompt = docScopePrompt.value
  if (!prompt || !docScopeSelection.value.length || sending.value) return
  docFilter.value = [...docScopeSelection.value]
  await sendMessage({
    resend: true,
    question: prompt.question,
    attachmentIds: prompt.attachmentIds,
    attachmentNames: prompt.attachmentNames,
  })
}

async function cancelDocScope() {
  const prompt = docScopePrompt.value
  if (!prompt || sending.value) return
  docFilter.value = []
  await sendMessage({
    resend: true,
    question: prompt.question,
    attachmentIds: prompt.attachmentIds,
    attachmentNames: prompt.attachmentNames,
    skipClarify: true,
  })
}

function toggleDocPicker() {
  docPickerOpen.value = !docPickerOpen.value
  if (docPickerOpen.value) docs.loadCatalog()
}

async function respondWebSearch(allowed) {
  const prompt = webSearchPrompt.value
  if (!prompt || sending.value) return
  webSearchPrompt.value = null
  await sendMessage({
    resend: true,
    question: prompt.question,
    attachmentIds: prompt.attachmentIds,
    attachmentNames: prompt.attachmentNames,
    permission: allowed ? 'allow' : 'deny',
  })
}

function newConversation() {
  supersedeActiveRequest()
  chat.newConversation()
  messages.value = []
  attachments.value = []
  uploadError.value = ''
  docPickerOpen.value = false
  docFilter.value = []
  chat.refreshSessions()
}

async function loadSession(sid) {
  // Clicking the conversation that is currently streaming must not throw the
  // live answer away.
  if (sending.value && chat.sessionId === sid) return
  supersedeActiveRequest()
  const msgs = await chat.loadSession(sid)
  messages.value = (msgs || []).map(m => ({
    role: m.role, content: m.content, images: m.images || [],
  }))
  loadAttachments()
}

function onKeydown(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    sendMessage()
  }
}
</script>

<template>
  <div class="qa-layout">
    <!-- Sessions sidebar -->
    <aside class="qa-sessions">
      <div class="qa-sessions-header">
        <h3>对话记录</h3>
        <button class="btn-sm" @click="newConversation">+ 新对话</button>
      </div>
      <div class="session-list">
        <div v-if="!chat.sessions.length" class="session-empty">暂无对话记录</div>
        <div
          v-for="s in chat.sessions" :key="s.session_id"
          class="session-item"
          @click="loadSession(s.session_id)"
        >
          <span class="sess-topic">{{ s.topic || '新对话' }}</span>
          <button class="sess-delete" @click.stop="chat.deleteSession(s.session_id)">×</button>
        </div>
      </div>
    </aside>

    <!-- Chat area -->
    <div class="qa-chat">
      <div class="chat-toolbar">
        <span class="current-session">
          {{ chat.sessionId ? `会话: ${chat.sessionId}` : '新会话' }}
        </span>
        <div class="doc-scope-control">
          <button
            type="button"
            class="doc-scope-btn"
            :class="{ active: docPickerOpen || docFilter.length }"
            @click="toggleDocPicker"
          >
            📚 检索范围：{{ docScopeLabel }}
          </button>
          <div v-if="docPickerOpen" class="doc-scope-panel">
            <div class="doc-scope-panel-head">
              <span>选择教材（不选 = 全部）</span>
              <button type="button" class="doc-scope-clear" @click="docFilter = []">全部</button>
            </div>
            <label
              v-for="name in docs.catalog" :key="name"
              class="doc-scope-option"
            >
              <input type="checkbox" :value="name" v-model="docFilter" />
              <span class="doc-scope-name">{{ name }}</span>
            </label>
            <p v-if="!docs.catalog.length" class="doc-scope-empty">暂无可检索教材，请先导入资料</p>
          </div>
        </div>
      </div>

      <div ref="chatContainer" class="chat-container">
        <div v-if="!messages.length" class="chat-welcome">
          <div class="welcome-icon">📚</div>
          <h3>EduGuide 教材问答</h3>
          <p>在「资料管理」导入教材，或直接添加附件提问</p>
        </div>

        <template v-for="(msg, i) in messages" :key="i">
          <ChatMessage
            :role="msg.role"
            :content="msg.content"
            :streaming="msg.streaming"
            :images="msg.images || []"
            :attachments="msg.attachments || []"
            :books="msg.booksUsed || []"
          />
        </template>

        <!-- Thinking indicator -->
        <div v-if="thinking" class="message assistant thinking">
          <div class="msg-content">
            <span class="thinking-text">{{ thinking }}</span>
          </div>
        </div>
      </div>

      <div class="chat-input-area">
        <div v-if="docScopePrompt" class="doc-scope-confirm">
          <div class="doc-scope-confirm-text">
            <strong>请选择检索范围</strong>
            <span>这个问题提到了多本教材，请勾选要一起检索的书（可多选）。</span>
          </div>
          <div class="doc-scope-confirm-options">
            <label
              v-for="name in docScopePrompt.candidates" :key="name"
              class="doc-scope-option"
            >
              <input type="checkbox" :value="name" v-model="docScopeSelection" />
              <span class="doc-scope-name">{{ name }}</span>
            </label>
          </div>
          <div class="doc-scope-confirm-actions">
            <button
              type="button"
              class="btn-primary btn-sm"
              :disabled="!docScopeSelection.length"
              @click="respondDocScope"
            >
              确定检索这些教材
            </button>
            <button type="button" class="btn-sm" @click="cancelDocScope">
              不选，检索全部
            </button>
          </div>
        </div>

        <div v-if="webSearchPrompt" class="web-confirm">
          <div class="web-confirm-text">
            <strong>需要联网搜索</strong>
            <span>教材里没有找到足够的内容，是否允许我搜索互联网？</span>
            <span v-if="webSearchPrompt.queries.length" class="web-queries">
              搜索词：{{ webSearchPrompt.queries.join('、') }}
            </span>
          </div>
          <div class="web-confirm-actions">
            <button type="button" class="btn-primary btn-sm" @click="respondWebSearch(true)">允许</button>
            <button type="button" class="btn-sm" @click="respondWebSearch(false)">不允许</button>
          </div>
        </div>

        <div class="attach-panel" v-if="attachments.length || uploadError">
          <div v-if="attachments.length" class="attach-chips">
            <span
              v-for="a in attachments" :key="a.id"
              class="attach-chip"
              :title="a.filename"
            >
              <span class="chip-icon">{{ a.kind === 'image' ? '🖼️' : '📄' }}</span>
              <span class="chip-name">{{ a.filename }}</span>
              <span class="chip-size">{{ formatSize(a.size) }}</span>
              <button type="button" class="chip-remove" title="移除附件" @click="removeAttachment(a.id)">×</button>
            </span>
          </div>
          <p v-if="uploadError" class="attach-error">
            {{ uploadError }}
            <router-link to="/docs">前往「文件管理」上传</router-link>
          </p>
        </div>

        <div class="input-row">
          <textarea
            v-model="input"
            placeholder="基于上传的资料提问，可附带图片/文档..."
            rows="2"
            @keydown="onKeydown"
          />
        </div>
        <div class="input-actions">
          <div class="action-left">
            <button
              type="button"
              class="attach-btn"
              :disabled="uploading || sending"
              title="上传图片或小文档（仅当前会话有效）"
              @click="openFilePicker"
            >
              {{ uploading ? '上传中...' : '📎 附件' }}
            </button>
            <span class="attach-hint">≤ {{ maxMb }} MB/个，过大请用文件管理</span>
            <label class="tutor-toggle" :class="{ active: tutorMode }">
              <input type="checkbox" v-model="tutorMode" />
              <span class="toggle-label">📝 举一反三</span>
              <span class="toggle-hint">引导式习题讲解</span>
            </label>
          </div>
          <button class="btn-primary" @click="sendMessage()" :disabled="sending">
            {{ tutorMode ? '开始引导' : '发送' }}
          </button>
        </div>
        <input
          ref="fileInput"
          type="file"
          class="file-input"
          multiple
          accept=".pdf,.txt,.md,.docx,.pptx,image/png,image/jpeg,image/webp"
          @change="onFilesSelected"
        />
      </div>
    </div>
  </div>
</template>

<style scoped>
/* Override parent's horizontal flex to vertical layout for input-row + input-actions */
.chat-input-area {
  flex-direction: column;
}
.input-row {
  width: 100%;
}
.input-row textarea {
  width: 100%;
  padding: 10px 12px;
  border: 1px solid var(--border-color, #d0d5dd);
  border-radius: 8px;
  font-size: 14px;
  resize: vertical;
  min-height: 48px;
  font-family: inherit;
  box-sizing: border-box;
}
.input-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.action-left {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.file-input {
  display: none;
}
.attach-btn {
  padding: 6px 12px;
  border-radius: 6px;
  border: 1px solid var(--border-color, #d0d5dd);
  background: var(--bg-secondary, #f8f9fa);
  font-size: 13px;
  cursor: pointer;
  transition: all 0.2s;
  white-space: nowrap;
}
.attach-btn:hover:not(:disabled) {
  border-color: #3b82f6;
  color: #2563eb;
}
.attach-btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}
.attach-hint {
  font-size: 11px;
  color: var(--text-muted, #999);
  white-space: nowrap;
}
.web-confirm {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border: 1px solid #f59e0b;
  border-radius: 8px;
  background: #fffbeb;
  box-sizing: border-box;
}
.web-confirm-text {
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-size: 13px;
  color: #92400e;
}
.web-queries {
  font-size: 11px;
  color: #b45309;
  word-break: break-all;
}
.web-confirm-actions {
  display: flex;
  gap: 8px;
  flex-shrink: 0;
}
.attach-panel {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.attach-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.attach-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  max-width: 260px;
  padding: 4px 6px 4px 10px;
  border: 1px solid var(--border-color, #d0d5dd);
  border-radius: 999px;
  background: var(--bg-secondary, #f8f9fa);
  font-size: 12px;
}
.chip-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.chip-size {
  color: var(--text-muted, #999);
  font-size: 11px;
  white-space: nowrap;
}
.chip-remove {
  border: none;
  background: transparent;
  color: var(--text-muted, #888);
  cursor: pointer;
  font-size: 15px;
  line-height: 1;
  padding: 0 2px;
}
.chip-remove:hover {
  color: #e11d48;
}
.attach-error {
  margin: 0;
  font-size: 12px;
  color: #b45309;
}
.attach-error a {
  color: #2563eb;
  text-decoration: underline;
  margin-left: 4px;
}
.tutor-toggle {
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
  padding: 6px 12px;
  border-radius: 6px;
  border: 1px solid var(--border-color, #d0d5dd);
  font-size: 13px;
  user-select: none;
  transition: all 0.2s;
  background: var(--bg-secondary, #f8f9fa);
}
.tutor-toggle.active {
  background: #e8f4fd;
  border-color: #3b82f6;
  color: #2563eb;
}
.tutor-toggle input[type="checkbox"] {
  display: none;
}
.toggle-label {
  white-space: nowrap;
}
.toggle-hint {
  color: var(--text-muted, #999);
  font-size: 11px;
}
.tutor-toggle.active .toggle-hint {
  color: #3b82f6;
}

/* ── Textbook scope picker ─────────────────────────────────────── */
.chat-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.doc-scope-control {
  position: relative;
}
.doc-scope-btn {
  padding: 5px 10px;
  border: 1px solid var(--border-color, #d0d5dd);
  border-radius: 6px;
  background: var(--bg-secondary, #f8f9fa);
  font-size: 12px;
  cursor: pointer;
  max-width: 320px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.doc-scope-btn:hover,
.doc-scope-btn.active {
  border-color: #3b82f6;
  color: #2563eb;
}
.doc-scope-panel {
  position: absolute;
  right: 0;
  top: calc(100% + 6px);
  z-index: 30;
  width: 260px;
  max-height: 320px;
  overflow-y: auto;
  padding: 8px 10px;
  border: 1px solid var(--border-color, #d0d5dd);
  border-radius: 8px;
  background: #fff;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
}
.doc-scope-panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 6px;
  font-size: 12px;
  color: var(--text-muted, #6b7280);
}
.doc-scope-clear {
  border: none;
  background: transparent;
  color: #2563eb;
  font-size: 12px;
  cursor: pointer;
}
.doc-scope-option {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 4px 2px;
  font-size: 13px;
  cursor: pointer;
}
.doc-scope-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.doc-scope-empty {
  margin: 6px 0 2px;
  font-size: 12px;
  color: var(--text-muted, #999);
}

/* ── Clarification panel ───────────────────────────────────────── */
.doc-scope-confirm {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 12px;
  border: 1px solid #3b82f6;
  border-radius: 8px;
  background: #eff6ff;
  box-sizing: border-box;
}
.doc-scope-confirm-text {
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-size: 13px;
  color: #1e40af;
}
.doc-scope-confirm-options {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 16px;
}
.doc-scope-confirm-actions {
  display: flex;
  gap: 8px;
}
</style>
