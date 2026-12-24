<script setup>
import { ref, computed, onMounted, onBeforeUnmount, watch } from 'vue'
import { useVideosStore } from '@/stores/videos'
import { useBilibiliStore } from '@/stores/bilibili'
import { useNotesStore } from '@/stores/notes'
import { useAppStore } from '@/stores/app'
import { renderMarkdown } from '@/composables/useMarkdown'
import BilibiliLoginModal from '@/components/BilibiliLoginModal.vue'
import DocumentNotes from '@/components/DocumentNotes.vue'

const videos = useVideosStore()
const bilibili = useBilibiliStore()
const notes = useNotesStore()
const app = useAppStore()

const showBilibiliLogin = ref(false)

const VIDEO_EXTS = ['mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv', 'webm', 'm4v', 'mpg', 'mpeg', '3gp', 'ogv']
const AUDIO_EXTS = ['wav', 'mp3', 'm4a', 'aac', 'flac', 'ogg', 'opus', 'wma']

const fileInput = ref(null)
const player = ref(null)
const tab = ref('transcript')
const statusText = ref('')
const elapsed = ref(0)
const notesText = ref('')
const notesGenerating = ref(false)
const currentTime = ref(0)
const biliUrl = ref('')
const importingBili = ref(false)
const pageSel = ref(1)
const seekTime = ref(null)
let timer = null

const job = computed(() => videos.activeJob)
const segments = computed(() => job.value?.segments || [])
const mediaUrl = computed(() => job.value?.media_url || '')
const isBilibili = computed(() => job.value?.origin === 'bilibili')

// Reloading the iframe with &t= asks the B 站 player to start there. If the
// player ignores the parameter the video simply starts from the beginning,
// which is why every segment also has an "open on B 站" action.
const iframeSrc = computed(() => {
  if (!isBilibili.value) return ''
  const page = job.value.page || 1
  const t = seekTime.value == null ? '' : `&t=${Math.max(0, Math.floor(seekTime.value))}&autoplay=1`
  return `https://player.bilibili.com/player.html?bvid=${job.value.bvid}&page=${page}&high_quality=1&danmaku=0${t}`
})

const isAudio = computed(() => {
  if (!job.value) return false
  if (job.value.has_video) return false
  return isAudioName(job.value.filename)
})

const notesHtml = computed(() => (notesText.value ? renderMarkdown(notesText.value) : ''))

const busy = computed(() => videos.isTranscribing || notesGenerating.value)

const mainLabel = computed(() => {
  if (videos.isTranscribing) return isBilibili.value ? '获取字幕中...' : '转写中...'
  if (notesGenerating.value) return '生成中...'
  return notesText.value ? '重新生成笔记' : '生成笔记'
})

function sourceLabel(value) {
  return {
    ai_subtitle: 'AI 字幕',
    subtitle: 'UP 主字幕',
    whisper: '本地转写',
    asr: '本地 ASR',
    bilibili_subtitle: 'B 站字幕',
  }[value] || value
}

const activeSeg = computed(() => {
  const list = segments.value
  let lo = 0
  let hi = list.length - 1
  let found = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (list[mid].start <= currentTime.value) {
      found = mid
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  return found
})

watch(job, (value) => {
  stopTimer()
  statusText.value = ''
  currentTime.value = 0
  seekTime.value = null
  pageSel.value = value?.page || 1
  notesText.value = value?.notes || ''
  tab.value = 'notes'
})

onMounted(async () => {
  await videos.loadJobs()
  notes.loadDocs()
  bilibili.checkStatus()
  if (videos.jobs.length && !videos.activeId) {
    await videos.selectJob(videos.jobs[0].id)
  }
})

onBeforeUnmount(stopTimer)

// ── Helpers ───────────────────────────────────────────────────────

function isAudioName(name = '') {
  const ext = name.split('.').pop().toLowerCase()
  return AUDIO_EXTS.includes(ext)
}

function fmtTime(seconds) {
  const total = Math.max(0, Math.round(seconds || 0))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  const mm = String(m).padStart(2, '0')
  const ss = String(s).padStart(2, '0')
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`
}

function fmtDur(seconds) {
  return seconds ? fmtTime(seconds) : '--:--'
}

function statusLabel(status) {
  return {
    uploaded: '待转写',
    transcribing: '转写中',
    transcribed: '已转写',
    error: '出错',
  }[status] || status
}

function startTimer() {
  stopTimer()
  elapsed.value = 0
  timer = setInterval(() => { elapsed.value += 1 }, 1000)
}

function stopTimer() {
  if (timer) {
    clearInterval(timer)
    timer = null
  }
}

// ── Upload ────────────────────────────────────────────────────────

function onUploadClick() { fileInput.value?.click() }

function onFileChange(e) {
  const file = e.target.files[0]
  if (file) uploadOne(file)
  e.target.value = ''
}

function onDragOver(e) { e.preventDefault(); e.currentTarget.classList.add('drag-over') }
function onDragLeave(e) { e.currentTarget.classList.remove('drag-over') }
function onDrop(e) {
  e.preventDefault()
  e.currentTarget.classList.remove('drag-over')
  const file = e.dataTransfer.files[0]
  if (file) uploadOne(file)
}

async function uploadOne(file) {
  const ext = file.name.split('.').pop().toLowerCase()
  if (![...VIDEO_EXTS, ...AUDIO_EXTS].includes(ext)) {
    app.toast(`不支持的格式: .${ext}`, 'error')
    return
  }
  videos.uploading = true
  videos.uploadPercent = 0
  try {
    const created = await videos.uploadFile(file)
    await videos.loadJobs()
    await videos.selectJob(created.id)
    app.toast('上传完成，可以开始转写', 'success')
  } catch (e) {
    app.toast(`上传失败: ${e.message}`, 'error')
  } finally {
    videos.uploading = false
    videos.uploadPercent = 0
  }
}

// ── Job actions ───────────────────────────────────────────────────

async function selectJob(id) {
  if (notes.generating) {
    app.toast('正在生成笔记，完成后再切换', 'info')
    return
  }
  notes.clear()
  if (videos.activeId === id && videos.activeJob) return
  await videos.selectJob(id)
}

async function selectDoc(filename) {
  if (notes.generating) {
    app.toast('正在生成笔记，完成后再切换', 'info')
    return
  }
  videos.clearSelection()
  await notes.selectDoc(filename)
}

async function refreshDocs() {
  await notes.loadDocs()
  if (notes.activeDoc && !notes.docs.some(d => d.filename === notes.activeDoc.filename)) {
    notes.clear()
  }
}

async function removeJob(target) {
  const id = target?.id || videos.activeId
  if (!id) return
  if (!confirm(`确定删除「${target?.title || '这个视频'}」吗？转录和笔记会一起删除。`)) return
  try {
    await videos.removeJob(id)
    if (videos.jobs.length) await videos.selectJob(videos.jobs[0].id)
    app.toast('已删除', 'info')
  } catch (e) {
    app.toast(`删除失败: ${e.message}`, 'error')
  }
}

// ── Transcription ─────────────────────────────────────────────────

// Fetch the transcript (local whisper or B 站 subtitles). Returns false when
// it failed, so the combined "生成笔记" action can stop early.
async function runTranscribe(id) {
  let failed = false
  if (videos.activeJob) {
    videos.activeJob.status = 'transcribing'
    videos.activeJob.error = ''
  }
  statusText.value = '正在检查文件...'
  startTimer()

  try {
    await videos.transcribe(id, (evt) => {
      if (evt.type === 'progress') {
        statusText.value = evt.text || evt.stage
      } else if (evt.type === 'error') {
        failed = true
        app.toast(evt.msg, 'error')
        statusText.value = evt.msg
      } else if (evt.type === 'complete') {
        app.toast(isBilibili.value ? '字幕已获取' : '转写完成', 'success')
      }
    })
  } catch (e) {
    failed = true
    app.toast(`${isBilibili.value ? '获取字幕' : '转写'}失败: ${e.message}`, 'error')
  } finally {
    stopTimer()
    await videos.loadJobs()
    await videos.selectJob(id)
  }
  return !failed
}

async function startTranscribe() {
  if (!job.value || busy.value) return
  await runTranscribe(job.value.id)
}

// ── Notes ─────────────────────────────────────────────────────────

async function runNotes(id) {
  if (notesGenerating.value) return
  notesGenerating.value = true
  notesText.value = ''
  tab.value = 'notes'
  statusText.value = '正在生成学习笔记...'

  let pending = ''
  let flushTimer = null
  const flush = () => {
    if (flushTimer) { clearTimeout(flushTimer); flushTimer = null }
    if (pending) { notesText.value += pending; pending = '' }
  }
  const push = (text) => {
    pending += text
    if (flushTimer) return
    flushTimer = setTimeout(() => {
      if (pending) { notesText.value += pending; pending = '' }
      flushTimer = null
    }, 80)
  }

  try {
    await videos.generateNotes(id, (evt) => {
      if (evt.type === 'progress') {
        statusText.value = evt.text || '正在生成学习笔记...'
      } else if (evt.type === 'delta') {
        push(evt.text)
      } else if (evt.type === 'error') {
        app.toast(evt.msg, 'error')
        statusText.value = evt.msg
      } else if (evt.type === 'complete') {
        flush()
        notesText.value = evt.notes
        app.toast('笔记已生成', 'success')
      }
    })
  } catch (e) {
    flush()
    app.toast(`生成失败: ${e.message}`, 'error')
  } finally {
    flush()
    notesGenerating.value = false
    statusText.value = ''
    await videos.loadJobs()
  }
}

// One button: fetch the transcript if needed, then write the notes.
async function generateAll() {
  if (!job.value || busy.value) return
  const id = job.value.id
  if (!segments.value.length) {
    const ok = await runTranscribe(id)
    if (!ok) return
    await videos.selectJob(id)
  }
  await runNotes(id)
}

function exportNotes() {
  if (!notesText.value) return
  const title = job.value?.title || '学习笔记'
  const blob = new Blob([`# ${title}\n\n${notesText.value}\n`], { type: 'text/markdown;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${title}.md`
  a.click()
  URL.revokeObjectURL(url)
}

// ── Playback ──────────────────────────────────────────────────────

function onTimeUpdate() {
  currentTime.value = player.value?.currentTime || 0
}

function seek(seg) {
  if (isBilibili.value) {
    seekTime.value = seg.start
    return
  }
  if (!player.value) return
  player.value.currentTime = seg.start + 0.01
  player.value.play()
}

function openSegmentOnBilibili(seg) {
  if (!job.value?.bvid) return
  const page = job.value.page || 1
  const t = Math.max(0, Math.floor(seg.start || 0))
  window.open(
    `https://www.bilibili.com/video/${job.value.bvid}/?p=${page}&t=${t}`,
    '_blank',
    'noopener',
  )
}

// ── Bilibili ──────────────────────────────────────────────────────

async function importFromBilibili() {
  const url = biliUrl.value.trim()
  if (!url || importingBili.value) return
  importingBili.value = true
  try {
    const created = await videos.importBilibili(url)
    await videos.loadJobs()
    await videos.selectJob(created.id)
    biliUrl.value = ''
    app.toast('已导入，点「生成笔记」开始', 'success')
  } catch (e) {
    app.toast(`导入失败: ${e.message}`, 'error')
  } finally {
    importingBili.value = false
  }
}

async function onSwitchPart(e) {
  const page = Number(e.target.value)
  if (!job.value || page === job.value.page) return
  try {
    await videos.switchPage(job.value.id, page)
    await videos.loadJobs()
    app.toast(`已切换到 P${page}`, 'info')
  } catch (err) {
    app.toast(`切换失败: ${err.message}`, 'error')
    pageSel.value = job.value.page || 1
  }
}
</script>

<template>
  <div class="video-layout">
    <aside class="video-sidebar">
      <div class="video-sidebar-head">
        <h3>视频</h3>
        <button
          class="btn-sm"
          :class="{ 'btn-login-ok': bilibili.loggedIn }"
          @click="showBilibiliLogin = true"
        >
          {{ bilibili.loggedIn ? 'B站已登录' : 'B站登录' }}
        </button>
      </div>

      <label
        class="upload-area"
        @click="onUploadClick"
        @dragover.prevent="onDragOver"
        @dragleave="onDragLeave"
        @drop="onDrop"
      >
        <input ref="fileInput" type="file" accept="video/*,audio/*" hidden @change="onFileChange" />
        <span class="upload-icon">{{ videos.uploading ? videos.uploadPercent + '%' : '+' }}</span>
        <span>{{ videos.uploading ? '正在上传...' : '点击或拖拽上传视频' }}</span>
        <span class="upload-hint">视频或音频，时长上限 1 小时</span>
      </label>

      <div class="bili-import">
        <input
          v-model="biliUrl"
          type="text"
          placeholder="粘贴 B 站链接或 BV 号"
          @keyup.enter="importFromBilibili"
        />
        <button
          class="btn-sm"
          :disabled="importingBili || !biliUrl.trim()"
          @click="importFromBilibili"
        >
          {{ importingBili ? '导入中' : '导入' }}
        </button>
      </div>

      <div class="video-list">
        <button
          v-for="item in videos.jobs"
          :key="item.id"
          class="video-item"
          :class="{ active: videos.activeId === item.id }"
          @click="selectJob(item.id)"
        >
          <span class="video-item-icon">
            {{ item.origin === 'bilibili' ? '🅱' : (isAudioName(item.filename) ? '🎧' : '🎬') }}
          </span>
          <span class="video-item-main">
            <span class="video-item-name">{{ item.title }}</span>
            <span class="video-item-meta">
              <span class="video-status-dot" :class="item.status" />
              {{ statusLabel(item.status) }} · {{ fmtDur(item.duration_s) }}
            </span>
          </span>
          <span class="video-item-del" @click.stop="removeJob(item)">×</span>
        </button>
        <div v-if="!videos.jobs.length" class="video-list-empty">还没有视频</div>
      </div>

      <div class="video-sidebar-head">
        <h3>文档</h3>
        <button class="btn-sm" title="刷新文档列表" @click="refreshDocs">↻</button>
      </div>
      <div class="video-list">
        <button
          v-for="doc in notes.docs"
          :key="doc.filename"
          class="video-item"
          :class="{ active: notes.activeDoc?.filename === doc.filename }"
          @click="selectDoc(doc.filename)"
        >
          <span class="video-item-icon">📄</span>
          <span class="video-item-main">
            <span class="video-item-name">{{ doc.filename }}</span>
            <span class="video-item-meta">
              {{ doc.chapters.length }} 章
              <template v-if="notes.notesCount(doc.filename)">
                · {{ notes.notesCount(doc.filename) }} 份笔记
              </template>
            </span>
          </span>
        </button>
        <div v-if="!notes.docs.length" class="video-list-empty">还没有导入文档</div>
      </div>
    </aside>

    <div class="video-main">
      <DocumentNotes v-if="notes.activeDoc" />

      <div v-else-if="!job" class="docs-empty">
        <div class="empty-icon">📝</div>
        <p>上传视频、粘贴 B 站链接，或在「资料管理」导入文档，都能生成带出处的学习笔记</p>
      </div>

      <div v-else class="video-detail">
        <header class="video-header">
          <div class="video-title-block">
            <h3>
              {{ job.title }}
              <span v-if="isBilibili && job.page_title" class="video-subtitle">
                P{{ job.page }} {{ job.page_title }}
              </span>
            </h3>
            <div class="video-meta">
              {{ statusLabel(job.status) }}
              <template v-if="job.duration_s"> · {{ fmtDur(job.duration_s) }}</template>
              <template v-if="job.language"> · {{ job.language }}</template>
              <template v-if="job.model"> · {{ job.model }}</template>
              <template v-if="job.data_source"> · {{ sourceLabel(job.data_source) }}</template>
              <template v-if="job.uploader"> · {{ job.uploader }}</template>
            </div>
          </div>
          <div class="video-actions">
            <select
              v-if="isBilibili && (job.pages || []).length > 1"
              v-model.number="pageSel"
              class="part-select"
              @change="onSwitchPart"
            >
              <option v-for="p in job.pages" :key="p.page" :value="p.page">
                P{{ p.page }} {{ p.title }}
              </option>
            </select>
            <button class="btn-primary" :disabled="busy" @click="generateAll">
              {{ mainLabel }}
            </button>
            <button
              v-if="segments.length"
              class="btn-sm"
              :disabled="busy"
              @click="startTranscribe"
            >
              {{ isBilibili ? '重新取字幕' : '重新转写' }}
            </button>
            <button class="btn-sm btn-danger" :disabled="busy" @click="removeJob(job)">删除</button>
          </div>
        </header>

        <div v-if="isBilibili" class="video-player-wrap bili-player">
          <iframe
            :src="iframeSrc"
            frameborder="0"
            scrolling="no"
            allowfullscreen
          />
        </div>
        <div v-else class="video-player-wrap">
          <video
            v-if="!isAudio"
            ref="player"
            class="video-player"
            :src="mediaUrl"
            controls
            preload="metadata"
            @timeupdate="onTimeUpdate"
          />
          <audio
            v-else
            ref="player"
            class="audio-player"
            :src="mediaUrl"
            controls
            preload="metadata"
            @timeupdate="onTimeUpdate"
          />
        </div>

        <div v-if="statusText" class="video-progress">
          <span class="video-spinner" />
          <span>
            {{ statusText }}
            <template v-if="videos.isTranscribing"> · 已用时 {{ elapsed }}s</template>
          </span>
        </div>

        <div v-if="job.error && job.status === 'error'" class="video-error">{{ job.error }}</div>

        <div class="video-tabs">
          <button :class="{ active: tab === 'transcript' }" @click="tab = 'transcript'">
            字幕<template v-if="segments.length"> ({{ segments.length }})</template>
          </button>
          <button :class="{ active: tab === 'notes' }" @click="tab = 'notes'">学习笔记</button>
        </div>

        <div v-show="tab === 'transcript'" class="transcript-list">
          <div v-if="!segments.length" class="video-placeholder">
            <template v-if="isBilibili">
              还没有字幕。点右上角「生成笔记」，会先抓取 UP 主字幕或 AI 字幕。
            </template>
            <template v-else>
              还没有字幕。点右上角「生成笔记」，会先本地转写再整理笔记。
            </template>
          </div>
          <div v-if="isBilibili && segments.length" class="video-hint">
            点击字幕让播放器从该时间点开始；播放器没跳转的话，点行尾 ↗ 在 B 站打开。
          </div>
          <button
            v-for="(seg, i) in segments"
            :key="i"
            class="transcript-seg"
            :class="{ active: i === activeSeg }"
            @click="seek(seg)"
          >
            <span class="seg-time">{{ fmtTime(seg.start) }}</span>
            <span class="seg-text">{{ seg.text }}</span>
            <span
              v-if="isBilibili"
              class="seg-open"
              title="在 B 站打开此时间点"
              @click.stop="openSegmentOnBilibili(seg)"
            >↗</span>
          </button>
        </div>

        <div v-show="tab === 'notes'" class="notes-panel">
          <div v-if="notesText && !notesGenerating" class="notes-toolbar">
            <button class="btn-sm" @click="exportNotes">导出 Markdown</button>
          </div>
          <div v-if="notesHtml" class="msg-content notes-content" v-html="notesHtml" />
          <div v-else class="video-placeholder">
            点右上角「生成笔记」，会先取字幕再整理成结构化学习笔记：概括、课程脉络、知识点、术语和复习题。
          </div>
        </div>
      </div>
    </div>

    <BilibiliLoginModal v-model:open="showBilibiliLogin" />
  </div>
</template>
