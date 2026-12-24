<script setup>
import { computed, ref, watch } from 'vue'
import { useNotesStore } from '@/stores/notes'
import { useAppStore } from '@/stores/app'
import { renderMarkdown } from '@/composables/useMarkdown'
import { shortDate, usageLabel } from '@/utils/format'

const notes = useNotesStore()
const app = useAppStore()

const doc = computed(() => notes.activeDoc)
const chapters = computed(() => doc.value?.chapters || [])
const docNotes = computed(() => notes.docNotes)
const active = computed(() => notes.activeNote)
const notesHtml = computed(() => (notes.notesText ? renderMarkdown(notes.notesText) : ''))
const busy = computed(() => notes.generating)

const showNew = ref(false)
const form = ref({ title: '', requirements: '', targetChars: '', from: 0, to: 0 })
const refineText = ref('')
const editing = ref(false)
const editTitle = ref('')
const editBody = ref('')

const rangeTitles = computed(() => {
  const list = chapters.value
  if (!list.length) return []
  const from = Math.max(0, Math.min(form.value.from, form.value.to))
  const to = Math.min(list.length - 1, Math.max(form.value.from, form.value.to))
  return list.slice(from, to + 1)
})
const wholeDocument = computed(
  () => !chapters.value.length || rangeTitles.value.length === chapters.value.length,
)

function openNew() {
  if (busy.value) return
  form.value = {
    title: '',
    requirements: '',
    targetChars: '',
    from: 0,
    to: Math.max(0, chapters.value.length - 1),
  }
  showNew.value = !showNew.value
}

function emptyForm() {
  return { title: '', requirements: '', targetChars: '', from: 0, to: 0 }
}

watch(() => doc.value?.filename, () => {
  showNew.value = false
  form.value = emptyForm()
  refineText.value = ''
  editing.value = false
})
watch(() => active.value?.id, () => {
  editing.value = false
})

async function createNote() {
  if (busy.value) return
  const title = form.value.title.trim()
  const requirements = form.value.requirements.trim()
  const target = Math.max(0, Math.min(50000, parseInt(form.value.targetChars, 10) || 0))
  const selected = wholeDocument.value ? [] : [...rangeTitles.value]
  showNew.value = false
  try {
    const ok = await notes.generate(
      { title, requirements, chapters: selected, target_chars: target },
      (evt) => {
        if (evt.type === 'complete') app.toast('笔记已生成', 'success')
        else if (evt.type === 'error') app.toast(evt.msg, 'error')
      },
    )
    if (ok) form.value = emptyForm()
  } catch (e) {
    app.toast(`生成失败: ${e.message}`, 'error')
  }
}

function rangeLabel(note) {
  const titles = note?.chapter_titles || []
  if (!titles.length) return ''
  const first = titles[0]
  const last = titles[titles.length - 1]
  return titles.length === 1 ? first : `${first} — ${last}（${titles.length} 章）`
}

async function regenerate() {
  if (!active.value || busy.value) return
  try {
    await notes.regenerate(undefined, (evt) => {
      if (evt.type === 'complete') app.toast('已重新生成', 'success')
      else if (evt.type === 'error') app.toast(evt.msg, 'error')
    })
  } catch (e) {
    app.toast(`重新生成失败: ${e.message}`, 'error')
  }
}

async function submitRefine() {
  if (!active.value || busy.value) return
  const text = refineText.value.trim()
  if (!text) return
  try {
    const ok = await notes.refine(text, (evt) => {
      if (evt.type === 'complete') app.toast('笔记已按你的要求更新', 'success')
      else if (evt.type === 'error') app.toast(evt.msg, 'error')
    })
    if (ok) refineText.value = ''
  } catch (e) {
    app.toast(`改进失败: ${e.message}`, 'error')
  }
}

function stopGeneration() {
  if (notes.cancel()) app.toast('已停止生成', 'info')
}

function startNoteEdit() {
  if (!active.value || busy.value) return
  editTitle.value = active.value.title || ''
  editBody.value = notes.notesText || ''
  editing.value = true
}

function cancelNoteEdit() {
  editing.value = false
}

async function saveNoteEdit() {
  if (!active.value || busy.value) return
  const title = editTitle.value.trim()
  const body = editBody.value.trim()
  if (!title) return app.toast('标题不能为空', 'error')
  if (!body) return app.toast('正文不能为空', 'error')
  try {
    await notes.editNote({ title, notes: body })
    editing.value = false
    app.toast('已保存修改', 'success')
  } catch (e) {
    app.toast(`保存失败: ${e.message}`, 'error')
  }
}

async function removeNote() {
  if (!active.value || busy.value) return
  if (!confirm(`删除「${active.value.title}」？原文不受影响。`)) return
  try {
    await notes.removeNote(active.value.id)
    app.toast('已删除笔记', 'info')
  } catch (e) {
    app.toast(`删除失败: ${e.message}`, 'error')
  }
}

function exportNotes() {
  if (!notes.notesText) return
  const title = active.value?.title || doc.value?.filename || '学习笔记'
  const blob = new Blob([`# ${title}\n\n${notes.notesText}\n`], {
    type: 'text/markdown;charset=utf-8',
  })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${title.replace(/[\\/:*?"<>|]/g, '_')}.md`
  a.click()
  URL.revokeObjectURL(url)
}
</script>

<template>
  <div class="video-detail doc-views">
    <header class="video-header">
      <div class="video-title-block">
        <h3>{{ doc.filename }}</h3>
        <div class="video-meta">
          {{ chapters.length }} 章 · {{ docNotes.length }} 份笔记
        </div>
      </div>
      <div class="video-actions">
        <button class="btn-primary" :disabled="busy" @click="openNew">
          ＋ 新建笔记
        </button>
      </div>
    </header>

    <div v-if="showNew" class="note-form">
      <div class="note-form-row">
        <label class="note-field">
          <span class="note-label">章节范围</span>
          <span v-if="chapters.length" class="range-selects">
            <select v-model.number="form.from" class="note-select">
              <option v-for="(title, i) in chapters" :key="i" :value="i">
                {{ i + 1 }}. {{ title }}
              </option>
            </select>
            <span class="range-dash">到</span>
            <select v-model.number="form.to" class="note-select">
              <option v-for="(title, i) in chapters" :key="i" :value="i">
                {{ i + 1 }}. {{ title }}
              </option>
            </select>
          </span>
          <span v-else class="video-hint">没有章节信息，使用全文</span>
        </label>
        <label class="note-field note-field-short">
          <span class="note-label">总字数</span>
          <input
            v-model="form.targetChars"
            class="note-input"
            type="number"
            min="0"
            max="50000"
            step="100"
            placeholder="不限"
          />
        </label>
      </div>
      <input
        v-model="form.title"
        class="note-input"
        placeholder="笔记标题（可留空，自动取正文标题）"
        maxlength="120"
      />
      <textarea
        v-model="form.requirements"
        class="note-requirements"
        rows="3"
        maxlength="4000"
        placeholder="特殊要求（可留空，由 agent 按材料自主决定结构）。例如：面向期末复习，只保留考点，公式给出推导"
      />
      <div class="note-form-actions">
        <button class="btn-primary" :disabled="busy" @click="createNote">生成</button>
        <button class="btn-sm" :disabled="busy" @click="showNew = false">取消</button>
        <span class="video-hint">留空要求时，agent 会自己决定章节划分与详略</span>
      </div>
    </div>

    <div v-if="docNotes.length" class="note-tabs">
      <button
        v-for="n in docNotes"
        :key="n.id"
        class="note-tab"
        :class="{ active: n.id === active?.id }"
        :disabled="busy"
        @click="notes.selectNote(n.id)"
      >
        <span class="note-tab-title">{{ n.title }}</span>
        <span class="note-tab-date">{{ shortDate(n.updated_at) }}</span>
      </button>
    </div>

    <details v-if="chapters.length" class="doc-outline">
      <summary>章节大纲（{{ chapters.length }}）</summary>
      <ol>
        <li v-for="(title, i) in chapters" :key="i">{{ title }}</li>
      </ol>
    </details>

    <div v-if="notes.progressText" class="video-progress">
      <span class="video-spinner" />
      <span>{{ notes.progressText }}</span>
      <button class="btn-sm" @click="stopGeneration">停止</button>
    </div>

    <template v-if="active || notes.notesText">
      <div class="note-meta-line">
        <span>来源：{{ active?.source || doc.filename }}</span>
        <span
          v-if="active?.chapter_titles?.length && active.chapter_titles.length !== chapters.length"
          class="note-requirements-chip"
          :title="active.chapter_titles.join(' / ')"
        >
          范围：{{ rangeLabel(active) }}
        </span>
        <span v-if="active?.target_chars">目标 {{ active.target_chars }} 字</span>
        <span v-if="active?.requirements" class="note-requirements-chip" :title="active.requirements">
          要求：{{ active.requirements }}
        </span>
        <span v-if="active?.usage?.calls" :title="`输入 ${active.usage.input_tokens} / 输出 ${active.usage.output_tokens} tokens`">
          本次生成：{{ usageLabel(active.usage) }}
        </span>
        <span v-if="active?.last_usage?.calls">上次改进：{{ usageLabel(active.last_usage) }}</span>
        <span v-if="notes.updatedAt">更新于 {{ shortDate(notes.updatedAt) }}</span>
      </div>

      <div class="note-actions">
        <button v-if="!editing" class="btn-sm" :disabled="busy" @click="startNoteEdit">编辑</button>
        <button class="btn-sm" :disabled="busy || editing" @click="regenerate">重新生成</button>
        <button class="btn-sm" :disabled="busy || editing" @click="exportNotes">导出 Markdown</button>
        <button class="btn-sm btn-danger" :disabled="busy || editing" @click="removeNote">删除</button>
      </div>

      <div v-if="editing" class="note-edit">
        <input
          v-model="editTitle"
          class="note-input"
          maxlength="120"
          placeholder="标题"
        />
        <textarea
          v-model="editBody"
          class="note-requirements note-edit-body"
          rows="18"
          placeholder="Markdown 正文"
        />
        <div class="note-form-actions">
          <button class="btn-primary" :disabled="busy" @click="saveNoteEdit">保存</button>
          <button class="btn-sm" @click="cancelNoteEdit">取消</button>
          <span class="video-hint">直接修改 Markdown；保存后原文与生成缓存不受影响</span>
        </div>
      </div>

      <div v-else-if="notesHtml" class="msg-content notes-content doc-notes" v-html="notesHtml" />

      <div v-if="!editing" class="refine-box">
        <input
          v-model="refineText"
          class="note-input"
          :disabled="busy"
          maxlength="2000"
          placeholder="对这份笔记提要求，例如：压缩到一页 / 增加公式推导 / 改成考点清单"
          @keyup.enter="submitRefine"
        />
        <button class="btn-primary" :disabled="busy || !refineText.trim()" @click="submitRefine">
          改进
        </button>
      </div>
    </template>

    <div v-else-if="!busy && !showNew" class="video-placeholder">
      这份文档还没有笔记。点右上角「＋ 新建笔记」：可以留空让 agent 自主决定，也可以写明复习重点。
    </div>
  </div>
</template>
