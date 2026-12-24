<script setup>
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { useQuizStore } from '@/stores/quiz'
import { useAppStore } from '@/stores/app'
import { letter, shortDate, usageLabel } from '@/utils/format'

const quiz = useQuizStore()
const app = useAppStore()
const router = useRouter()

const TYPE_OPTIONS = [
  { id: 'single', label: '单选' },
  { id: 'multi', label: '多选' },
  { id: 'judge', label: '判断' },
  { id: 'fill', label: '填空' },
  { id: 'short', label: '简答' },
]
const DIFFICULTY_OPTIONS = [
  { id: 'mixed', label: '混合' },
  { id: 'easy', label: '简单' },
  { id: 'medium', label: '中等' },
  { id: 'hard', label: '困难' },
]
const TYPE_LABEL = Object.fromEntries(TYPE_OPTIONS.map(o => [o.id, o.label]))
const DIFFICULTY_LABEL = Object.fromEntries(DIFFICULTY_OPTIONS.map(o => [o.id, o.label]))

const chapters = computed(() => quiz.activeDoc?.chapters || [])
const quizSets = computed(() => quiz.docQuizzes)
const active = computed(() => quiz.activeQuiz)
const questionList = computed(() => quiz.questions)
const busy = computed(() => quiz.generating)
const coverage = computed(() => active.value?.coverage || null)
const coverageChapterTotal = computed(
  () => coverage.value?.chapter_knowledge_points_total || 0,
)
const coverageMissing = computed(() => {
  const byChapter = coverage.value?.by_chapter || {}
  return Object.values(byChapter).flatMap(item => item.missing || []).slice(0, 12)
})
const coverageTitle = computed(() => {
  const target = coverage.value?.knowledge_points_total || 0
  const full = coverageChapterTotal.value
  const head = full > target
    ? `本次目标 ${target} 个知识点；本章共 ${full} 个，其余未选为本次目标`
    : `本次目标 ${target} 个知识点`
  return coverageMissing.value.length
    ? `${head}；未覆盖：${coverageMissing.value.join('、')}`
    : `${head}；目标知识点均已覆盖`
})
const showNew = ref(false)
const form = ref(emptyForm())
const showAnswers = reactive({})
const replacingId = ref('')
const editingId = ref('')
const renaming = ref(false)
const renameText = ref('')
const showAdd = ref(false)
const addDraft = reactive(emptyAddDraft())
const editDraft = reactive({
  stem: '',
  options: [],
  answer: '',
  explanation: '',
  knowledge_point: '',
  difficulty: 'medium',
})

function emptyForm() {
  return {
    title: '',
    requirements: '',
    count: 10,
    from: 0,
    to: 0,
    types: ['single', 'judge', 'fill'],
    difficulty: 'mixed',
  }
}

function emptyAddDraft() {
  return {
    type: 'single',
    stem: '',
    options: ['', '', '', ''],
    answer: '',
    explanation: '',
    knowledge_point: '',
    difficulty: 'medium',
  }
}

function resetAnswers() {
  Object.keys(showAnswers).forEach(key => delete showAnswers[key])
}

watch(() => quiz.activeDoc?.filename, () => {
  showNew.value = false
  editingId.value = ''
  renaming.value = false
  showAdd.value = false
  form.value = emptyForm()
  resetAnswers()
})
watch(() => active.value?.id, () => {
  editingId.value = ''
  renaming.value = false
  showAdd.value = false
  resetAnswers()
})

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
  form.value = { ...emptyForm(), to: Math.max(0, chapters.value.length - 1) }
  showNew.value = !showNew.value
}

function toggleType(id) {
  const list = form.value.types
  const index = list.indexOf(id)
  if (index >= 0) {
    if (list.length === 1) {
      app.toast('至少保留一种题型', 'info')
      return
    }
    list.splice(index, 1)
  } else {
    list.push(id)
  }
}

async function selectDoc(filename) {
  if (busy.value) {
    app.toast('正在出题，完成后再切换', 'info')
    return
  }
  await quiz.selectDoc(filename)
}

async function createQuiz() {
  if (busy.value) return
  resetAnswers()
  const count = Math.max(1, Math.min(50, parseInt(form.value.count, 10) || 10))
  const payload = {
    title: form.value.title.trim(),
    requirements: form.value.requirements.trim(),
    count,
    types: [...form.value.types],
    difficulty: form.value.difficulty,
    chapters: wholeDocument.value ? [] : [...rangeTitles.value],
  }
  showNew.value = false
  try {
    await quiz.generate(payload, (evt) => {
      if (evt.type === 'complete') app.toast(`已生成 ${evt.quiz.questions.length} 道题`, 'success')
      else if (evt.type === 'error') app.toast(evt.msg, 'error')
    })
  } catch (e) {
    app.toast(`出题失败: ${e.message}`, 'error')
  }
}

async function regenerateQuiz() {
  if (!active.value || busy.value) return
  if (!confirm('重新出题会替换当前的全部题目，继续吗？')) return
  resetAnswers()
  try {
    await quiz.regenerate((evt) => {
      if (evt.type === 'complete') app.toast('已重新出题', 'success')
      else if (evt.type === 'error') app.toast(evt.msg, 'error')
    })
  } catch (e) {
    app.toast(`重新出题失败: ${e.message}`, 'error')
  }
}

async function replaceQuestion(q) {
  if (busy.value) return
  replacingId.value = q.id
  try {
    await quiz.regenerateQuestion(q.id, (evt) => {
      if (evt.type === 'error') app.toast(evt.msg, 'error')
    })
    delete showAnswers[q.id]
  } catch (e) {
    app.toast(`换题失败: ${e.message}`, 'error')
  } finally {
    replacingId.value = ''
  }
}

async function deleteQuestion(q, index) {
  if (busy.value) return
  if (!confirm(`删除第 ${index + 1} 题？`)) return
  try {
    await quiz.removeQuestion(q.id)
    delete showAnswers[q.id]
    app.toast('已删除题目', 'info')
  } catch (e) {
    app.toast(`删除失败: ${e.message}`, 'error')
  }
}

async function deleteQuiz() {
  if (!active.value || busy.value) return
  if (!confirm(`删除「${active.value.title}」？原文不受影响。`)) return
  try {
    await quiz.removeQuiz(active.value.id)
    app.toast('已删除题集', 'info')
  } catch (e) {
    app.toast(`删除失败: ${e.message}`, 'error')
  }
}

function typeLabel(type) {
  return TYPE_LABEL[type] || type
}
function difficultyLabel(value) {
  return DIFFICULTY_LABEL[value] || value || '混合'
}
function answerText(q) {
  const answer = q.answer || []
  if (q.type === 'single' || q.type === 'multi' || q.type === 'judge') {
    return answer.map(i => `${letter(i)}. ${(q.options || [])[i] ?? ''}`).join('；')
  }
  return answer.join(' / ')
}
function anchorText(q) {
  const source = q.source || {}
  const pages = source.pages || []
  let page = ''
  if (pages.length) {
    page = pages.length > 1 && pages[1] !== pages[0]
      ? ` · p.${pages[0]}-${pages[1]}`
      : ` · p.${pages[0]}`
  }
  return `${source.chapter || '原文'}${page}`
}
function rangeLabel(record) {
  const titles = record?.chapters || []
  if (!titles.length) return '全文'
  if (chapters.value.length && titles.length >= chapters.value.length) return '全文'
  return titles.length === 1
    ? titles[0]
    : `${titles[0]} — ${titles[titles.length - 1]}（${titles.length} 章）`
}
function toggleAnswer(id) {
  showAnswers[id] = !showAnswers[id]
}

// Explainability for the "待确认" badge: the verification pass stores what it
// answered, how confident it was, and the source sentence it leaned on.
function verifyChoice(q) {
  const chosen = q.check_detail?.answer || []
  if (!chosen.length) return '未作答'
  if (q.type === 'judge') {
    return chosen.map(i => (q.options || [])[i] || (i === 0 ? '正确' : '错误')).join(' / ')
  }
  return chosen.map(i => letter(i)).join(' / ')
}

function verifyTitle(q) {
  const detail = q.check_detail || {}
  const parts = [`模型复核选：${verifyChoice(q)}`]
  if (detail.confident === false) parts.push('模型对原文把握不大')
  if (detail.basis) parts.push(`依据：${detail.basis}`)
  return parts.join(' · ')
}

function stopGeneration() {
  if (quiz.cancel()) app.toast('已停止生成', 'info')
}

function startRename() {
  if (!active.value || busy.value) return
  renameText.value = active.value.title || ''
  renaming.value = true
}

function startPractice() {
  if (!active.value || !questionList.value.length) return
  router.push({ name: 'practice', query: { quiz: active.value.id } })
}

async function saveRename() {
  if (busy.value) return
  const title = renameText.value.trim()
  if (!title) return app.toast('标题不能为空', 'error')
  try {
    await quiz.renameQuiz({ title })
    renaming.value = false
    app.toast('已重命名', 'success')
  } catch (e) {
    app.toast(`重命名失败: ${e.message}`, 'error')
  }
}

function openAdd() {
  if (busy.value) return
  Object.assign(addDraft, emptyAddDraft())
  showAdd.value = !showAdd.value
}

function setAddType(type) {
  addDraft.type = type
  addDraft.answer = type === 'judge' ? '正确' : ''
  if (type === 'fill' || type === 'short') addDraft.options = []
  else if (addDraft.options.length < 3) addDraft.options = ['', '', '', '']
}

async function submitAdd() {
  if (busy.value) return
  const type = addDraft.type
  const stem = addDraft.stem.trim()
  if (!stem) return app.toast('题干不能为空', 'error')
  let answer
  if (type === 'fill' || type === 'short') {
    answer = addDraft.answer.split(/\s*[/／]\s*/).map(text => text.trim()).filter(Boolean)
  } else if (type === 'judge') {
    answer = [addDraft.answer.trim() || '正确']
  } else {
    answer = addDraft.answer.split(/[,，、\s]+/).filter(Boolean).map(value => letterIndex(value))
  }
  const payload = {
    type,
    stem,
    options: (type === 'single' || type === 'multi')
      ? addDraft.options.map(opt => opt.trim()).filter(Boolean)
      : [],
    answer,
    explanation: addDraft.explanation.trim(),
    knowledge_point: addDraft.knowledge_point.trim(),
    difficulty: addDraft.difficulty,
  }
  try {
    await quiz.addQuestion(payload)
    showAdd.value = false
    app.toast('已添加题目', 'success')
  } catch (e) {
    app.toast(`添加失败: ${e.message}`, 'error')
  }
}

function letterIndex(value) {
  const text = String(value).trim().toUpperCase()
  if (/^[A-Z]$/.test(text)) return text.charCodeAt(0) - 65
  const number = parseInt(text, 10)
  return Number.isNaN(number) ? -1 : number
}

function startEdit(q) {
  if (busy.value) return
  editingId.value = q.id
  editDraft.stem = q.stem
  editDraft.options = [...(q.options || [])]
  editDraft.answer = (q.type === 'fill' || q.type === 'short')
    ? (q.answer || []).join(' / ')
    : (q.answer || []).map(i => letter(i)).join(',')
  editDraft.explanation = q.explanation || ''
  editDraft.knowledge_point = q.knowledge_point || ''
  editDraft.difficulty = q.difficulty || 'medium'
}

function cancelEdit() {
  editingId.value = ''
}

async function saveEdit(q) {
  if (busy.value) return
  const objective = q.type === 'single' || q.type === 'multi' || q.type === 'judge'
  const payload = {
    stem: editDraft.stem.trim(),
    explanation: editDraft.explanation.trim(),
    knowledge_point: editDraft.knowledge_point.trim(),
    difficulty: editDraft.difficulty,
  }
  if (objective) {
    payload.options = editDraft.options.map(opt => opt.trim()).filter(Boolean)
    payload.answer = editDraft.answer
      .split(/[,，、\s]+/)
      .filter(Boolean)
      .map(value => letterIndex(value))
  } else {
    payload.answer = editDraft.answer
      .split(/\s*[/／]\s*/)
      .map(text => text.trim())
      .filter(Boolean)
  }
  try {
    await quiz.editQuestion(q.id, payload)
    editingId.value = ''
    app.toast('已保存修改', 'success')
  } catch (e) {
    app.toast(`保存失败: ${e.message}`, 'error')
  }
}

function download(text, filename, mime) {
  const blob = new Blob([text], { type: mime })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}
function safeName(title) {
  return (title || '练习题').replace(/[\\/:*?"<>|]/g, '_')
}

function exportMarkdown() {
  if (!active.value || !questionList.value.length) return
  const lines = [
    `# ${active.value.title}`,
    '',
    `来源：${active.value.source}`,
    `范围：${rangeLabel(active.value)}`,
    `题型：${(active.value.types || []).map(typeLabel).join(' / ')}`,
    `题数：${questionList.value.length}`,
    '',
  ]
  questionList.value.forEach((q, i) => {
    lines.push(`## ${i + 1}. ${q.stem}`, '')
    ;(q.options || []).forEach((opt, j) => lines.push(`${letter(j)}. ${opt}`))
    lines.push('', `答案：${answerText(q)}`)
    if (q.explanation) lines.push('', `解析：${q.explanation}`)
    if (q.knowledge_point) lines.push('', `知识点：${q.knowledge_point}`)
    lines.push('', `出处：${anchorText(q)}`, '')
  })
  download(`${lines.join('\n')}\n`, `${safeName(active.value.title)}.md`, 'text/markdown;charset=utf-8')
}

function exportJson() {
  if (!active.value) return
  download(
    JSON.stringify(active.value, null, 2),
    `${safeName(active.value.title)}.json`,
    'application/json;charset=utf-8',
  )
}

onMounted(async () => {
  await quiz.loadData()
  if (!quiz.activeDoc && quiz.docs.length) {
    await quiz.selectDoc(quiz.docs[0].filename)
  }
})
</script>

<template>
  <div class="video-layout">
    <aside class="video-sidebar">
      <div class="video-sidebar-head">
        <h3>出题</h3>
        <button class="btn-sm" title="刷新文档列表" :disabled="busy" @click="quiz.loadData()">↻</button>
      </div>
      <div class="video-list">
        <button
          v-for="doc in quiz.docs"
          :key="doc.filename"
          class="video-item"
          :class="{ active: quiz.activeDoc?.filename === doc.filename }"
          @click="selectDoc(doc.filename)"
        >
          <span class="video-item-icon">📄</span>
          <span class="video-item-main">
            <span class="video-item-name">{{ doc.filename }}</span>
            <span class="video-item-meta">
              {{ doc.chapters.length }} 章
              <template v-if="quiz.quizCount(doc.filename)">
                · {{ quiz.quizCount(doc.filename) }} 套题
              </template>
            </span>
          </span>
        </button>
        <div v-if="!quiz.docs.length" class="video-list-empty">还没有导入文档</div>
      </div>
    </aside>

    <div class="video-main">
      <div v-if="!quiz.activeDoc" class="docs-empty">
        <div class="empty-icon">🧠</div>
        <p>先在「资料管理」导入教材，再按章节出题</p>
      </div>

      <div v-else class="video-detail doc-views">
        <header class="video-header">
          <div class="video-title-block">
            <h3>{{ quiz.activeDoc.filename }}</h3>
            <div class="video-meta">{{ chapters.length }} 章 · {{ quizSets.length }} 套题</div>
          </div>
          <div class="video-actions">
            <button class="btn-primary" :disabled="busy" @click="openNew">
              {{ showNew ? '收起' : '＋ 新建题集' }}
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
              <span class="note-label">题目数量</span>
              <input
                v-model="form.count"
                class="note-input"
                type="number"
                min="1"
                max="50"
                step="1"
              />
            </label>
            <label class="note-field note-field-short">
              <span class="note-label">难度</span>
              <select v-model="form.difficulty" class="note-select">
                <option v-for="opt in DIFFICULTY_OPTIONS" :key="opt.id" :value="opt.id">
                  {{ opt.label }}
                </option>
              </select>
            </label>
          </div>

          <div class="quiz-type-row">
            <span class="note-label">题型</span>
            <label v-for="opt in TYPE_OPTIONS" :key="opt.id" class="quiz-type-check">
              <input
                type="checkbox"
                :checked="form.types.includes(opt.id)"
                @change="toggleType(opt.id)"
              />
              {{ opt.label }}
            </label>
          </div>

          <input
            v-model="form.title"
            class="note-input"
            maxlength="120"
            placeholder="题集标题（可留空，自动生成）"
          />
          <textarea
            v-model="form.requirements"
            class="note-requirements"
            rows="3"
            maxlength="4000"
            placeholder="出题要求（可留空）。例如：只考教材原话、多出计算题、避免死记硬背"
          />
          <div class="note-form-actions">
            <button class="btn-primary" :disabled="busy" @click="createQuiz">生成</button>
            <button class="btn-sm" :disabled="busy" @click="showNew = false">取消</button>
            <span class="video-hint">按章节分配题量，题目会标注原文出处</span>
          </div>
        </div>

        <div v-if="quizSets.length" class="note-tabs">
          <button
            v-for="item in quizSets"
            :key="item.id"
            class="note-tab"
            :class="{ active: item.id === active?.id }"
            :disabled="busy"
            @click="quiz.selectQuiz(item.id)"
          >
            <span class="note-tab-title">{{ item.title }}</span>
            <span class="note-tab-date">{{ item.question_count }} 题 · {{ shortDate(item.updated_at) }}</span>
          </button>
        </div>

        <details v-if="chapters.length" class="doc-outline">
          <summary>章节大纲（{{ chapters.length }}）</summary>
          <ol>
            <li v-for="(title, i) in chapters" :key="i">{{ title }}</li>
          </ol>
        </details>

        <div v-if="busy && quiz.progressText" class="video-progress">
          <span class="video-spinner" />
          <span>{{ quiz.progressText }}</span>
          <button class="btn-sm" @click="stopGeneration">停止</button>
        </div>

        <template v-if="active">
          <div class="note-meta-line">
            <span>来源：{{ active.source }}</span>
            <span>{{ questionList.length }} 题</span>
            <span>范围：{{ rangeLabel(active) }}</span>
            <span v-if="active.types?.length">
              题型：{{ active.types.map(typeLabel).join(' / ') }}
            </span>
            <span>难度：{{ difficultyLabel(active.difficulty) }}</span>
            <span v-if="active.requirements" class="note-requirements-chip" :title="active.requirements">
              要求：{{ active.requirements }}
            </span>
            <span v-if="active.usage?.calls" :title="`输入 ${active.usage.input_tokens} / 输出 ${active.usage.output_tokens} tokens`">
              本次生成：{{ usageLabel(active.usage) }}
            </span>
            <span v-if="active.last_usage?.calls">上次换题：{{ usageLabel(active.last_usage) }}</span>
            <span
              v-if="coverage?.knowledge_points_total"
              :title="coverageTitle"
            >
              知识点覆盖：{{ coverage.knowledge_points_covered }}/{{ coverage.knowledge_points_total }}
              <template v-if="coverageChapterTotal > coverage.knowledge_points_total">
                · 全章 {{ coverageChapterTotal }}
              </template>
            </span>
            <span v-if="quiz.updatedAt">更新于 {{ shortDate(quiz.updatedAt) }}</span>
          </div>

          <div class="note-actions">
            <button
              class="btn-primary"
              :disabled="busy || !questionList.length"
              @click="startPractice"
            >
              开始作答
            </button>
            <button class="btn-sm" :disabled="busy" @click="startRename">重命名</button>
            <button class="btn-sm" :disabled="busy" @click="openAdd">
              {{ showAdd ? '收起加题' : '＋ 手工加题' }}
            </button>
            <button class="btn-sm" :disabled="busy" @click="regenerateQuiz">重新出题</button>
            <button class="btn-sm" :disabled="busy" @click="exportMarkdown">导出 Markdown</button>
            <button class="btn-sm" :disabled="busy" @click="exportJson">导出 JSON</button>
            <button class="btn-sm btn-danger" :disabled="busy" @click="deleteQuiz">删除</button>
          </div>

          <div v-if="renaming" class="refine-box">
            <input
              v-model="renameText"
              class="note-input"
              maxlength="120"
              placeholder="题集标题"
              @keyup.enter="saveRename"
            />
            <button class="btn-primary" :disabled="busy" @click="saveRename">保存</button>
            <button class="btn-sm" @click="renaming = false">取消</button>
          </div>

          <div v-if="showAdd" class="note-form">
            <div class="note-form-row">
              <label class="note-field note-field-short">
                <span class="note-label">题型</span>
                <select v-model="addDraft.type" class="note-select" @change="setAddType($event.target.value)">
                  <option v-for="opt in TYPE_OPTIONS" :key="opt.id" :value="opt.id">
                    {{ opt.label }}
                  </option>
                </select>
              </label>
              <label class="note-field note-field-short">
                <span class="note-label">难度</span>
                <select v-model="addDraft.difficulty" class="note-select">
                  <option v-for="opt in DIFFICULTY_OPTIONS.slice(1)" :key="opt.id" :value="opt.id">
                    {{ opt.label }}
                  </option>
                </select>
              </label>
            </div>
            <textarea
              v-model="addDraft.stem"
              class="note-requirements"
              rows="3"
              maxlength="2000"
              placeholder="题干"
            />
            <div v-if="addDraft.type === 'single' || addDraft.type === 'multi'" class="quiz-edit-options">
              <label v-for="(option, i) in addDraft.options" :key="i" class="quiz-edit-option">
                <span class="quiz-opt-key">{{ letter(i) }}</span>
                <input v-model="addDraft.options[i]" class="note-input" :placeholder="`选项 ${letter(i)}`" />
              </label>
            </div>
            <label class="note-field">
              <span class="note-label">
                {{ addDraft.type === 'judge' ? '答案（正确 / 错误）'
                  : (addDraft.type === 'fill' || addDraft.type === 'short')
                    ? '答案（多个可接受写法用 / 分隔）'
                    : '答案（多选逗号分隔，如 A,C）' }}
              </span>
              <input v-model="addDraft.answer" class="note-input" />
            </label>
            <textarea
              v-model="addDraft.explanation"
              class="note-requirements"
              rows="2"
              placeholder="解析（可选）"
            />
            <input
              v-model="addDraft.knowledge_point"
              class="note-input"
              maxlength="60"
              placeholder="知识点（可选）"
            />
            <div class="note-form-actions">
              <button class="btn-primary" :disabled="busy" @click="submitAdd">添加</button>
              <button class="btn-sm" @click="showAdd = false">取消</button>
              <span class="video-hint">手工题不经过模型校验，出处标为「手动添加」</span>
            </div>
          </div>
        </template>

        <div v-if="questionList.length" class="quiz-list">
          <article v-for="(q, idx) in questionList" :key="q.id" class="quiz-question">
            <div class="quiz-q-head">
              <span class="quiz-q-index">第 {{ idx + 1 }} 题</span>
              <span class="quiz-badge">{{ typeLabel(q.type) }}</span>
              <span class="quiz-badge">{{ difficultyLabel(q.difficulty) }}</span>
              <span
                v-if="q.check === 'suspect'"
                class="quiz-badge quiz-badge-warn"
                :title="verifyTitle(q)"
              >
                待确认
              </span>
              <span class="quiz-q-spacer" />
              <template v-if="editingId !== q.id">
                <button class="btn-sm" :disabled="busy" @click="startEdit(q)">编辑</button>
                <button class="btn-sm" :disabled="busy" @click="replaceQuestion(q)">
                  {{ replacingId === q.id ? '换题中...' : '换一题' }}
                </button>
                <button class="btn-sm btn-danger" :disabled="busy" @click="deleteQuestion(q, idx)">
                  删除
                </button>
              </template>
            </div>

            <template v-if="editingId === q.id">
              <label class="note-field">
                <span class="note-label">题干</span>
                <textarea v-model="editDraft.stem" class="note-requirements" rows="3" />
              </label>
              <div v-if="q.type !== 'judge' && editDraft.options.length" class="quiz-edit-options">
                <label v-for="(option, i) in editDraft.options" :key="i" class="quiz-edit-option">
                  <span class="quiz-opt-key">{{ letter(i) }}</span>
                  <input v-model="editDraft.options[i]" class="note-input" />
                </label>
              </div>
              <div v-else-if="q.type === 'judge'" class="video-hint">
                判断题选项固定为「正确 / 错误」
              </div>
              <label class="note-field">
                <span class="note-label">
                  {{ (q.type === 'fill' || q.type === 'short')
                    ? '答案（多个可接受写法用 / 分隔）'
                    : '答案（多选逗号分隔，如 A,C）' }}
                </span>
                <input v-model="editDraft.answer" class="note-input" />
              </label>
              <textarea
                v-model="editDraft.explanation"
                class="note-requirements"
                rows="2"
                placeholder="解析（可选）"
              />
              <div class="note-form-row">
                <input
                  v-model="editDraft.knowledge_point"
                  class="note-input"
                  maxlength="60"
                  placeholder="知识点（可选）"
                />
                <select v-model="editDraft.difficulty" class="note-select">
                  <option v-for="opt in DIFFICULTY_OPTIONS.slice(1)" :key="opt.id" :value="opt.id">
                    {{ opt.label }}
                  </option>
                </select>
              </div>
              <div class="note-form-actions">
                <button class="btn-primary" :disabled="busy" @click="saveEdit(q)">保存</button>
                <button class="btn-sm" @click="cancelEdit">取消</button>
              </div>
            </template>

            <template v-else>
              <p class="quiz-stem">{{ q.stem }}</p>

              <ul v-if="q.options?.length" class="quiz-options">
                <li
                  v-for="(opt, i) in q.options"
                  :key="i"
                  :class="{ correct: showAnswers[q.id] && (q.answer || []).includes(i) }"
                >
                  <span class="quiz-opt-key">{{ letter(i) }}</span>
                  <span>{{ opt }}</span>
                </li>
              </ul>

              <div class="quiz-q-foot">
                <button class="btn-sm" @click="toggleAnswer(q.id)">
                  {{ showAnswers[q.id] ? '隐藏答案' : '看答案' }}
                </button>
                <span class="quiz-anchor">{{ anchorText(q) }}</span>
              </div>

              <div v-if="showAnswers[q.id]" class="quiz-answer">
                <div><strong>答案：</strong>{{ answerText(q) }}</div>
                <div v-if="q.explanation"><strong>解析：</strong>{{ q.explanation }}</div>
                <div v-if="q.knowledge_point" class="quiz-kp">知识点：{{ q.knowledge_point }}</div>
                <div v-if="q.check === 'suspect'" class="quiz-check-detail">
                  <strong>模型复核：</strong>{{ verifyChoice(q) }}
                  <template v-if="q.check_detail?.confident === false">（对原文把握不大）</template>
                  <template v-if="q.check_detail?.basis"> · 依据：{{ q.check_detail.basis }}</template>
                </div>
              </div>
            </template>
          </article>
        </div>

        <div v-else-if="!busy && !showNew && active" class="video-placeholder">
          这套题还没有题目，可以点「重新出题」。
        </div>

        <div v-else-if="!busy && !showNew" class="video-placeholder">
          这份文档还没有题集。点右上角「＋ 新建题集」，选章节、题量和题型即可。
        </div>
      </div>
    </div>
  </div>
</template>
