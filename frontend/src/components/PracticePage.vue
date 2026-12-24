<script setup>
import { computed, onMounted, reactive } from 'vue'
import { useRoute } from 'vue-router'
import { usePracticeStore } from '@/stores/practice'
import { useAppStore } from '@/stores/app'
import { letter, shortDate } from '@/utils/format'

const practice = usePracticeStore()
const app = useAppStore()
const route = useRoute()

const TYPE_OPTIONS = [
  { id: 'single', label: '单选' },
  { id: 'multi', label: '多选' },
  { id: 'judge', label: '判断' },
  { id: 'fill', label: '填空' },
  { id: 'short', label: '简答' },
]
const DIFFICULTY_LABEL = { easy: '简单', medium: '中等', hard: '困难', mixed: '混合' }
const TYPE_LABEL = Object.fromEntries(TYPE_OPTIONS.map(o => [o.id, o.label]))

const STATUS_LABEL = {
  correct: '✅ 回答正确',
  wrong: '❌ 回答错误',
  pending: '⚠️ 待确认',
  unanswered: '⚪ 未作答',
  ungraded: '📝 请自评',
}
const STATUS_ORDER = ['correct', 'wrong', 'pending', 'unanswered', 'ungraded']
const STATUS_SHORT = {
  correct: '答对', wrong: '答错', pending: '待确认',
  unanswered: '未作答', ungraded: '待自评',
}

const redoOpen = reactive({})
const redoAnswers = reactive({})
const redoResults = reactive({})
const redoing = reactive({})

const resultChips = computed(() => {
  const counts = {}
  for (const item of Object.values(practice.results)) {
    counts[item.status] = (counts[item.status] || 0) + 1
  }
  return STATUS_ORDER.filter(status => counts[status])
    .map(status => ({ status, label: STATUS_SHORT[status], count: counts[status] }))
})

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

function resultFor(q) {
  return practice.results[q.id] || null
}
function locked(q) {
  return Boolean(resultFor(q))
}
function needsReview(result) {
  return result?.status === 'pending' || result?.status === 'ungraded'
}
function choose(q, index) {
  if (q.type === 'multi') practice.toggleMulti(q.id, index)
  else practice.selectSingle(q.id, index)
}
function isChosen(q, index) {
  return practice.isSelected(q.id, index)
}

async function submitAll() {
  if (practice.submitting) return
  if (!practice.answeredCount) {
    app.toast('至少答一题再提交', 'info')
    return
  }
  try {
    const summary = await practice.submit()
    app.toast(
      `批改完成：答对 ${summary.correct || 0} · 答错 ${summary.wrong || 0}`,
      'success',
    )
  } catch (e) {
    app.toast(`提交失败: ${e.message}`, 'error')
  }
}

function resetQuiz() {
  if (!practice.submitted) {
    practice.resetQuiz()
    return
  }
  if (!confirm('清空本次作答记录并重新开始？已提交的批改结果仍保留在错题本/历史中。')) return
  practice.resetQuiz()
}

async function reviewQuestion(q, result) {
  const current = resultFor(q)
  if (!current?.attempt_id) return
  try {
    const data = await practice.reviewAttempt(current.attempt_id, result)
    practice.results[q.id] = { ...current, ...data }
    app.toast(result === 'correct' ? '已判为正确' : '已判为错误', 'success')
  } catch (e) {
    app.toast(`操作失败: ${e.message}`, 'error')
  }
}

async function refreshQuizzes() {
  try {
    await practice.loadQuizzes()
  } catch (e) {
    app.toast(`加载题集失败: ${e.message}`, 'error')
  }
}

async function pickQuiz(id) {
  try {
    await practice.selectQuiz(id)
  } catch (e) {
    app.toast(`加载题集失败: ${e.message}`, 'error')
  }
}

async function openMistakes() {
  practice.view = 'mistakes'
  try {
    await practice.loadMistakes(practice.mistakeStatus)
  } catch (e) {
    app.toast(`加载错题本失败: ${e.message}`, 'error')
  }
}

async function switchMistakeStatus(status) {
  try {
    await practice.loadMistakes(status)
  } catch (e) {
    app.toast(`加载错题本失败: ${e.message}`, 'error')
  }
}

// ── Mistake redo ─────────────────────────────────────────────────────
function toggleRedo(m) {
  const key = m.question_key
  redoOpen[key] = !redoOpen[key]
  if (redoOpen[key] && !redoAnswers[key]) redoAnswers[key] = []
}

function redoQuestion(m) {
  return m.question || {}
}
function redoSelected(m, index) {
  return (redoAnswers[m.question_key] || []).includes(index)
}
function redoChoose(m, index) {
  const key = m.question_key
  const q = redoQuestion(m)
  if (q.type === 'multi') {
    const list = [...(redoAnswers[key] || [])]
    const at = list.indexOf(index)
    if (at >= 0) list.splice(at, 1)
    else list.push(index)
    redoAnswers[key] = list.sort((a, b) => a - b)
  } else {
    redoAnswers[key] = [index]
  }
}
function redoTextValue(m) {
  return (redoAnswers[m.question_key] || [])[0] || ''
}
function redoSetText(m, text) {
  redoAnswers[m.question_key] = text ? [text] : []
}

async function submitRedo(m) {
  const key = m.question_key
  const answer = redoAnswers[key] || []
  if (!answer.some(value => String(value).trim() !== '')) {
    app.toast('先作答再提交', 'info')
    return
  }
  redoing[key] = true
  try {
    const data = await practice.redoMistake(key, answer)
    redoResults[key] = data
    const status = data.mistake?.status
    if (status === 'mastered') app.toast('连续答对，已标记为掌握', 'success')
    else if (data.status === 'correct') app.toast('回答正确，再答对一次即掌握', 'success')
    else if (data.status === 'pending') app.toast('未命中可接受答案，请确认', 'info')
    else app.toast('已记录本次作答', 'info')
  } catch (e) {
    app.toast(`重做失败: ${e.message}`, 'error')
  } finally {
    redoing[key] = false
  }
}

async function reviewRedo(m, result) {
  const key = m.question_key
  const current = redoResults[key]
  if (!current?.attempt_id) return
  try {
    const data = await practice.reviewAttempt(current.attempt_id, result)
    redoResults[key] = { ...current, ...data }
    app.toast(result === 'correct' ? '已判为正确' : '已判为错误', 'success')
  } catch (e) {
    app.toast(`操作失败: ${e.message}`, 'error')
  }
}

async function markMastered(m) {
  try {
    await practice.markMastered(m.question_key)
    app.toast('已标记掌握', 'success')
  } catch (e) {
    app.toast(`操作失败: ${e.message}`, 'error')
  }
}

async function removeMistake(m) {
  if (!confirm('从错题本移出？历史作答记录仍会保留。')) return
  try {
    await practice.removeMistake(m.question_key)
    app.toast('已移出错题本', 'info')
  } catch (e) {
    app.toast(`操作失败: ${e.message}`, 'error')
  }
}

onMounted(async () => {
  try {
    await practice.loadQuizzes()
    const wanted = String(route.query.quiz || '')
    if (wanted && practice.quizzes.some(item => item.id === wanted)) {
      await practice.selectQuiz(wanted)
    }
    await practice.loadMistakes('learning')
  } catch (e) {
    app.toast(`加载练习失败: ${e.message}`, 'error')
  }
})
</script>

<template>
  <div class="video-layout">
    <aside class="video-sidebar">
      <div class="video-sidebar-head">
        <h3>练习</h3>
        <button class="btn-sm" title="刷新题集列表" @click="refreshQuizzes">↻</button>
      </div>
      <button
        class="video-item"
        :class="{ active: practice.view === 'mistakes' }"
        @click="openMistakes"
      >
        <span class="video-item-icon">📕</span>
        <span class="video-item-main">
          <span class="video-item-name">错题本</span>
          <span class="video-item-meta">
            {{ practice.mistakeSummary.learning }} 待复习
            · {{ practice.mistakeSummary.mastered }} 已掌握
          </span>
        </span>
      </button>
      <div class="video-list">
        <button
          v-for="item in practice.quizzes"
          :key="item.id"
          class="video-item"
          :class="{ active: practice.view === 'practice' && item.id === practice.selectedId }"
          @click="pickQuiz(item.id)"
        >
          <span class="video-item-icon">🧠</span>
          <span class="video-item-main">
            <span class="video-item-name">{{ item.title }}</span>
            <span class="video-item-meta">
              {{ item.source }} · {{ item.question_count }} 题
            </span>
          </span>
        </button>
        <div v-if="!practice.quizzes.length" class="video-list-empty">
          还没有题集，先到「出题」生成一套
        </div>
      </div>
    </aside>

    <div class="video-main">
      <!-- ── 错题本 ─────────────────────────────────────────────── -->
      <div v-if="practice.view === 'mistakes'" class="video-detail doc-views">
        <header class="video-header">
          <div class="video-title-block">
            <h3>错题本</h3>
            <div class="video-meta">
              错题按题目内容归并，重新出题或删除题集都不会丢
            </div>
          </div>
          <div class="video-actions">
            <button
              class="btn-sm"
              :class="{ active: practice.mistakeStatus === 'learning' }"
              @click="switchMistakeStatus('learning')"
            >
              待复习 {{ practice.mistakeSummary.learning }}
            </button>
            <button
              class="btn-sm"
              :class="{ active: practice.mistakeStatus === 'mastered' }"
              @click="switchMistakeStatus('mastered')"
            >
              已掌握 {{ practice.mistakeSummary.mastered }}
            </button>
            <button
              class="btn-sm"
              :class="{ active: practice.mistakeStatus === 'all' }"
              @click="switchMistakeStatus('all')"
            >
              全部
            </button>
          </div>
        </header>

        <div v-if="practice.mistakes.length" class="quiz-list">
          <article
            v-for="m in practice.mistakes"
            :key="m.question_key"
            class="quiz-question"
          >
            <div class="quiz-q-head">
              <span class="quiz-badge">{{ typeLabel(m.question.type) }}</span>
              <span class="quiz-badge">{{ difficultyLabel(m.question.difficulty) }}</span>
              <span class="practice-stat">错 {{ m.wrong_count }} 次</span>
              <span class="practice-stat">连续答对 {{ m.correct_streak }}/2</span>
              <span v-if="m.question.check === 'suspect'" class="quiz-badge quiz-badge-warn">
                答案存疑
              </span>
              <span class="quiz-q-spacer" />
              <button class="btn-sm" @click="toggleRedo(m)">
                {{ redoOpen[m.question_key] ? '收起重做' : '重做' }}
              </button>
              <button
                v-if="m.status === 'learning'"
                class="btn-sm"
                @click="markMastered(m)"
              >
                标记掌握
              </button>
              <button class="btn-sm btn-danger" @click="removeMistake(m)">移出</button>
            </div>

            <p class="quiz-stem">{{ m.question.stem }}</p>

            <template v-if="redoOpen[m.question_key]">
              <div
                v-if="m.question.type !== 'fill' && m.question.type !== 'short'"
                class="practice-options"
              >
                <button
                  v-for="(opt, i) in m.question.options || []"
                  :key="i"
                  class="practice-option"
                  :class="{ selected: redoSelected(m, i) }"
                  @click="redoChoose(m, i)"
                >
                  <span class="quiz-opt-key">{{ letter(i) }}</span>
                  <span>{{ opt }}</span>
                </button>
              </div>
              <input
                v-else-if="m.question.type === 'fill'"
                class="note-input"
                :value="redoTextValue(m)"
                placeholder="输入答案"
                @input="redoSetText(m, $event.target.value)"
              />
              <textarea
                v-else
                class="note-requirements"
                rows="3"
                :value="redoTextValue(m)"
                placeholder="写下你的回答，提交后自评"
                @input="redoSetText(m, $event.target.value)"
              />

              <div class="note-form-actions">
                <button
                  class="btn-primary"
                  :disabled="redoing[m.question_key]"
                  @click="submitRedo(m)"
                >
                  {{ redoing[m.question_key] ? '批改中...' : '提交' }}
                </button>
              </div>

              <div
                v-if="redoResults[m.question_key]"
                class="practice-result"
                :class="redoResults[m.question_key].status"
              >
                <div class="practice-result-head">
                  <strong>{{ STATUS_LABEL[redoResults[m.question_key].status] }}</strong>
                  <span class="practice-actions">
                    <button
                      v-if="needsReview(redoResults[m.question_key])"
                      class="btn-sm"
                      @click="reviewRedo(m, 'correct')"
                    >判对</button>
                    <button
                      v-if="needsReview(redoResults[m.question_key])"
                      class="btn-sm btn-danger"
                      @click="reviewRedo(m, 'wrong')"
                    >判错</button>
                  </span>
                </div>
                <div><strong>正确答案：</strong>{{ answerText(m.question) }}</div>
                <div v-if="m.question.explanation">
                  <strong>解析：</strong>{{ m.question.explanation }}
                </div>
              </div>
            </template>

            <details v-else class="practice-reveal">
              <summary>看答案与解析</summary>
              <div><strong>答案：</strong>{{ answerText(m.question) }}</div>
              <div v-if="m.question.explanation">
                <strong>解析：</strong>{{ m.question.explanation }}
              </div>
              <div><strong>出处：</strong>{{ anchorText(m.question) }}</div>
              <div v-if="m.question.check === 'suspect'">
                <strong>模型复核：</strong>{{ verifyTitle(m.question) }}
              </div>
            </details>

            <div class="quiz-q-foot">
              <span class="quiz-anchor">
                {{ m.source }} · 最近 {{ shortDate(m.last_seen_at) }}
              </span>
            </div>
          </article>
        </div>

        <div v-else class="video-placeholder">
          {{ practice.mistakeStatus === 'learning'
            ? '待复习的错题是空的。去「作答」做一套题，答错的会自动进来。'
            : '这里还没有已掌握的错题。' }}
        </div>
      </div>

      <!-- ── 作答 ───────────────────────────────────────────────── -->
      <div v-else-if="practice.activeQuiz" class="video-detail doc-views">
        <header class="video-header">
          <div class="video-title-block">
            <h3>{{ practice.activeQuiz.title }}</h3>
            <div class="video-meta">
              {{ practice.activeQuiz.source }} ·
              {{ practice.questions.length }} 题 ·
              已作答 {{ practice.answeredCount }} / {{ practice.questions.length }}
            </div>
          </div>
          <div class="video-actions">
            <button class="btn-primary" :disabled="practice.submitting" @click="submitAll">
              {{ practice.submitted ? '重新批改' : '提交并批改' }}
            </button>
            <button v-if="practice.submitted" class="btn-sm" @click="resetQuiz">重做本套</button>
          </div>
        </header>

        <div v-if="resultChips.length" class="practice-summary">
          <span
            v-for="chip in resultChips"
            :key="chip.status"
            class="practice-stat"
          >
            {{ chip.label }} {{ chip.count }}
          </span>
          <span class="video-hint">
            待确认的填空/简答可点「判对 / 判错」；答错的题目会自动进入错题本
          </span>
        </div>

        <div v-if="practice.questions.length" class="quiz-list">
          <article
            v-for="(q, idx) in practice.questions"
            :key="q.id"
            class="quiz-question"
          >
            <div class="quiz-q-head">
              <span class="quiz-q-index">第 {{ idx + 1 }} 题</span>
              <span class="quiz-badge">{{ typeLabel(q.type) }}</span>
              <span class="quiz-badge">{{ difficultyLabel(q.difficulty) }}</span>
              <span v-if="q.type === 'multi'" class="quiz-badge">可多选</span>
              <span
                v-if="q.check === 'suspect'"
                class="quiz-badge quiz-badge-warn"
                :title="verifyTitle(q)"
              >
                答案存疑
              </span>
              <span class="quiz-q-spacer" />
              <span v-if="resultFor(q)" class="practice-stat">
                {{ STATUS_SHORT[resultFor(q).status] || resultFor(q).status }}
              </span>
            </div>

            <p class="quiz-stem">{{ q.stem }}</p>

            <div
              v-if="q.type !== 'fill' && q.type !== 'short'"
              class="practice-options"
            >
              <button
                v-for="(opt, i) in q.options || []"
                :key="i"
                class="practice-option"
                :class="{ selected: isChosen(q, i) }"
                :disabled="locked(q)"
                @click="choose(q, i)"
              >
                <span class="quiz-opt-key">{{ letter(i) }}</span>
                <span>{{ opt }}</span>
              </button>
            </div>
            <input
              v-else-if="q.type === 'fill'"
              class="note-input"
              :value="practice.textFor(q.id)"
              :disabled="locked(q)"
              placeholder="输入答案"
              @input="practice.setText(q.id, $event.target.value)"
            />
            <textarea
              v-else
              class="note-requirements"
              rows="3"
              :value="practice.textFor(q.id)"
              :disabled="locked(q)"
              placeholder="写下你的回答，提交后自评"
              @input="practice.setText(q.id, $event.target.value)"
            />

            <div
              v-if="resultFor(q)"
              class="practice-result"
              :class="resultFor(q).status"
            >
              <div class="practice-result-head">
                <strong>{{ STATUS_LABEL[resultFor(q).status] }}</strong>
                <span class="practice-actions">
                  <button
                    v-if="needsReview(resultFor(q))"
                    class="btn-sm"
                    @click="reviewQuestion(q, 'correct')"
                  >判对</button>
                  <button
                    v-if="needsReview(resultFor(q))"
                    class="btn-sm btn-danger"
                    @click="reviewQuestion(q, 'wrong')"
                  >判错</button>
                </span>
              </div>
              <div><strong>正确答案：</strong>{{ answerText(q) }}</div>
              <div v-if="q.explanation"><strong>解析：</strong>{{ q.explanation }}</div>
              <div v-if="q.knowledge_point" class="quiz-kp">
                知识点：{{ q.knowledge_point }}
              </div>
              <div v-if="q.type === 'multi' && resultFor(q).detail?.missing?.length" class="practice-diff">
                少选：{{ resultFor(q).detail.missing.map(i => letter(i)).join('、') }}
              </div>
              <div v-if="q.type === 'multi' && resultFor(q).detail?.extra?.length" class="practice-diff">
                错选：{{ resultFor(q).detail.extra.map(i => letter(i)).join('、') }}
              </div>
              <div v-if="resultFor(q).detail?.message" class="practice-diff">
                {{ resultFor(q).detail.message }}
              </div>
              <div v-if="q.check === 'suspect'" class="quiz-check-detail">
                <strong>模型复核：</strong>{{ verifyChoice(q) }}
                <template v-if="q.check_detail?.confident === false">（对原文把握不大）</template>
                <template v-if="q.check_detail?.basis"> · 依据：{{ q.check_detail.basis }}</template>
              </div>
            </div>

            <div class="quiz-q-foot">
              <span class="quiz-anchor">{{ anchorText(q) }}</span>
            </div>
          </article>
        </div>

        <div v-else class="video-placeholder">这套题还没有题目，先去「出题」补充。</div>
      </div>

      <div v-else class="docs-empty">
        <div class="empty-icon">✍️</div>
        <p>先在「出题」生成一套题，再回来作答</p>
      </div>
    </div>
  </div>
</template>
