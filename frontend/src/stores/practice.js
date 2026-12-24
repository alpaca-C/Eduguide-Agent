import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { del, get, post } from '@/composables/useAPI'

// S2 practice: grade a quiz and review the mistake book.
// Grading itself happens on the server (deterministic, no model calls).
export const usePracticeStore = defineStore('practice', () => {
  const quizzes = ref([])
  const activeQuiz = ref(null)
  const selectedId = ref('')
  const answers = ref({})       // question_id -> answer array
  const results = ref({})       // question_id -> verdict payload
  const startedAt = ref({})     // question_id -> ms timestamp
  const submitting = ref(false)
  const summary = ref({})

  const view = ref('practice')  // practice | mistakes
  const mistakes = ref([])
  const mistakeSummary = ref({ learning: 0, mastered: 0, total: 0 })
  const mistakeStatus = ref('learning')

  const questions = computed(() => activeQuiz.value?.questions || [])
  const answeredCount = computed(
    () => questions.value.filter(q => hasAnswer(q.id)).length,
  )
  const submitted = computed(() => Object.keys(results.value).length > 0)

  async function loadQuizzes() {
    const data = await get('/quizzes')
    quizzes.value = data.quizzes || []
    if (selectedId.value) {
      if (activeQuiz.value?.id === selectedId.value) return
      await selectQuiz(selectedId.value)
    } else if (quizzes.value.length) {
      await selectQuiz(quizzes.value[0].id)
    }
  }

  async function selectQuiz(id) {
    if (!id) return
    selectedId.value = id
    const quiz = await get(`/quizzes/${id}`)
    activeQuiz.value = quiz
    answers.value = {}
    results.value = {}
    startedAt.value = {}
    summary.value = {}
    view.value = 'practice'
  }

  function hasAnswer(qid) {
    const value = answers.value[qid]
    return Array.isArray(value) && value.some(item => String(item).trim() !== '')
  }

  function answerFor(qid) {
    return answers.value[qid] || []
  }

  function isSelected(qid, index) {
    return answerFor(qid).includes(index)
  }

  function touch(qid) {
    if (!startedAt.value[qid]) startedAt.value[qid] = Date.now()
  }

  function selectSingle(qid, index) {
    answers.value[qid] = [index]
    touch(qid)
  }

  function toggleMulti(qid, index) {
    const list = [...answerFor(qid)]
    const at = list.indexOf(index)
    if (at >= 0) list.splice(at, 1)
    else list.push(index)
    answers.value[qid] = list.sort((a, b) => a - b)
    touch(qid)
  }

  function setText(qid, text) {
    answers.value[qid] = text ? [text] : []
    touch(qid)
  }

  function textFor(qid) {
    return answerFor(qid)[0] || ''
  }

  function resetQuiz() {
    answers.value = {}
    results.value = {}
    startedAt.value = {}
    summary.value = {}
  }

  async function submit() {
    if (!activeQuiz.value || submitting.value) return null
    submitting.value = true
    try {
      const now = Date.now()
      const payload = {
        quiz_id: activeQuiz.value.id,
        answers: questions.value.map(q => ({
          question_id: q.id,
          answer: answerFor(q.id),
          duration_ms: startedAt.value[q.id]
            ? Math.max(0, now - startedAt.value[q.id])
            : 0,
        })),
      }
      const data = await post('/practice/attempts', payload)
      const map = {}
      for (const item of data.results || []) {
        if (item.question_id && !item.error) map[item.question_id] = item
      }
      results.value = map
      summary.value = data.summary || {}
      await loadMistakes()
      return data.summary || {}
    } finally {
      submitting.value = false
    }
  }

  async function reviewAttempt(attemptId, result) {
    const data = await post(`/practice/attempts/${attemptId}/review`, { result })
    await loadMistakes()
    return data
  }

  async function loadMistakes(status = mistakeStatus.value) {
    mistakeStatus.value = status
    const data = await get(`/practice/mistakes?status=${status}`)
    mistakes.value = data.mistakes || []
    mistakeSummary.value = data.summary || { learning: 0, mastered: 0, total: 0 }
  }

  async function markMastered(questionKey) {
    const data = await post(`/practice/mistakes/${questionKey}/review`, { result: 'correct' })
    await loadMistakes()
    return data
  }

  async function removeMistake(questionKey) {
    await del(`/practice/mistakes/${questionKey}`)
    await loadMistakes()
  }

  async function redoMistake(questionKey, answer) {
    const started = Date.now()
    const data = await post(`/practice/mistakes/${questionKey}/redo`, {
      answer,
      duration_ms: Math.max(0, Date.now() - started),
    })
    await loadMistakes()
    return data
  }

  return {
    quizzes, activeQuiz, selectedId, answers, results, submitting, summary,
    view, mistakes, mistakeSummary, mistakeStatus,
    questions, answeredCount, submitted,
    loadQuizzes, selectQuiz, hasAnswer, answerFor, isSelected,
    selectSingle, toggleMulti, setText, textFor,
    resetQuiz, submit, reviewAttempt, loadMistakes,
    markMastered, removeMistake, redoMistake,
  }
})
