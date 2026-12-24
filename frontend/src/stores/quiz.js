import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { get, del, patch, post } from '@/composables/useAPI'
import { streamSSE } from '@/composables/useSSE'

// Quizzes are standalone records with a `source` document. The document list
// and the quiz list are fetched separately; the UI joins them by source.
export const useQuizStore = defineStore('quiz', () => {
  const docs = ref([])
  const allQuizzes = ref([])
  const activeDoc = ref(null)
  const activeQuiz = ref(null)
  const questions = ref([])
  const generating = ref(false)
  const progressText = ref('')
  const updatedAt = ref('')
  // Set while a generation request is in flight so the UI can abort it.
  let controller = null

  const docQuizzes = computed(() => {
    if (!activeDoc.value) return []
    return allQuizzes.value.filter(q => q.source === activeDoc.value.filename)
  })

  function quizCount(filename) {
    return allQuizzes.value.filter(q => q.source === filename).length
  }

  async function loadData() {
    try {
      const [docData, quizData] = await Promise.all([get('/quizzes/documents'), get('/quizzes')])
      docs.value = docData.documents || []
      allQuizzes.value = quizData.quizzes || []
      if (activeDoc.value) {
        const fresh = docs.value.find(d => d.filename === activeDoc.value.filename)
        if (fresh) activeDoc.value = fresh
      }
    } catch (e) {
      console.error('Failed to load quizzes', e)
    }
  }

  function resetActiveQuiz() {
    activeQuiz.value = null
    questions.value = []
    updatedAt.value = ''
    progressText.value = ''
  }

  async function selectDoc(filename) {
    activeDoc.value = docs.value.find(d => d.filename === filename) || { filename, chapters: [] }
    resetActiveQuiz()
    const first = docQuizzes.value[0]
    if (first) await selectQuiz(first.id)
  }

  async function selectQuiz(id) {
    if (generating.value) return
    try {
      const quiz = await get(`/quizzes/${id}`)
      activeQuiz.value = quiz
      questions.value = quiz.questions || []
      updatedAt.value = quiz.updated_at || ''
      progressText.value = ''
    } catch (e) {
      console.error('Failed to load quiz', e)
    }
  }

  function clear() {
    activeDoc.value = null
    resetActiveQuiz()
  }

  function upsertQuestion(question) {
    const index = questions.value.findIndex(q => q.id === question.id)
    if (index >= 0) questions.value.splice(index, 1, question)
    else questions.value.push(question)
  }

  function cancel() {
    if (!generating.value || !controller) return false
    controller.abort()
    return true
  }

  async function stream(url, body, onEvent, { clearQuestions = true } = {}) {
    if (generating.value) return false
    generating.value = true
    progressText.value = '正在准备...'
    if (clearQuestions) questions.value = []
    const local = new AbortController()
    controller = local

    try {
      await streamSSE(url, body, (evt) => {
        if (evt.type === 'progress') {
          progressText.value = evt.text || ''
        } else if (evt.type === 'question') {
          upsertQuestion(evt.question)
        } else if (evt.type === 'error') {
          progressText.value = evt.msg
        } else if (evt.type === 'complete') {
          if (evt.quiz) {
            activeQuiz.value = evt.quiz
            questions.value = evt.quiz.questions || []
            updatedAt.value = evt.quiz.updated_at || ''
          }
        }
        if (onEvent) onEvent(evt)
      }, { signal: local.signal })
      return true
    } catch (e) {
      if (e.name === 'AbortError') {
        // Show the last saved set again instead of a half-generated one.
        questions.value = activeQuiz.value?.questions || []
        return false
      }
      throw e
    } finally {
      generating.value = false
      progressText.value = ''
      if (controller === local) controller = null
    }
  }

  async function generate({
    title = '', requirements = '', chapters = [], count = 10,
    types = ['single', 'judge', 'fill'], difficulty = 'mixed',
  } = {}, onEvent) {
    const source = activeDoc.value?.filename
    if (!source) return false
    activeQuiz.value = null
    const ok = await stream(
      '/api/quizzes',
      { source, title, requirements, chapters, count, types, difficulty },
      onEvent,
    )
    await loadData()
    return ok
  }

  async function regenerate(onEvent) {
    const id = activeQuiz.value?.id
    if (!id) return false
    // force: regenerating a quiz is an explicit request for new questions.
    const ok = await stream(`/api/quizzes/${id}/regenerate`, { force: true }, onEvent)
    await loadData()
    return ok
  }

  async function regenerateQuestion(questionId, onEvent) {
    const id = activeQuiz.value?.id
    if (!id) return false
    const ok = await stream(
      `/api/quizzes/${id}/questions/${questionId}/regenerate`,
      {},
      onEvent,
      { clearQuestions: false },
    )
    await loadData()
    return ok
  }

  async function renameQuiz(payload) {
    const id = activeQuiz.value?.id
    if (!id) return null
    const record = await patch(`/quizzes/${id}`, payload)
    activeQuiz.value = record
    updatedAt.value = record.updated_at || ''
    await loadData()
    return record
  }

  async function editQuestion(questionId, payload) {
    const id = activeQuiz.value?.id
    if (!id) return null
    const record = await patch(`/quizzes/${id}/questions/${questionId}`, payload)
    activeQuiz.value = record
    questions.value = record.questions || []
    await loadData()
    return record
  }

  // Hand-written questions are stored with chapter "手动添加" and are not
  // model-verified (check=skipped), so the backend never pretends otherwise.
  async function addQuestion(payload) {
    const id = activeQuiz.value?.id
    if (!id) return null
    const data = await post(`/quizzes/${id}/questions`, payload)
    activeQuiz.value = data.quiz
    questions.value = data.quiz?.questions || []
    await loadData()
    return data.question
  }

  async function removeQuestion(questionId) {
    const id = activeQuiz.value?.id
    if (!id) return
    const record = await del(`/quizzes/${id}/questions/${questionId}`)
    activeQuiz.value = record
    questions.value = record.questions || []
    await loadData()
  }

  async function removeQuiz(id) {
    await del(`/quizzes/${id}`)
    allQuizzes.value = allQuizzes.value.filter(q => q.id !== id)
    if (activeQuiz.value?.id === id) {
      resetActiveQuiz()
      const next = docQuizzes.value[0]
      if (next) await selectQuiz(next.id)
    }
  }

  return {
    docs, allQuizzes, activeDoc, activeQuiz, questions, generating, progressText, updatedAt,
    docQuizzes, quizCount, loadData, selectDoc, selectQuiz, clear,
    generate, regenerate, regenerateQuestion, renameQuiz,
    editQuestion, addQuestion, removeQuestion, removeQuiz, cancel,
  }
})
