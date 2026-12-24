import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { get, del, patch } from '@/composables/useAPI'
import { streamSSE } from '@/composables/useSSE'

// Notes are standalone records: each one carries a `source` (the document it
// was made from) and the user's `requirements`. The document list and the
// note list are fetched separately; the UI joins them by source.
export const useNotesStore = defineStore('notes', () => {
  const docs = ref([])
  const allNotes = ref([])
  const activeDoc = ref(null)
  const activeNote = ref(null)
  const notesText = ref('')
  const generating = ref(false)
  const progressText = ref('')
  const updatedAt = ref('')
  // Set while a generation request is in flight so the UI can abort it.
  let controller = null

  const docNotes = computed(() => {
    if (!activeDoc.value) return []
    return allNotes.value.filter(n => n.source === activeDoc.value.filename)
  })

  function notesCount(filename) {
    return allNotes.value.filter(n => n.source === filename).length
  }

  async function loadDocs() {
    try {
      const [docData, noteData] = await Promise.all([get('/notes/documents'), get('/notes')])
      docs.value = docData.documents || []
      allNotes.value = noteData.notes || []
    } catch (e) {
      console.error('Failed to load notes list', e)
    }
  }

  function resetActiveNote() {
    activeNote.value = null
    notesText.value = ''
    updatedAt.value = ''
    progressText.value = ''
  }

  async function selectDoc(filename) {
    activeDoc.value = docs.value.find(d => d.filename === filename) || { filename, chapters: [] }
    resetActiveNote()
    const first = docNotes.value[0]
    if (first) await selectNote(first.id)
  }

  async function selectNote(id) {
    if (generating.value) return
    try {
      const note = await get(`/notes/${id}`)
      activeNote.value = note
      notesText.value = note.notes || ''
      updatedAt.value = note.updated_at || ''
      progressText.value = ''
    } catch (e) {
      console.error('Failed to load note', e)
    }
  }

  function clear() {
    activeDoc.value = null
    resetActiveNote()
  }

  function cancel() {
    if (!generating.value || !controller) return false
    controller.abort()
    return true
  }

  // All three streaming actions share the same event handling: progress text,
  // batched deltas (Markdown re-renders are expensive), and one complete.
  async function stream(url, body, onEvent) {
    if (generating.value) return false
    generating.value = true
    notesText.value = ''
    progressText.value = '正在准备...'
    const local = new AbortController()
    controller = local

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
      await streamSSE(url, body, (evt) => {
        if (evt.type === 'progress') {
          progressText.value = evt.text || ''
        } else if (evt.type === 'delta') {
          push(evt.text)
        } else if (evt.type === 'reset') {
          // The draft was too long and is being replaced by a compressed one.
          flush()
          notesText.value = ''
        } else if (evt.type === 'error') {
          progressText.value = evt.msg
        } else if (evt.type === 'complete') {
          flush()
          notesText.value = evt.notes
          if (evt.meta) {
            activeNote.value = evt.meta
            updatedAt.value = evt.meta.updated_at || ''
          }
        }
        if (onEvent) onEvent(evt)
      }, { signal: local.signal })
      flush()
      return true
    } catch (e) {
      if (e.name === 'AbortError') {
        // Discard the partial draft and show the last saved version again.
        flush()
        notesText.value = activeNote.value?.notes || ''
        return false
      }
      throw e
    } finally {
      flush()
      generating.value = false
      progressText.value = ''
      if (controller === local) controller = null
    }
  }

  async function generate({
    title = '', requirements = '', chapters = [], target_chars = 0,
  } = {}, onEvent) {
    const source = activeDoc.value?.filename
    if (!source) return false
    const ok = await stream(
      '/api/notes',
      { source, title, requirements, chapters, target_chars },
      onEvent,
    )
    await loadDocs()
    return ok
  }

  async function regenerate(requirements = undefined, onEvent) {
    const id = activeNote.value?.id
    if (!id) return false
    // force: like the quiz page, "重新生成" is an explicit request for a new
    // draft, so the digest cache (which may now point at an edited body) must
    // not short-circuit it. Chapter summaries are still reused.
    const ok = await stream(`/api/notes/${id}/regenerate`, { requirements, force: true }, onEvent)
    await loadDocs()
    return ok
  }

  async function refine(instruction, onEvent) {
    const id = activeNote.value?.id
    const text = (instruction || '').trim()
    if (!id || !text) return false
    const ok = await stream(`/api/notes/${id}/refine`, { instruction: text }, onEvent)
    await loadDocs()
    return ok
  }

  // Hand edit: the generated Markdown is replaced in place; the digest is kept
  // so "重新生成" still recognises the same generated version.
  async function editNote(payload) {
    const id = activeNote.value?.id
    if (!id) return null
    const record = await patch(`/notes/${id}`, payload)
    activeNote.value = record
    notesText.value = record.notes || ''
    updatedAt.value = record.updated_at || ''
    await loadDocs()
    return record
  }

  async function removeNote(id) {
    await del(`/notes/${id}`)
    allNotes.value = allNotes.value.filter(n => n.id !== id)
    if (activeNote.value?.id === id) {
      resetActiveNote()
      const next = docNotes.value[0]
      if (next) await selectNote(next.id)
    }
  }

  return {
    docs, allNotes, activeDoc, activeNote, notesText, generating, progressText, updatedAt,
    docNotes, notesCount, loadDocs, selectDoc, selectNote, clear,
    generate, regenerate, refine, editNote, removeNote, cancel,
  }
})
