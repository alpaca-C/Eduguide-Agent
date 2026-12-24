import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { get, post, del } from '@/composables/useAPI'
import { readSSE } from '@/composables/useSSE'

export const useVideosStore = defineStore('videos', () => {
  const jobs = ref([])
  const activeId = ref(null)
  const activeJob = ref(null)
  const uploading = ref(false)
  const uploadPercent = ref(0)
  const loadingDetail = ref(false)

  const isTranscribing = computed(() => activeJob.value?.status === 'transcribing')
  const hasTranscript = computed(() => (activeJob.value?.segments || []).length > 0)

  async function loadJobs() {
    try {
      const data = await get('/videos')
      jobs.value = data.videos || []
    } catch (e) {
      console.error('Failed to load videos', e)
    }
  }

  async function selectJob(id) {
    activeId.value = id
    loadingDetail.value = true
    try {
      activeJob.value = await get(`/videos/${encodeURIComponent(id)}`)
    } catch (e) {
      console.error('Failed to load video', e)
      activeJob.value = null
    } finally {
      loadingDetail.value = false
    }
  }

  function clearSelection() {
    activeId.value = null
    activeJob.value = null
  }

  function uploadFile(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', '/api/videos/upload')
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          uploadPercent.value = Math.round((e.loaded / e.total) * 100)
          if (onProgress) onProgress(uploadPercent.value)
        }
      }
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try { resolve(JSON.parse(xhr.responseText)) }
          catch { reject(new Error('响应解析失败')) }
        } else {
          let msg = `HTTP ${xhr.status}`
          try { msg = JSON.parse(xhr.responseText).detail || msg } catch { /* keep */ }
          reject(new Error(msg))
        }
      }
      xhr.onerror = () => reject(new Error('网络错误'))
      const form = new FormData()
      form.append('file', file)
      xhr.send(form)
    })
  }

  async function importBilibili(url, page) {
    const job = await post('/bilibili/import', { url, page: page || null })
    jobs.value = [job, ...jobs.value.filter(j => j.id !== job.id)]
    return job
  }

  async function switchPage(jobId, page) {
    const job = await post(`/bilibili/videos/${encodeURIComponent(jobId)}/page`, { page })
    const index = jobs.value.findIndex(j => j.id === jobId)
    if (index !== -1) jobs.value[index] = { ...jobs.value[index], ...job, segments: undefined }
    activeJob.value = { ...job, media_url: '' }
    return job
  }

  async function transcribe(jobId, onEvent) {
    const res = await fetch(`/api/videos/${encodeURIComponent(jobId)}/transcribe`, {
      method: 'POST',
      credentials: 'include',
    })
    if (!res.ok) {
      let msg = `HTTP ${res.status}`
      try { msg = (await res.json()).detail || msg } catch { /* keep */ }
      throw new Error(msg)
    }
    await readSSE(res, onEvent)
  }

  async function generateNotes(jobId, onEvent) {
    const res = await fetch(`/api/videos/${encodeURIComponent(jobId)}/notes`, {
      method: 'POST',
      credentials: 'include',
    })
    if (!res.ok) {
      let msg = `HTTP ${res.status}`
      try { msg = (await res.json()).detail || msg } catch { /* keep */ }
      throw new Error(msg)
    }
    await readSSE(res, onEvent)
  }

  async function removeJob(id) {
    await del(`/videos/${encodeURIComponent(id)}`)
    jobs.value = jobs.value.filter(j => j.id !== id)
    if (activeId.value === id) clearSelection()
  }

  return {
    jobs, activeId, activeJob, uploading, uploadPercent, loadingDetail,
    isTranscribing, hasTranscript,
    loadJobs, selectJob, clearSelection, uploadFile, transcribe, generateNotes, removeJob,
    importBilibili, switchPage,
  }
})
