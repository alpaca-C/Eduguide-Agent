<script setup>
import { renderMarkdown, escapeHtml } from '@/composables/useMarkdown'
import { computed, ref } from 'vue'
import ImageLightbox from '@/components/ImageLightbox.vue'

const props = defineProps({
  role: { type: String, required: true },
  content: { type: String, required: true },
  streaming: { type: Boolean, default: false },
  images: { type: Array, default: () => [] },
  attachments: { type: Array, default: () => [] },
  // Books the retrieval layer actually searched (from the SSE done event).
  books: { type: Array, default: () => [] },
})

const html = computed(() => {
  if (props.role === 'assistant' && !props.streaming) {
    return renderMarkdown(props.content)
  }
  return escapeHtml(props.content)
})

const lightboxOpen = ref(false)
const lightboxIndex = ref(0)

function openLightbox(i) {
  lightboxIndex.value = i
  lightboxOpen.value = true
}
</script>

<template>
  <div class="message" :class="role">
    <div class="msg-content" v-html="html" />
    <div v-if="attachments.length" class="msg-attachments">
      <span v-for="(name, i) in attachments" :key="i" class="msg-attachment">📎 {{ name }}</span>
    </div>
    <div v-if="role === 'assistant' && books.length" class="msg-books">
      本次检索范围：{{ books.join('、') }}
    </div>
    <div v-if="role === 'assistant' && images.length" class="msg-images">
      <figure
        v-for="(img, i) in images"
        :key="i"
        class="msg-image"
        role="button"
        tabindex="0"
        :aria-label="`查看${img.caption || '教材图片'}${img.page ? `，第${img.page}页` : ''}`"
        @click="openLightbox(i)"
        @keydown.enter.prevent="openLightbox(i)"
        @keydown.space.prevent="openLightbox(i)"
      >
        <img :src="img.url" :alt="img.caption || `教材第${img.page}页`" loading="lazy" />
        <figcaption>
          {{ img.caption || '教材页面' }}
          <span v-if="img.page">· 第 {{ img.page }} 页</span>
        </figcaption>
      </figure>
    </div>

    <ImageLightbox
      :open="lightboxOpen"
      :images="images"
      :start-index="lightboxIndex"
      @close="lightboxOpen = false"
    />
  </div>
</template>

<style scoped>
.msg-attachments {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}
.msg-attachment {
  padding: 2px 8px;
  border: 1px solid var(--border-color, #d0d5dd);
  border-radius: 999px;
  background: rgba(0, 0, 0, 0.03);
  font-size: 11px;
  color: var(--text-muted, #6b7280);
}
.msg-books {
  margin-top: 6px;
  font-size: 11px;
  color: var(--text-muted, #6b7280);
}
.msg-images {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 10px;
}
.msg-image {
  margin: 0;
  max-width: 260px;
  border: 1px solid var(--border-color, #e5e7eb);
  border-radius: 8px;
  overflow: hidden;
  background: #fff;
  cursor: zoom-in;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.msg-image:hover,
.msg-image:focus-visible {
  border-color: var(--primary, #6c5ce7);
  box-shadow: 0 0 0 2px rgba(108, 92, 231, 0.25);
  outline: none;
}
.msg-image img {
  display: block;
  width: 100%;
  height: auto;
  max-height: 260px;
  object-fit: contain;
  transition: opacity 0.2s ease;
}
.msg-image:hover img {
  opacity: 0.92;
}
.msg-image figcaption {
  padding: 5px 8px;
  font-size: 11px;
  color: var(--text-muted, #6b7280);
  border-top: 1px solid var(--border-color, #e5e7eb);
}
</style>
