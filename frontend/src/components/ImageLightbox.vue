<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'

const props = defineProps({
  images: { type: Array, default: () => [] },
  open: { type: Boolean, default: false },
  startIndex: { type: Number, default: 0 },
})

const emit = defineEmits(['close'])

const MIN_SCALE = 0.5
const MAX_SCALE = 6

const index = ref(0)
const scale = ref(1)
const offsetX = ref(0)
const offsetY = ref(0)
const dragging = ref(false)

let dragStartX = 0
let dragStartY = 0
let dragOriginX = 0
let dragOriginY = 0

const current = computed(() => props.images[index.value] || {})

function clampIndex(i) {
  if (!props.images.length) return 0
  return Math.min(Math.max(i, 0), props.images.length - 1)
}

function resetView() {
  scale.value = 1
  offsetX.value = 0
  offsetY.value = 0
}

function zoom(delta) {
  const next = Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale.value + delta))
  scale.value = Number(next.toFixed(2))
  if (scale.value <= 1) {
    offsetX.value = 0
    offsetY.value = 0
  }
}

function onWheel(event) {
  zoom(event.deltaY < 0 ? 0.25 : -0.25)
}

function step(delta) {
  index.value = clampIndex(index.value + delta)
  resetView()
}

function onPointerDown(event) {
  if (scale.value <= 1) return
  dragging.value = true
  dragStartX = event.clientX
  dragStartY = event.clientY
  dragOriginX = offsetX.value
  dragOriginY = offsetY.value
  event.currentTarget.setPointerCapture?.(event.pointerId)
}

function onPointerMove(event) {
  if (!dragging.value) return
  offsetX.value = dragOriginX + event.clientX - dragStartX
  offsetY.value = dragOriginY + event.clientY - dragStartY
}

function onPointerUp(event) {
  dragging.value = false
  event.currentTarget.releasePointerCapture?.(event.pointerId)
}

function onDoubleClick() {
  if (scale.value > 1) {
    resetView()
  } else {
    scale.value = 2
  }
}

function onKeydown(event) {
  if (!props.open) return
  if (event.key === 'Escape') emit('close')
  else if (event.key === '+' || event.key === '=') zoom(0.25)
  else if (event.key === '-') zoom(-0.25)
  else if (event.key === '0') resetView()
  else if (event.key === 'ArrowLeft' && props.images.length > 1) step(-1)
  else if (event.key === 'ArrowRight' && props.images.length > 1) step(1)
}

watch(
  () => props.open,
  (open) => {
    if (open) {
      index.value = clampIndex(props.startIndex)
      resetView()
      window.addEventListener('keydown', onKeydown)
    } else {
      window.removeEventListener('keydown', onKeydown)
      dragging.value = false
    }
  },
  { immediate: true },
)

onBeforeUnmount(() => window.removeEventListener('keydown', onKeydown))
</script>

<template>
  <Teleport to="body">
    <div
      v-if="open && current.url"
      class="lightbox"
      role="dialog"
      aria-modal="true"
      aria-label="教材图片预览"
      @click.self="emit('close')"
      @wheel.prevent="onWheel"
    >
      <div class="lb-toolbar" @click.stop>
        <button type="button" title="缩小 (-)" @click="zoom(-0.25)">−</button>
        <span class="lb-scale">{{ Math.round(scale * 100) }}%</span>
        <button type="button" title="放大 (+)" @click="zoom(0.25)">＋</button>
        <button type="button" title="重置 (0)" @click="resetView">重置</button>
        <button type="button" class="lb-close" title="关闭 (Esc)" @click="emit('close')">✕</button>
      </div>

      <button
        v-if="images.length > 1"
        type="button"
        class="lb-nav prev"
        title="上一张"
        @click.stop="step(-1)"
      >‹</button>

      <div class="lb-stage" @click.self="emit('close')">
        <img
          :src="current.url"
          :alt="current.caption || `教材第${current.page}页`"
          :class="{ dragging }"
          :style="{ transform: `translate(${offsetX}px, ${offsetY}px) scale(${scale})` }"
          draggable="false"
          @click.stop
          @dblclick.stop="onDoubleClick"
          @pointerdown.prevent="onPointerDown"
          @pointermove="onPointerMove"
          @pointerup="onPointerUp"
          @pointercancel="onPointerUp"
        />
      </div>

      <button
        v-if="images.length > 1"
        type="button"
        class="lb-nav next"
        title="下一张"
        @click.stop="step(1)"
      >›</button>

      <div class="lb-caption" @click.stop>
        {{ current.caption || '教材页面' }}
        <span v-if="current.page">· 第 {{ current.page }} 页</span>
        <span v-if="images.length > 1" class="lb-count">（{{ index + 1 }} / {{ images.length }}）</span>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 4000;
  background: rgba(0, 0, 0, 0.88);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  user-select: none;
}
.lb-stage {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}
.lb-stage img {
  max-width: 88vw;
  max-height: 82vh;
  object-fit: contain;
  cursor: zoom-in;
  transition: transform 0.12s ease;
  will-change: transform;
  touch-action: none;
}
.lb-stage img.dragging {
  cursor: grabbing;
  transition: none;
}
.lb-toolbar {
  position: absolute;
  top: 14px;
  right: 16px;
  z-index: 2;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px;
  border-radius: var(--radius-sm, 6px);
  background: rgba(20, 22, 32, 0.85);
  border: 1px solid rgba(255, 255, 255, 0.14);
  backdrop-filter: blur(6px);
}
.lb-toolbar button {
  min-width: 32px;
  height: 30px;
  padding: 0 8px;
  border: none;
  border-radius: 4px;
  background: transparent;
  color: #e1e4ed;
  font-size: 15px;
  line-height: 1;
  cursor: pointer;
  font-family: inherit;
}
.lb-toolbar button:hover {
  background: rgba(255, 255, 255, 0.14);
}
.lb-toolbar .lb-close {
  color: #ff8b8b;
  font-size: 14px;
}
.lb-scale {
  min-width: 44px;
  text-align: center;
  color: #b9bdcc;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.lb-nav {
  position: absolute;
  top: 50%;
  transform: translateY(-50%);
  z-index: 2;
  width: 44px;
  height: 64px;
  border: none;
  border-radius: 8px;
  background: rgba(20, 22, 32, 0.7);
  color: #e1e4ed;
  font-size: 32px;
  line-height: 1;
  cursor: pointer;
}
.lb-nav:hover {
  background: rgba(20, 22, 32, 0.95);
}
.lb-nav.prev {
  left: 16px;
}
.lb-nav.next {
  right: 16px;
}
.lb-caption {
  position: absolute;
  bottom: 14px;
  left: 50%;
  transform: translateX(-50%);
  max-width: 80vw;
  padding: 6px 12px;
  border-radius: 6px;
  background: rgba(20, 22, 32, 0.78);
  color: #c9cddb;
  font-size: 12px;
  text-align: center;
}
.lb-count {
  color: #8b8fa3;
  margin-left: 4px;
}
</style>
