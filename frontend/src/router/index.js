import { createRouter, createWebHistory } from 'vue-router'

const routes = [
  {
    path: '/',
    redirect: '/qa',
  },
  {
    path: '/qa',
    name: 'qa',
    component: () => import('@/components/QAPage.vue'),
  },
  {
    path: '/docs',
    name: 'docs',
    component: () => import('@/components/DocsPage.vue'),
  },
  {
    path: '/videos',
    name: 'videos',
    component: () => import('@/components/VideoPage.vue'),
  },
  {
    path: '/quiz',
    name: 'quiz',
    component: () => import('@/components/QuizPage.vue'),
  },
  {
    path: '/practice',
    name: 'practice',
    component: () => import('@/components/PracticePage.vue'),
  },
]

export default createRouter({
  history: createWebHistory(),
  routes,
})
