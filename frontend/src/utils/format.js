// Small display helpers shared by the notes and quiz pages. Kept pure so both
// modules show the same date/token formats and option letters.

export function shortDate(iso) {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  const pad = n => String(n).padStart(2, '0')
  return `${d.getMonth() + 1}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
}

export function usageLabel(usage) {
  if (!usage || !usage.calls) return ''
  const tokens = Number(usage.total_tokens || 0).toLocaleString('zh-CN')
  const seconds = ((usage.elapsed_ms || 0) / 1000).toFixed(1)
  const verify = usage.verify_calls ? `（含验证 ${usage.verify_calls} 次）` : ''
  return `${usage.calls} 次调用${verify} · ${tokens} tokens · ${seconds} 秒`
}

export function letter(index) {
  return String.fromCharCode(65 + index)
}
