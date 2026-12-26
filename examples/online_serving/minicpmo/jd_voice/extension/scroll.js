// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Only the local demo window that opened this page can send a scroll command.
// No page contents, URL, keystrokes or account details are sent to the demo.
;(() => {
  const parent = window.opener
  if (!parent) return
  const allowed = new Set(['http://127.0.0.1:7867', 'http://localhost:7867'])
  const directions = new Set(['up', 'down', 'top', 'bottom'])
  let lastId = 0
  window.addEventListener('message', ({ origin, source, data }) => {
    if (source !== parent || !allowed.has(origin) || data?.type !== 'jd-scroll-v1') return
    const { direction, id } = data
    if (!Number.isSafeInteger(id) || id <= lastId || !directions.has(direction)) return
    lastId = id
    const root = document.scrollingElement
    if (!root) return
    const start = root.scrollTop
    const step = Math.round(root.clientHeight * 0.78)
    const top = { up: start - step, down: start + step, top: 0, bottom: root.scrollHeight }[direction]
    const motion = matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'
    const done = () => {
      clearTimeout(timer)
      window.removeEventListener('scrollend', done)
      if (id !== lastId) return
      const delta = Math.sign(root.scrollTop - start)
      parent.postMessage({ type: 'jd-scroll-result-v1', id, delta }, origin)
    }
    const timer = setTimeout(done, 950)
    window.addEventListener('scrollend', done, { once: true })
    window.scrollTo({ top, behavior: motion })
    if (start === Math.min(Math.max(0, top), root.scrollHeight - root.clientHeight)) done()
  })
  for (const target of allowed) parent.postMessage({ type: 'jd-scroll-ready-v1' }, target)
})()
