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
  let badge, hide
  window.addEventListener('message', ({ origin, source, data }) => {
    if (source !== parent || !allowed.has(origin) || data?.type !== 'jd-status-v2') return
    if (typeof data.label !== 'string' || data.label.length > 80) return
    if (!badge) {
      badge = document.createElement('div')
      badge.style.cssText =
        'position:fixed;top:15px;left:50%;transform:translateX(-50%);z-index:2147483647;max-width:75vw;' +
        'background:#202127;color:white;border-radius:24px;padding:10px 20px;font:14px/1.5 sans-serif;pointer-events:none'
      document.body.append(badge)
    }
    badge.textContent = '京东语音助手 · ' + data.label
    badge.hidden = false
    clearTimeout(hide)
    hide = setTimeout(() => {
      badge.hidden = true
    }, 3800)
  })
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
  for (const target of allowed)
    parent.postMessage(
      {
        type: 'jd-scroll-ready-v1',
        version: 2,
        query: new URL(location.href).searchParams.get('keyword'),
        sku: location.pathname.match(/^\/(\d{5,18})\.html$/)?.[1],
      },
      target,
    )
})()
