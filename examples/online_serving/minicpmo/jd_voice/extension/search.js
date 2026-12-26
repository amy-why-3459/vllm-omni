// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// No background process, cookies, account fields or external requests.
;(() => {
  const query = new URL(location.href).searchParams.get('keyword')
  if (!window.opener || !query || !/羽绒服|鹅绒服/.test(query)) return

  function collect() {
    const rows = new Map()
    const root = document.querySelector('#J_goodsList, #goods-list, .gl-warp') || document
    for (const link of root.querySelectorAll('a[href*="item.jd.com/"]')) {
      const id = link.href.match(/^https:\/\/item\.jd\.com\/(\d{5,18})\.html(?:[?#]|$)/)?.[1]
      if (!id || rows.has(id)) continue
      const card = link.closest('[data-sku],.gl-item') || link
      const img = card.querySelector('img')
      if (!img || img.getBoundingClientRect().width < 45 || !card.getClientRects().length) continue
      const title = (
        card.querySelector('.p-name em,[class*="title" i]')?.textContent ||
        img.alt ||
        link.title ||
        link.textContent
      )
        .replace(/\s+/g, ' ')
        .trim()
      if (!title) continue
      const src = img.getAttribute('data-lazy-img') || img.getAttribute('data-src') || img.currentSrc || img.src
      const image = src?.startsWith('//') ? 'https:' + src : src
      rows.set(id, { sku: id, title: title.slice(0, 100), image })
      if (rows.size === 6) break
    }
    return Array.from(rows.values())
  }

  // Wait for asynchronously rendered product cards. Freeze one snapshot per navigation.
  let ticks = 0
  const timer = setInterval(() => {
    if (!window.opener || window.opener.closed || ++ticks > 60) return clearInterval(timer)
    const items = collect()
    if (!items.length || (items.length < 6 && ticks < 10)) return
    clearInterval(timer)
    for (const origin of ['http://127.0.0.1:7867', 'http://localhost:7867'])
      window.opener.postMessage({ type: 'jd-voice-results-v1', query, items }, origin)
  }, 500)
})()
