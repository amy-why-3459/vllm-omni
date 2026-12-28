// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

;(() => {
  const doc = crypto.randomUUID()
  let badge, hide
  function matches(page) {
    const url = new URL(location.href)
    const globalJD = page.origin === 'https://www.jd.com' && url.origin === 'https://global.jd.com'
    const path = url.hostname.endsWith('.bilibili.com')
      ? url.pathname.replace(/^\/(zh-Hans|zh-Hant|en)\//, '/')
      : url.pathname
    if ((!globalJD && url.origin !== page.origin) || path.replace(/\/$/, '') !== page.path) return false
    if (page.param && url.searchParams.get(page.param) !== page.value) return false
    // Several sites briefly serve a redirect or verification shell at the
    // requested URL. Never bind its document or report it as a loaded result.
    if (/^(?:Loading https:|出错啦|安全验证|访问验证|安全校验|请完成验证|请先登录|验证码)/.test(document.title.trim()))
      return false
    return ![...document.querySelectorAll('input[type=password], iframe[src*="captcha" i], #captcha')].some(
      (node) => node.getClientRects().length,
    )
  }
  function links() {
    const rows = []
    // Bilibili can show an unrelated creator's videos before search hits.
    const results =
      document.querySelector('.search-all-list.video .video-list') ||
      document.querySelector('#content_left, .search-page, main, [role=main]')
    // Keep only title links. Menus, controls, forms and page text are never sent.
    const root = results || document
    for (const link of root.querySelectorAll('a[href]')) {
      if (
        link.closest('nav,header,footer,aside,form,.user-video-info,[hidden],[aria-hidden=true],[contenteditable]') ||
        !link.getClientRects().length
      )
        continue
      if (link.hasAttribute('download') || link.href.length > 1000 || !link.href.startsWith('https://')) continue
      const title = (
        link.querySelector('h3[title]')?.title ||
        link.title ||
        link.querySelector('img')?.alt ||
        link.innerText ||
        link.getAttribute('aria-label') ||
        ''
      )
        .replace(/\s+/g, ' ')
        .trim()
        .slice(0, 120)
      if (!title) continue
      rows.push({ title, href: link.href })
      if (rows.length >= 180) break
    }
    return rows
  }
  function status(label) {
    if (!badge) {
      badge = document.createElement('div')
      badge.style.cssText =
        'position:fixed;top:15px;left:50%;transform:translateX(-50%);z-index:2147483647;' +
        'max-width:75vw;background:#202127;color:white;border-radius:24px;padding:10px 20px;font:14px/1.5 sans-serif;pointer-events:none'
      document.body.append(badge)
    }
    badge.textContent = label
    badge.hidden = false
    clearTimeout(hide)
    hide = setTimeout(() => {
      badge.hidden = true
    }, 3200)
  }
  chrome.runtime.onMessage.addListener(({ op, page, doc: expected, direction, label }, sender, reply) => {
    if (sender.id !== chrome.runtime.id || !matches(page) || (op !== 'probe' && expected !== doc)) return
    if (op === 'probe') return void reply({ doc })
    if (op === 'read') {
      const items = globalThis.readProducts ? globalThis.readProducts(page.sku) : page.results ? links() : []
      return void reply({ doc, items, title: document.title.trim().slice(0, 100) })
    }
    if (op === 'status') {
      status(label.slice(0, 80))
      return void reply({ doc })
    }
    const root = document.scrollingElement
    if (op !== 'scroll' || !root || !['up', 'down', 'top', 'bottom'].includes(direction)) return
    const start = root.scrollTop
    const step = Math.round(root.clientHeight * 0.78)
    const top = { up: start - step, down: start + step, top: 0, bottom: root.scrollHeight }[direction]
    const done = () => {
      clearTimeout(timer)
      window.removeEventListener('scrollend', done)
      reply(matches(page) ? { doc, delta: Math.sign(root.scrollTop - start) } : null)
    }
    const timer = setTimeout(done, 950)
    window.addEventListener('scrollend', done, { once: true })
    window.scrollTo({ top, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
    if (start === Math.min(Math.max(0, top), root.scrollHeight - root.clientHeight)) done()
    return true
  })
})()
