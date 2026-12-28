// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { cleanItem, START } from './actions.mjs'
import { pageIdentity, readLinks, sites } from './sites.mjs'

export class PageChangedError extends Error {}

export function readRows(page, data) {
  if (!sites.get(page.site)?.products) {
    const rows = readLinks(page.site, data.items)
    return rows.length ? rows : null
  }
  if (!Array.isArray(data.items) || !data.items.length || data.items.length > 60) return null
  const rows = data.items.map(cleanItem)
  if (!rows.every(Boolean) || new Set(rows.map((row) => row.sku)).size !== rows.length) return null
  if (page.action === 'detail' && (rows.length !== 1 || rows[0].sku !== page.item.sku)) return null
  return rows
}

export function waitFor(test, signal, timeout, interval = 100) {
  return new Promise((resolve, reject) => {
    const deadline = Date.now() + timeout
    let timer
    function stop() {
      clearTimeout(timer)
      signal.removeEventListener('abort', abort)
    }
    function abort() {
      stop()
      reject(signal.reason)
    }
    async function poll() {
      if (signal.aborted) return abort()
      try {
        const value = await test()
        if (signal.aborted) return
        if (value || Date.now() >= deadline) {
          stop()
          resolve(value)
        } else timer = setTimeout(poll, interval)
      } catch (error) {
        stop()
        reject(error)
      }
    }
    signal.addEventListener('abort', abort)
    poll()
  })
}

export class BrowserWindow {
  constructor(onReady, { tab = false } = {}) {
    this.onReady = onReady
    this.tab = tab
  }
  get installed() {
    return document.documentElement.dataset.voiceBridge === '3'
  }
  reset() {
    if (this.manual) void this.request('detach')
    this.manual = false
    this.page = this.binding = this.doc = this.targetTab = this.previous = null
    this.title = ''
  }
  get startTab() {
    // Leave a tab alone if the user has already navigated away from the start page.
    try {
      const tab = this.start
      if (
        tab &&
        !tab.closed &&
        tab.opener === window &&
        (tab.location.href === 'about:blank' || tab.location.href === new URL(START, location.href).href)
      )
        return tab
    } catch {
      // The start tab is now on another origin.
    }
    this.start = null
  }
  async open(page, signal) {
    const start = this.startTab
    if (page.action === 'browser') {
      this.reset()
      if (start) start.focus()
      else this.start = window.open(page.url, '_blank')
      return !!this.start && !this.start.closed
    }

    const reuse = !start && this.page?.site === page.site && this.connected
    if (reuse) {
      // Don't overwrite a tab the user has independently navigated elsewhere.
      const reply = await this.request('navigate', { url: page.url })
      signal.throwIfAborted()
      if (reply?.ok) {
        this.previous = this.doc
        this.doc = null
        this.title = ''
        this.page = page
        return true
      }
      if (page.action === 'detail') throw new PageChangedError('页面已变化，请重新搜索。')
    }
    this.reset()
    const width = Math.max(500, Math.min(1100, Math.floor(screen.availWidth * 0.68)))
    const features = this.tab
      ? undefined
      : 'popup,width=' + width + ',height=900,left=' + Math.max(0, screen.availWidth - width) + ',top=24'
    const tab = start || window.open('about:blank', '_blank', features)
    if (!tab || tab.closed) return false
    this.start = null
    if (this.installed) {
      // Pair while both documents are local. The external page never gets an
      // opener, token, or access to the controller's microphone and transcript.
      let binding
      const receive = ({ source, origin, data }) => {
        if (source === tab && origin === location.origin && data?.type === 'browser-paired') binding = data.binding
      }
      window.addEventListener('message', receive)
      try {
        tab.location.replace('./?mode=connect')
        this.binding = await waitFor(() => binding, signal, 3000, 30)
      } finally {
        window.removeEventListener('message', receive)
        if (signal.aborted && !tab.closed) {
          try {
            if (tab.location.href === new URL('./?mode=connect', location.href).href) tab.close()
          } catch {
            // The user took this tab to another site.
          }
        }
      }
    }
    signal.throwIfAborted()
    if (tab.closed) throw Error('标签页已关闭。')
    tab.opener = null
    tab.location.replace(page.url)
    tab.focus()
    this.targetTab = tab
    this.page = page
    return true
  }
  get connected() {
    // A site's COOP can sever the window proxy. The extension still checks
    // the actual tab and document on every operation.
    return !!(this.doc && this.binding)
  }
  async request(op, args = {}) {
    if (!this.binding && !['arm', 'disarm'].includes(op)) return null
    const id = crypto.randomUUID()
    const request = { op, binding: this.binding, page: this.page && pageIdentity(this.page), doc: this.doc, ...args }
    return new Promise((resolve) => {
      const finish = (result) => {
        clearTimeout(timer)
        window.removeEventListener('message', receive)
        resolve(result)
      }
      const receive = ({ origin, source, data }) => {
        if (origin === location.origin && source === window && data?.type === 'browser-reply' && data.id === id)
          finish(data.result)
      }
      const timer = setTimeout(() => finish(null), op === 'arm' ? 27000 : 2200)
      window.addEventListener('message', receive)
      window.postMessage({ type: 'browser-request', id, request }, location.origin)
    })
  }
  async attach(signal) {
    const id = crypto.randomUUID()
    const abort = () => {
      void this.request('disarm', { id })
    }
    signal.addEventListener('abort', abort, { once: true })
    const reply = await this.request('arm', { id })
    signal.removeEventListener('abort', abort)
    signal.throwIfAborted()
    if (!reply?.doc) throw Error('未连接。请在 25 秒内点击目标 HTTPS 页的扩展图标，避开登录或验证页。')
    this.reset()
    this.manual = true
    this.binding = reply.binding
    this.doc = reply.doc
    this.title = reply.title
    return reply.items
  }
  async outline(op, index, signal) {
    const reply = await this.request(op, { index })
    signal.throwIfAborted()
    if (!this.manual || !reply?.doc || reply.doc !== this.doc) throw Error('页面或标题已变化，请重新连接。')
    if (op === 'read') this.title = reply.title
    return reply.items
  }
  async current(signal) {
    const reply = await this.request('probe')
    signal.throwIfAborted()
    return !!reply?.doc && reply.doc === this.doc
  }
  async connect(signal, timeout = 5000) {
    if (!this.binding) return false
    let candidate
    const response = await waitFor(
      async () => {
        const reply = await this.request('probe')
        if (reply?.doc && reply.doc !== this.previous && candidate === reply.doc) return reply
        candidate = reply?.doc
      },
      signal,
      timeout,
      140,
    )
    signal.throwIfAborted()
    if (!response) return false
    this.doc = response.doc
    this.onReady(this.page.site)
    return true
  }
  status(label) {
    if (!this.manual && this.connected) void this.request('status', { label })
  }
  async read(signal, timeout = 8500) {
    const started = Date.now()
    if (!this.connected && !(await this.connect(signal, Math.min(timeout, 7000)))) return null
    let rows
    await waitFor(
      async () => {
        const reply = await this.request('read')
        signal.throwIfAborted()
        if (!reply?.doc || reply.doc !== this.doc) throw new PageChangedError('页面已变化或需要登录验证，请重新搜索。')
        this.title = reply.title
        if (this.page.action === 'home' || (this.page.action === 'detail' && !this.page.item.sku)) return true
        rows = readRows(this.page, reply)
        return (
          rows &&
          (Date.now() - started >= 1100 || rows.length >= 6 || (this.page.item && rows[0].price && rows[0].specs))
        )
      },
      signal,
      Math.max(0, timeout - (Date.now() - started)),
      250,
    )
    return rows
  }
  async scroll(direction, signal) {
    const reply = await this.request('scroll', { direction })
    signal.throwIfAborted()
    if (!reply?.doc || reply.doc !== this.doc || ![-1, 0, 1].includes(reply.delta))
      throw new PageChangedError('页面已变化或未响应，请重新打开。')
    return reply.delta
  }
}
