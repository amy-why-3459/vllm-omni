// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { cleanItem } from './actions.mjs'

const targets = {
  home: ['https://www.jd.com', 'https://global.jd.com'],
  search: ['https://search.jd.com'],
  detail: ['https://item.jd.com'],
}

export function matches(page, origin, data) {
  if (!targets[page?.action]?.includes(origin)) return false
  if (page.action === 'search') return data.query === page.query
  if (page.action === 'detail') return data.sku === page.item.sku
  return true
}

export function readRows(page, data) {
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
    function poll() {
      if (signal.aborted) return abort()
      try {
        const value = test()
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

export class JDWindow {
  id = 0
  constructor(onReady) {
    this.onReady = onReady
    window.addEventListener('message', (event) => {
      const { source, origin, data } = event
      if (!this.shop || source !== this.shop || !data || !this.page) return
      if (data.type === 'jd-scroll-ready-v1' && data.version === 2 && matches(this.page, origin, data)) {
        this.origin = origin
        this.onReady()
      }
      if (!this.origin || origin !== this.origin || data.id !== this.id) return
      if (data.type === 'jd-items-v2' && matches(this.page, origin, data)) this.rows = readRows(this.page, data)
      if (data.type === 'jd-scroll-result-v1' && [-1, 0, 1].includes(data.delta)) this.delta = data.delta
    })
  }
  reset() {
    this.id++
    this.page = this.origin = this.rows = null
  }
  open(page) {
    this.reset()
    try {
      if (this.shop && !this.shop.closed) {
        this.shop.location.replace(page.url)
        this.shop.focus()
      } else {
        const width = Math.max(500, Math.min(1100, Math.floor(screen.availWidth * 0.68)))
        const left = Math.max(0, screen.availWidth - width)
        this.shop = window.open(page.url, '_blank', 'popup,width=' + width + ',height=900,left=' + left + ',top=24')
      }
    } catch {
      this.shop = null
    }
    if (!this.shop || this.shop.closed) return false
    this.page = page
    return true
  }
  get connected() {
    return !!this.origin && !this.shop.closed
  }
  send(data) {
    if (this.connected) this.shop.postMessage(data, this.origin)
  }
  async read(signal, timeout = 8500) {
    // A request is scoped to one popup navigation, keyword/SKU and read operation.
    this.rows = null
    const started = Date.now()
    await waitFor(
      () => {
        if (this.shop.closed) throw Error('京东窗口已关闭。')
        if (
          this.rows &&
          (Date.now() - started >= 1400 ||
            (this.rows.length >= 6 && this.rows.some((row) => row.price)) ||
            (this.page.item && this.rows[0].price && this.rows[0].specs))
        )
          return true
        this.send({ type: 'jd-read-v2', id: ++this.id })
        return false
      },
      signal,
      timeout,
      300,
    )
    return this.rows
  }
  async scroll(direction, signal) {
    this.delta = null
    this.send({ type: 'jd-scroll-v1', id: ++this.id, direction })
    if (!(await waitFor(() => this.delta !== null, signal, 2600))) throw Error('京东窗口未响应，请确认页面已加载。')
    return this.delta
  }
}
