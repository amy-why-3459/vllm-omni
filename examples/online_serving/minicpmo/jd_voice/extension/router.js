// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

importScripts('outline.js')

// Only a local launch tab can pair itself. Session storage survives worker suspension.
// A remote content script can only answer a request, never issue one.
async function route(request, sender) {
  if (!sender.tab || sender.frameId !== 0 || !request) return
  const url = new URL(sender.url)
  if (!['http://localhost:7867', 'http://127.0.0.1:7867'].includes(url.origin) || url.pathname !== '/') return
  if (url.search === '?mode=connect' && request.op === 'pair') {
    const tab = sender.tab.id
    const key = crypto.randomUUID()
    await chrome.storage.session.set({ [tab]: key })
    return { tab, key }
  }
  if (request.op === 'arm') return arm(sender, request.id)
  if (request.op === 'disarm') {
    if (waiting?.controller === sender.documentId && waiting.id === request.id) waiting.finish(null)
    return
  }
  const { tab, key } = request.binding || {}
  if (!Number.isInteger(tab) || typeof key !== 'string') return
  const record = (await chrome.storage.session.get(String(tab)))[tab]
  if (record?.documentId) {
    if (record.key !== key || record.controller !== sender.documentId) return
    if (request.op === 'detach') return chrome.storage.session.remove(String(tab))
    if (!['read', 'jump', 'scroll'].includes(request.op)) return
    const [frame] = await chrome.scripting.executeScript({
      target: { tabId: tab, documentIds: [record.documentId] },
      func: outlineAction,
      args: [request.op, { doc: request.doc, index: request.index, direction: request.direction }],
    })
    return frame?.result
  }
  if (record !== key) return
  if (request.op === 'navigate') {
    // Only the exact routes where the extension can observe the result.
    const target = new URL(request.url)
    const routes = chrome.runtime.getManifest().content_scripts.find((s) => s.js.includes('content.js')).matches
    if (
      !routes.some((route) =>
        route.endsWith('*') ? target.href.startsWith(route.slice(0, -1)) : target.href === route,
      ) &&
      !/^https:\/\/item\.jd\.com\/\d{5,18}\.html$/.test(target.href)
    )
      return
    const check = await chrome.tabs.sendMessage(tab, { op: 'probe', page: request.page }, { frameId: 0 })
    if (!request.doc || check?.doc !== request.doc) return
    await chrome.tabs.update(tab, { url: target.href, active: true })
    return { ok: true }
  }
  if (!['probe', 'read', 'scroll', 'status'].includes(request.op)) return
  const { op, page, doc, direction, label } = request
  return chrome.tabs.sendMessage(tab, { op, page, doc, direction, label }, { frameId: 0 })
}
chrome.runtime.onMessage.addListener((request, sender, reply) => {
  route(request, sender).then(
    (value) => reply(value ?? null),
    () => reply(null),
  )
  return true
})
chrome.tabs.onRemoved.addListener((id) => chrome.storage.session.remove(String(id)))

// Pair a user-selected page only while a local assistant is waiting for it.
// Chrome grants activeTab on the toolbar click, never on a spoken command.
let waiting
function arm(sender, id) {
  if (waiting) waiting.finish(null)
  return new Promise((resolve) => {
    const finish = (value) => {
      clearTimeout(timer)
      if (waiting?.id === id) waiting = null
      resolve(value)
    }
    const timer = setTimeout(() => finish(null), 25000)
    waiting = { id, controller: sender.documentId, finish }
  })
}

async function attach(tab) {
  const pending = waiting
  if (!pending) return
  try {
    if (!tab.url?.startsWith('https://')) return pending.finish(null)
    const [frame] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: outlineAction,
      args: ['attach', {}],
    })
    if (waiting !== pending || !frame?.result) return pending.finish(null)
    const key = crypto.randomUUID()
    const binding = { tab: tab.id, key }
    const record = { key, controller: pending.controller, documentId: frame.documentId }
    await chrome.storage.session.set({ [tab.id]: record })
    pending.finish({ binding, ...frame.result })
  } catch {
    pending.finish(null)
  }
}
chrome.action.onClicked.addListener(attach)
