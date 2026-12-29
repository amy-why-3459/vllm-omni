// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { cleanItem, resolveCommand, shortlist } from './actions.mjs'
import { sites } from './sites.mjs'
import { BrowserWindow, PageChangedError, waitFor } from './browser.mjs'
import { plan, voicePlan, selectRows, describe, report, typedPlan, findResult } from './tasks.mjs'
import { Microphone } from './voice.mjs'

const $ = (id) => document.getElementById(id)
function element(tag, cls, text) {
  const node = document.createElement(tag)
  if (cls) node.className = cls
  if (text) node.textContent = text
  return node
}

// Only the optional JD guide may use a local sample catalog.
const webMode = new URLSearchParams(location.search).get('mode') !== 'guide'
const idleTitle = webMode ? '语音浏览器' : '想看哪一件？'
const idleHint = webMode ? $('intro').textContent : '开启麦克风，说出你的购物指令。'
document.body.classList.toggle('web-mode', webMode)
$('headline').textContent = idleTitle
if (webMode) {
  $('openShop')
    .closest('.commands')
    .querySelectorAll('button:not(#openSecond)')
    .forEach((button) => button.remove())
  $('openSecond').textContent = '打开第二个'
  $('openSecond').dataset.command = '打开第二个'
  document.querySelector('#sites [data-command="打开京东"]').id = 'openShop'
  $('dock').append(document.querySelector('.signal'), $('mic'), $('floating'))
  $('command').placeholder = '搜索内容或输入指令'
  $('status').textContent = ''
  $('modeLink').textContent = '京东选款'
} else {
  $('sites').remove()
  $('engine').value = 'jd'
  $('brandName').textContent = '京东语音导购'
  document.title = '京东语音导购 · MiniCPM-o 5.5'
  $('modeLink').href = './?mode=browser'
  $('modeLink').textContent = '返回浏览器'
}
const catalog = webMode ? [] : (await (await fetch('./products.json')).json()).map(cleanItem).filter(Boolean)
let snapshotSite = webMode ? null : 'jd'
let items = catalog,
  query = webMode ? '' : '羽绒服',
  source = webMode ? '浏览器' : '京东公开榜单选款'
const bridge = new BrowserWindow(
  (site) => {
    $('bridgeHint').hidden = true
    $('bridgeStatus').textContent = sites.get(site).name + '网页已连接'
  },
  { tab: webMode },
)
let active,
  note = '',
  useNotes = false,
  floating
let detail = null,
  mic = null,
  ready = false
let live = false,
  needsSync = false,
  selection = []
let lastNotice = 0

function syncAssistant() {
  const state = $('mic').dataset.state || 'idle'
  const listening = state === 'listening'
  const headline = active ? '正在执行' : listening ? '正在聆听' : state === 'idle' ? '浏览器语音助手' : '正在连接'
  if (webMode) {
    $('micText').textContent = mic ? headline : '开启语音'
    $('mic').setAttribute('aria-label', mic ? '停止语音' : '开启语音')
    $('mic').title = mic ? '停止语音' : '开启语音'
    $('dock').dataset.state = state
  }
  if (floating && !floating.closed) {
    const doc = floating.document
    doc.body.dataset.state = state
    doc.querySelector('strong').textContent = headline
    const toggle = doc.getElementById('toggle')
    const blocked = !$('blocked').hidden
    toggle.disabled = !blocked && $('mic').disabled
    toggle.textContent = blocked ? '继续' : mic ? '停止' : '开启'
    toggle.setAttribute('aria-label', blocked ? '继续打开网页' : mic ? '停止语音' : '开启语音')
  }
  if (webMode && mic && bridge.connected && !active && Date.now() - lastNotice > 3500) {
    bridge.status(headline)
  }
}

function notify(text, error = false) {
  lastNotice = Date.now()
  $('status').textContent = text
  $('status').dataset.error = error
  if (floating && !floating.closed) floating.document.getElementById('live').textContent = text
  bridge.startTab?.postMessage({ type: 'start-status', label: text }, location.origin)
  if (active) bridge.status('语音助手 · 正在执行')
  syncAssistant()
}

function stopTask() {
  active?.abort()
  active = null
  $('blocked').hidden = $('cancel').hidden = true
  $('retry').onclick = null
  syncAssistant()
}

function clearResults() {
  items = []
  detail = null
  live = needsSync = false
  snapshotSite = null
  query = ''
  source = '浏览器'
  $('bridgeStatus').textContent = ''
  render()
}

async function navigate(page, signal) {
  signal.throwIfAborted()
  // Discard old ordinals even if the new tab is blocked or pairing is cancelled.
  if ((live || needsSync) && ['browser', 'home', 'search'].includes(page.action)) {
    if (bridge.manual) bridge.reset()
    clearResults()
  }
  $('bridgeStatus').textContent = ''
  $('bridgeHint').hidden = true
  if (await bridge.open(page, signal)) return
  $('retry').textContent = '点击继续 · ' + page.label + ' ↗'
  $('blocked').hidden = false
  notify('浏览器拦截了新窗口。请点击继续。', true)
  let opened = false
  let failure
  $('retry').onclick = async () => {
    if (signal.aborted) return
    $('retry').disabled = true
    try {
      if (await bridge.open(page, signal)) {
        opened = true
        $('blocked').hidden = true
        syncAssistant()
      }
    } catch (error) {
      failure = error
    } finally {
      $('retry').disabled = false
    }
  }
  if (!(await waitFor(() => opened || failure, signal, 25000))) throw Error('未打开网页，任务已取消。')
  if (failure) throw failure
  $('retry').onclick = null
}

function missingBridge() {
  $('bridgeHint').hidden = false
  const name = sites.get(snapshotSite)?.name || '网页'
  const what = snapshotSite === 'jd' ? '京东商品' : name + '结果'
  throw Error('未同步到' + what + '，已停止后续操作。请检查扩展、登录或验证状态，然后重新搜索。')
}

function addRows(rows) {
  const byId = new Map(items.map((item) => [item.sku || item.href, item]))
  for (const row of rows) {
    const id = row.sku || row.href
    const prev = byId.get(id)
    if (!prev) {
      if (byId.size < 60) byId.set(id, row)
    } else {
      for (const [key, value] of Object.entries(row)) if (value) prev[key] = value
    }
  }
  items = [...byId.values()]
}

async function more(signal) {
  if (!live || !bridge.connected || bridge.page?.action !== 'search' || items.length >= 60) return false
  if ((await bridge.scroll('down', signal)) !== 1) return false
  const rows = await bridge.read(signal, 2200)
  if (!rows) return false
  addRows(rows)
  render()
  return true
}

async function performOutline(step, signal) {
  if (step.action === 'inspect') {
    items = await bridge.outline('read', null, signal)
    query = bridge.title || '页面目录'
    render()
    notify(query + ' · ' + items.length + ' 个标题')
    return 'page_read'
  }
  if (step.action === 'scroll' || step.action === 'back') {
    const delta = await bridge.scroll(step.direction || 'top', signal)
    notify(delta ? '已滚动到指定位置。' : '已到页面边界。')
    return delta ? 'scrolled' : 'boundary'
  }
  if (step.action === 'find' || step.action === 'detail') {
    const index = step.action === 'find' ? findResult(items, step.term) : step.index === -1 ? items.length : step.index
    if (!Number.isInteger(index) || index < 1 || index > items.length) throw Error('请按目录中显示的编号选择。')
    await bridge.outline('jump', index, signal)
    notify('已定位到第 ' + index + ' 个标题 · ' + items[index - 1].title)
    return 'heading_located'
  }
  throw Error('已连接的页面只支持查看目录、定位标题和滚动。')
}

async function perform(step, signal, next) {
  signal.throwIfAborted()
  if (step.action === 'browser') {
    const page = resolveCommand(step, [])
    if (page.error) throw Error(page.error)
    const site = bridge.startTab ? $('engine').value : 'baidu'
    await navigate(page, signal)
    signal.throwIfAborted()
    $('engine').value = site
    $('examples').hidden = true
    clearResults()
    notify('已打开浏览器起始页。可以继续说“在知乎搜索摄影”。')
    return 'browser_opened'
  }
  if (bridge.manual && !['home', 'search'].includes(step.action)) return performOutline(step, signal)
  const site = step.site || snapshotSite || 'jd'
  const target = sites.get(site)
  const products = target.products
  if (!['home', 'search'].includes(step.action) && snapshotSite && site !== snapshotSite)
    throw Error('当前网站与上次结果不一致，请先在此网站搜索。')
  if (['compare', 'save'].includes(step.action) && !products) throw Error('仅支持比较和保存京东商品。')
  if (step.action === 'inspect') {
    if (!bridge.page) throw Error('请先打开网页。')
    const rows = await bridge.read(signal, 2500)
    if (!bridge.connected || (bridge.page.action === 'search' && !rows)) missingBridge()
    if (rows) {
      if (bridge.page.action === 'search') items = []
      addRows(rows)
      live = true
      needsSync = false
      source = target.name + '搜索页同步'
      render()
    }
    notify((bridge.title || target.name) + (rows ? ' · 已同步 ' + items.length + ' 条结果' : ''))
    return 'page_read'
  }
  if (step.action === 'find') {
    if (needsSync) missingBridge()
    step = { action: 'detail', site, index: findResult(items, step.term) }
  }
  if (live && ['back', 'compare'].includes(step.action) && bridge.page && !(await bridge.current(signal)))
    throw new PageChangedError('页面已变化，请重新搜索。')
  if (webMode && step.action === 'back' && live && bridge.page?.action === 'detail') {
    return perform({ action: 'search', site, keyword: query }, signal, next)
  }
  if (step.action === 'compare') {
    if (needsSync) missingBridge()
    const pool = () => (detail ? [detail.item] : items)
    for (let i = 0; i < 3 && !detail && selectRows(items, step).length < (step.limit || 1); i++) {
      notify('正在向下浏览，查找更多符合条件的商品…')
      if (!(await more(signal))) break
    }
    // Some pages lazy-load prices or specifications only on the product page.
    // Read a bounded number of validated SKUs, without changing guide order.
    if (!detail && live && bridge.connected && bridge.page?.action === 'search') {
      const candidates = step.specs
        ? items.filter((row) => !row.specs && (!step.maxPrice || !row.price || row.price <= step.maxPrice))
        : (step.maxPrice || step.sort) && !selectRows(items, step).length
          ? items.filter((row) => !row.price)
          : []
      for (const row of candidates.slice(0, Math.min(step.limit || 3, 3))) {
        const index = items.indexOf(row) + 1
        notify('正在读取第 ' + index + ' 件商品详情…')
        await navigate(resolveCommand({ action: 'detail', index }, items), signal)
        const extra = await bridge.read(signal, 4200)
        if (!extra) missingBridge()
        addRows(extra)
        render()
      }
    }
    selection = selectRows(pool(), step)
    if (!selection.length) throw Error('未找到符合条件的商品，请核对价格是否已显示或调整筛选条件。')
    note = report(query, source, selection, items)
    $('report').textContent = note
    $('summary').hidden = false
    notify('已整理 ' + selection.length + ' 件商品。' + (step.limit > selection.length ? '符合条件的数量不足。' : ''))
    return 'compared'
  }
  if (step.action === 'save') return save(signal, step.notes)
  if (step.action === 'detail' && needsSync) missingBridge()
  if (step.action === 'detail' && step.index > items.length && bridge.page?.action === 'search') {
    for (let i = 0; i < 3 && step.index > items.length; i++) {
      if (!(await more(signal))) break
    }
  }
  if (live && step.action === 'detail' && bridge.page && (!bridge.connected || !(await bridge.current(signal))))
    throw new PageChangedError('页面已变化，请重新搜索。')
  const page = resolveCommand({ ...step, site }, items)
  if (page.error) throw Error(page.error)
  if (page.action === 'scroll') {
    if (!bridge.connected) {
      if (webMode) {
        $('bridgeHint').hidden = false
        throw Error(bridge.page ? '网页尚未连接，请检查扩展并重新打开网页。' : '请先打开网页或搜索。')
      }
      if (bridge.page && (next || needsSync)) missingBridge()
      scrollLocal(page.direction, !!bridge.page)
      return 'guide_scroll'
    }
    const delta = await bridge.scroll(page.direction, signal)
    if (delta && bridge.page.action === 'search') {
      const rows = await bridge.read(signal, 1800)
      if (rows) {
        addRows(rows)
        live = true
        needsSync = false
        source = target.name + '搜索页同步'
      }
      render()
    }
    notify(delta ? target.name + '页面已向' + (delta > 0 ? '下' : '上') + '滚动。' : '已到页面边界或无法继续滚动。')
    return delta ? 'scrolled' : 'boundary'
  }
  if (page.action === 'back') {
    if (webMode) {
      if (!live || bridge.page?.action !== 'search') throw Error('还没有可返回的搜索列表，请先搜索。')
      bridge.targetTab?.focus()
      notify('当前已在' + target.name + '搜索列表。')
      return 'search_loaded'
    }
    bridge.reset()
    $('bridgeStatus').textContent = ''
    detail = null
    render()
    window.focus()
    notify(page.message)
    return 'guide'
  }
  await navigate(page, signal)
  signal.throwIfAborted()
  snapshotSite = $('engine').value = site
  detail = page.action === 'detail' ? page : null
  if (page.action === 'home' || page.action === 'search') {
    query = page.query || (webMode ? '' : '羽绒服')
    live = false
    needsSync = page.action === 'search'
    $('examples').hidden = true
    source = needsSync ? '等待' + target.name + '搜索结果' : webMode ? target.name + '网页' : '京东公开榜单选款'
    items = needsSync || !products ? [] : shortlist(catalog, query)
  }
  render()
  notify(page.message)
  if (page.action === 'home') {
    await bridge.connect(signal)
    if (webMode && !bridge.connected) notify(page.message + '。可以继续搜索，语音滚动需要连接扩展。')
    return bridge.connected ? 'home_loaded' : 'home_requested'
  }
  const rows = await bridge.read(signal, page.action === 'search' ? 8500 : 7000)
  if (page.action === 'search') {
    if (!rows) {
      if (products && !next && shortlist(catalog, query).length) {
        $('examples').hidden = false
      }
      source = '未同步' + target.name + '搜索页'
      render()
      if (webMode && (!next || (bridge.connected && ['scroll', 'inspect', 'home', 'search'].includes(next.action)))) {
        $('bridgeHint').hidden = !bridge.connected
        notify(
          page.message + (bridge.connected ? '。未找到可安全打开的结果。' : '。尚未同步结果，请检查扩展或手动登录。'),
        )
        return 'search_requested'
      }
      missingBridge()
    }
    items = rows
    needsSync = false
    live = true
    source = target.name + '搜索页同步'
    render()
    notify('已同步 ' + rows.length + ' 条结果，请按助手页编号选择。')
    return 'search_loaded'
  }
  if (!products && bridge.connected) {
    notify('已打开第 ' + page.index + ' 个 · ' + (bridge.title || page.item.title))
    return 'detail_loaded'
  }
  if (rows) {
    addRows(rows)
    render()
    notify('已读取第 ' + page.index + ' 件商品详情。')
    return 'detail_loaded'
  }
  if (next) missingBridge()
  notify('已请求打开第 ' + page.index + ' 个，未收到详情页回执。')
  return 'detail_requested'
}

function download() {
  if (!note) return
  const link = element('a')
  link.href = URL.createObjectURL(new Blob([note], { type: 'text/plain;charset=utf-8' }))
  link.download = '京东选购清单.txt'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

async function save(signal, notes) {
  if (!note) throw Error('请先整理商品。')
  if (notes && useNotes) {
    notify('正在写入 Mac 备忘录…')
    const response = await fetch('/api/notes', { method: 'POST', body: note, signal })
    if (!response.ok || !(await response.json()).saved) throw Error('未能写入备忘录，请检查系统授权，或点击下载清单。')
    notify('已写入 Mac 备忘录。')
    return 'notes_saved'
  }
  download()
  notify('已请求下载选购清单。' + (notes ? '此服务未启用 Mac 备忘录。' : ''))
  return 'download_requested'
}

async function run(input, typed = false, site = $('engine').value) {
  if (typeof input === 'string' || input.action) mic?.cancelQueued()
  stopTask()
  const controller = new AbortController()
  active = controller
  const { signal } = controller
  const completed = []
  const timeout = setTimeout(() => controller.abort(), 65000)
  $('cancel').hidden = false
  try {
    $('steps').replaceChildren()
    $('transcript').textContent = input.spoken || ''
    const steps =
      typeof input === 'string'
        ? (typed ? typedPlan : plan)(input, site)
        : input.action
          ? [input]
          : voicePlan(input, site)
    if (!webMode && steps.some((step) => step.action === 'browser' || (step.site && step.site !== 'jd')))
      throw Error('其他网站请先切换到语音浏览器。')
    if (
      note &&
      steps.length === 2 &&
      steps[0].action === 'compare' &&
      Object.keys(steps[0]).length === 1 &&
      steps[1].action === 'save'
    )
      steps.shift()
    if (steps.some((step) => ['browser', 'search', 'compare', 'detail', 'find', 'home'].includes(step.action))) {
      selection = []
      note = ''
      $('summary').hidden = true
    }
    for (const [i, step] of steps.entries()) {
      signal.throwIfAborted()
      const label = {
        browser: '打开浏览器',
        home: '打开' + (sites.get(step.site)?.name || ''),
        search: (sites.get(step.site)?.name || '') + '搜索',
        find: '匹配标题',
        inspect: '查看页面',
        scroll: '滚动网页',
        detail: '查看详情',
        compare: '筛选和比较',
        save: '保存清单',
        back: '返回列表',
      }[step.action]
      const line = element('li', '', label)
      $('steps').append(line)
      notify(i + 1 + '/' + steps.length + ' · ' + label)
      const status = await perform(step, signal, steps[i + 1])
      signal.throwIfAborted()
      completed.push(status)
      line.dataset.done = 'true'
    }
    // Bound model context. Never forward the page, account widgets or active content.
    const rows =
      steps.at(-1).action === 'save' || steps.at(-1).action === 'compare'
        ? selection
        : detail
          ? [detail.item]
          : live
            ? items
            : []
    const summary = { ok: true, steps: completed, site: snapshotSite, source, count: rows.length, title: bridge.title }
    if (snapshotSite !== 'jd') {
      return {
        ...summary,
        results: rows.slice(0, 6).map((row) => ({ index: items.indexOf(row) + 1, title: row.title.slice(0, 80) })),
      }
    }
    return {
      ...summary,
      products: rows.slice(0, 6).map(({ sku, title, price, reviews, shop, specs }) => ({
        sku,
        title: title.slice(0, 50),
        price,
        reviews,
        shop,
        specs: specs.slice(0, 60),
      })),
    }
  } catch (error) {
    if (active === controller) {
      if (!bridge.manual && error instanceof PageChangedError) {
        bridge.reset()
        clearResults()
      }
      notify(signal.aborted ? '任务已超时。' : error.message, true)
    }
    return { ok: false, steps: completed, error: signal.aborted ? 'cancelled' : error.message.slice(0, 120) }
  } finally {
    clearTimeout(timeout)
    if (active === controller) stopTask()
  }
}

function photo(item, index) {
  const frame = element('div', 'photo')
  const fallback = element('span', 'missing', '暂无商品图片')
  if (item.image) {
    const img = element('img')
    img.alt = ''
    img.referrerPolicy = 'no-referrer'
    img.onerror = () => img.replaceWith(fallback)
    img.src = item.image
    frame.append(img)
  } else frame.append(fallback)
  frame.append(element('span', 'num', String(index)))
  return frame
}
function info(item) {
  const block = element('div', 'info')
  block.append(
    element('strong', '', [item.brand, item.title].filter(Boolean).join(' ')),
    element('p', '', item.description || describe(item)),
  )
  return block
}
function render() {
  $('attach').textContent = bridge.manual ? '断开网页' : '连接其他网页'
  document.body.classList.toggle('waiting', webMode && !items.length)
  $('openSecond').hidden = webMode && items.length < 2
  const links = snapshotSite && !sites.get(snapshotSite)?.products
  document.body.classList.toggle('links', !!links)
  $('title').replaceChildren(document.createTextNode(detail ? (links ? '当前页面' : '商品详情') : query))
  $('origin').textContent = source + (detail ? ' · 已选中 ' + detail.index + ' 号' : ' · 说编号时请以本页为准')
  $('grid').hidden = !!detail
  $('sync').hidden = webMode || !!detail
  $('detail').hidden = $('back').hidden = !detail
  $('detail').replaceChildren()
  if (links) {
    $('grid').replaceChildren()
    $('title').append(element('small', '', sites.get(snapshotSite)?.name || '页面目录'))
    for (const [i, item] of items.entries()) {
      if (detail && detail.index !== i + 1) continue
      const line = element(detail ? 'div' : 'button', 'result')
      line.append(
        element('b', '', String(i + 1)),
        element('strong', '', item.title),
        element('small', '', item.href ? new URL(item.href).hostname : '定位标题'),
      )
      if (!detail) line.onclick = () => run({ action: 'detail', site: item.site, index: i + 1 })
      $(detail ? 'detail' : 'grid').append(line)
    }
    return
  }
  if (detail) {
    const { item, index } = detail
    const block = info(item)
    const open = element('button', 'go', '在京东查看详情 ↗')
    open.onclick = () => run({ action: 'detail', index })
    if (item.description) block.append(element('p', '', describe(item)))
    block.append(element('p', 'sku', '京东商品编号 ' + item.sku), open)
    $('detail').append(photo(item, index), block)
    return
  }
  $('title').append(element('small', '', items.length + ' 件'))
  $('grid').replaceChildren()
  if (!items.length) {
    if (webMode) return
    $('grid').append(
      element('p', 'empty', '请查看京东窗口。安装扩展 3.0 可同步实时商品，未收到结果时不会使用示例替代。'),
    )
  }
  items.forEach((item, i) => {
    const card = element('button', 'item')
    card.setAttribute('aria-label', '打开第 ' + (i + 1) + ' 件 ' + item.brand + ' ' + item.title)
    const block = info(item)
    block.lastChild.append(element('span', '', '详情 ↗'))
    card.append(photo(item, i + 1), block)
    card.onclick = () => run({ action: 'detail', index: i + 1 })
    $('grid').append(card)
  })
}
function scrollLocal(direction, offline) {
  $('bridgeStatus').textContent = ''
  $('bridgeHint').hidden = !offline
  const root = document.scrollingElement
  const start = root.scrollTop
  const step = Math.round(root.clientHeight * 0.78)
  const top = { up: start - step, down: start + step, top: 0, bottom: root.scrollHeight }[direction]
  const end = Math.min(Math.max(top, 0), root.scrollHeight - root.clientHeight)
  const note = offline ? '京东窗口未连接扩展。' : ''
  if (end === start) {
    const boundary = top <= 0 ? '顶部' : '底部'
    return notify(note + '导购页已到' + boundary + '。')
  }
  window.scrollTo({
    top: end,
    behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
  })
  notify(note + '导购页已向' + (end > start ? '下' : '上') + '滚动。')
}

document.querySelectorAll('[data-command]').forEach((btn) => {
  btn.onclick = () => run(btn.dataset.command)
})
$('engine').onchange = () =>
  bridge.startTab?.postMessage({ type: 'start-site', site: $('engine').value }, location.origin)
window.addEventListener('message', ({ origin, source, data }) => {
  if (origin !== location.origin || !source || source !== bridge.startTab) return
  if (data?.type === 'start-ready') return $('engine').onchange()
  if (!sites.has(data?.site)) return
  if (data.type === 'start-site') $('engine').value = data.site
  if (data.type === 'start-command' && typeof data.text === 'string' && data.text.length <= 256)
    run(data.text, true, data.site)
})
$('form').onsubmit = (event) => {
  event.preventDefault()
  run($('command').value, webMode)
  $('command').value = ''
}
$('back').onclick = () => run({ action: 'back' })
$('install').onclick = $('sync').onclick = $('bridgeHelp').onclick = () => $('help').showModal()

$('attach').onclick = async () => {
  mic?.cancelQueued()
  stopTask()
  if (bridge.manual) {
    bridge.reset()
    clearResults()
    return notify('已断开网页。')
  }
  const controller = (active = new AbortController())
  $('cancel').hidden = false
  $('steps').replaceChildren()
  notify('请在 25 秒内切换到目标 HTTPS 页，点击工具栏的语音浏览器扩展图标。请勿连接敏感页面。')
  try {
    const outline = await bridge.attach(controller.signal)
    controller.signal.throwIfAborted()
    items = outline
    query = bridge.title || '页面目录'
    snapshotSite = 'page'
    source = '手动连接'
    live = true
    needsSync = false
    detail = null
    selection = []
    note = ''
    $('engine').value = 'baidu'
    $('summary').hidden = $('bridgeHint').hidden = true
    $('bridgeStatus').textContent = '网页已连接'
    render()
    notify('已连接“' + query + '”，可以说“向下滑”“查看目录”或“跳到第二节”。')
  } catch (error) {
    if (!controller.signal.aborted) notify(error.message, true)
  } finally {
    if (active === controller) stopTask()
  }
}

function cancelTask() {
  stopTask()
  notify('已取消后续步骤。')
}
$('cancel').onclick = () => {
  mic?.cancelQueued()
  cancelTask()
}
$('examples').onclick = () => {
  stopTask()
  bridge.reset()
  $('examples').hidden = true
  $('bridgeStatus').textContent = ''
  needsSync = false
  snapshotSite = 'jd'
  items = shortlist(catalog, query)
  source = '京东公开榜单示例'
  render()
  notify('正在浏览本地示例，编号与京东搜索页无关。')
}
$('download').onclick = download
$('sample').onclick = () => run($('sample').textContent)
$('floating').hidden = !window.documentPictureInPicture
$('floating').onclick = async () => {
  try {
    if (floating && !floating.closed) return floating.focus()
    floating = await documentPictureInPicture.requestWindow({ width: 375, height: 96 })
    const doc = floating.document
    const link = doc.createElement('link')
    link.rel = 'stylesheet'
    link.href = new URL('./style.css', location.href).href
    doc.head.append(link)
    doc.body.className = 'floating'
    const status = doc.createElement('p')
    status.id = 'live'
    status.textContent = $('status').textContent || 'MiniCPM-o 5.5 · 实时语音助手'
    const text = doc.createElement('div')
    text.append(doc.createElement('strong'), status)
    const toggle = doc.createElement('button')
    toggle.id = 'toggle'
    toggle.onclick = () => ($('blocked').hidden ? $('mic') : $('retry')).click()
    doc.body.append(document.querySelector('.signal').cloneNode(true), text, toggle)
    syncAssistant()
  } catch {
    notify('请在允许画中画的桌面浏览器中开启悬浮窗。', true)
  }
}
function setState(state) {
  const [headline, intro] = {
    idle: [idleTitle, idleHint],
    starting: ['请允许使用麦克风', '请在浏览器的权限提示中点击“允许”。'],
    listening: ['我在听，请说', '可以连续说多个步骤。执行过程中也可以说“停止任务”。'],
  }[state]
  $('inputLevel').hidden = state === 'idle' || state === 'starting'
  $('level').value = 0
  $('headline').textContent = webMode ? idleTitle : headline
  $('intro').textContent = intro
  $('mic').dataset.state = state
  $('mic').setAttribute('aria-pressed', String(!!mic))
  $('micText').textContent = mic ? '停止语音' : '开启语音'
  $('mic').disabled = !mic && !ready
  syncAssistant()
}
let indicator
function stop() {
  clearInterval(indicator)
  stopTask()
  mic?.close()
  mic = null
  setState('idle')
}
$('mic').onclick = async () => {
  if (mic) {
    stop()
    notify('麦克风已关闭，仍可输入文字指令。')
    return
  }
  const input = (mic = new Microphone(
    run,
    setState,
    (message) => {
      if (mic === input) {
        stop()
        notify(typeof message === 'string' ? message : '麦克风已断开，请重新开启。', true)
      }
    },
    cancelTask,
  ))
  input.onLevel = (rms) => {
    if (mic !== input) return
    $('level').value = Math.min(1, Math.sqrt(rms / 4500))
  }
  setState('starting')
  notify('如果没有看到授权提示，请在地址栏的站点设置中允许麦克风。')
  try {
    await input.start()
    if (mic !== input) return
    if (webMode) indicator = setInterval(syncAssistant, 2800)
    $('device').textContent = input.stream.getAudioTracks()[0].label || '麦克风'
    notify(webMode ? '麦克风已连接。可以说“打开浏览器”或“打开京东”。' : '麦克风已连接。请说“打开京东”或“搜索羽绒服”。')
  } catch (e) {
    if (mic !== input) return
    stop()
    $('headline').textContent = e.name === 'NotAllowedError' ? '请允许麦克风权限' : '无法连接麦克风'
    notify(
      e.name === 'NotAllowedError'
        ? '没有麦克风权限。请在地址栏的站点设置中允许麦克风。'
        : e.name === 'NotFoundError'
          ? '未找到麦克风，可以先试试文字指令。'
          : e.message,
      true,
    )
  }
}
window.addEventListener('pagehide', () => {
  stop()
  bridge.reset()
})
async function check() {
  try {
    const res = await fetch('/api/status', { signal: AbortSignal.timeout(4500) })
    const status = await res.json()
    ready = res.ok && status.ready === true
    useNotes = res.ok && status.appleNotes === true
  } catch {
    ready = false
  }
  $('health').textContent = ready ? '模型就绪' : '模型未连接'
  $('health').dataset.ready = ready
  $('mic').disabled = !ready && !mic
  syncAssistant()
  $('attach').hidden = !webMode || !bridge.installed
  $('install').textContent = bridge.installed ? '扩展 3.0 已启用' : '连接浏览器扩展 ↗'
  if (!mic) $('intro').textContent = ready ? idleHint : '语音模型未连接，可先点击网站或输入指令。'
  setTimeout(check, ready ? 15000 : 4000)
}
render()
check()
