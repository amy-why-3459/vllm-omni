// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { cleanItem, resolveCommand, shortlist } from './actions.mjs'
import { JDWindow, waitFor } from './browser.mjs'
import { plan, voicePlan, selectRows, describe, report } from './tasks.mjs'
import { Microphone } from './voice.mjs'

const $ = (id) => document.getElementById(id)
function element(tag, cls, text) {
  const node = document.createElement(tag)
  if (cls) node.className = cls
  if (text) node.textContent = text
  return node
}

const catalog = (await (await fetch('./products.json')).json()).map(cleanItem).filter(Boolean)
let items = catalog,
  query = '羽绒服',
  source = '京东公开榜单选款'
const bridge = new JDWindow(() => {
  $('bridgeHint').hidden = true
  $('bridgeStatus').textContent = '京东扩展已连接'
  bridge.send({ type: 'jd-status-v2', label: $('status').textContent.slice(0, 80) })
})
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

function notify(text, error = false) {
  $('status').textContent = text
  $('status').dataset.error = error
  if (floating && !floating.closed) floating.document.getElementById('live').textContent = text
  bridge.send({ type: 'jd-status-v2', label: text.slice(0, 80) })
}

function stopTask() {
  active?.abort()
  active = null
  $('blocked').hidden = $('cancel').hidden = true
  $('retry').onclick = null
}

async function navigate(page, signal) {
  signal.throwIfAborted()
  $('bridgeStatus').textContent = ''
  $('bridgeHint').hidden = true
  if (bridge.open(page)) return
  $('retry').textContent = '点击继续 · ' + page.label + ' ↗'
  $('blocked').hidden = false
  notify('浏览器拦截了新窗口。请点击继续。', true)
  let opened = false
  $('retry').onclick = () => {
    if (!signal.aborted && bridge.open(page)) {
      opened = true
      $('blocked').hidden = true
    }
  }
  if (!(await waitFor(() => opened, signal, 25000))) throw Error('未打开京东，任务已取消。')
  $('retry').onclick = null
}

function missingBridge() {
  $('bridgeHint').hidden = false
  throw Error('未同步到京东商品，已暂停自动操作。请检查扩展、登录和验证状态，然后重新搜索。')
}

function addRows(rows) {
  const bySku = new Map(items.map((item) => [item.sku, item]))
  for (const row of rows) {
    const prev = bySku.get(row.sku)
    if (!prev) {
      if (bySku.size < 60) bySku.set(row.sku, row)
    } else {
      for (const [key, value] of Object.entries(row)) if (value) prev[key] = value
    }
  }
  items = [...bySku.values()]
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

async function perform(step, signal, next) {
  signal.throwIfAborted()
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
  const page = resolveCommand(step, items)
  if (page.error) throw Error(page.error)
  if (page.action === 'scroll') {
    if (!bridge.connected) {
      if (bridge.page && (next || needsSync)) missingBridge()
      scrollLocal(page.direction, !!bridge.page)
      return 'guide_scroll'
    }
    const delta = await bridge.scroll(page.direction, signal)
    if (delta && live && bridge.page.action === 'search') {
      const rows = await bridge.read(signal, 1800)
      if (rows) addRows(rows)
      render()
    }
    notify(delta ? '京东页面已向' + (delta > 0 ? '下' : '上') + '滚动。' : '已到页面边界或无法继续滚动。')
    return delta ? 'scrolled' : 'boundary'
  }
  if (page.action === 'back') {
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
  detail = page.action === 'detail' ? page : null
  if (page.action === 'home' || page.action === 'search') {
    query = page.query || '羽绒服'
    live = false
    needsSync = page.action === 'search'
    $('examples').hidden = true
    source = needsSync ? '等待京东搜索结果' : '京东公开榜单选款'
    items = needsSync ? [] : shortlist(catalog, query)
  }
  render()
  notify(page.message)
  if (page.action === 'home') {
    await waitFor(() => bridge.connected, signal, 1800)
    return bridge.connected ? 'home_loaded' : 'home_requested'
  }
  const rows = await bridge.read(signal, page.action === 'search' ? 8500 : 4800)
  if (page.action === 'search') {
    if (!rows) {
      if (!next && shortlist(catalog, query).length) {
        $('examples').hidden = false
      }
      source = '未同步京东搜索页'
      render()
      missingBridge()
    }
    items = rows
    needsSync = false
    live = true
    source = '京东搜索页同步'
    render()
    notify('已同步 ' + rows.length + ' 件商品，请按导购页编号选择。')
    return 'search_loaded'
  }
  if (rows) {
    addRows(rows)
    render()
    notify('已读取第 ' + page.index + ' 件商品详情。')
    return 'detail_loaded'
  }
  if (next) missingBridge()
  notify('已请求打开第 ' + page.index + ' 件，未收到详情页回执。')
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

async function run(input) {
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
    const steps = typeof input === 'string' ? plan(input) : input.action ? [input] : voicePlan(input)
    if (
      note &&
      steps.length === 2 &&
      steps[0].action === 'compare' &&
      Object.keys(steps[0]).length === 1 &&
      steps[1].action === 'save'
    )
      steps.shift()
    if (steps.some((step) => ['search', 'compare', 'detail', 'home'].includes(step.action))) {
      selection = []
      note = ''
      $('summary').hidden = true
    }
    for (const [i, step] of steps.entries()) {
      signal.throwIfAborted()
      const label = {
        home: '打开京东',
        search: '搜索商品',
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
    return {
      ok: true,
      steps: completed,
      source,
      count: rows.length,
      products: rows
        .slice(0, 6)
        .map(({ sku, title, price, reviews, shop, specs }) => ({
          sku,
          title: title.slice(0, 50),
          price,
          reviews,
          shop,
          specs: specs.slice(0, 60),
        })),
    }
  } catch (error) {
    if (active === controller) notify(signal.aborted ? '任务已超时。' : error.message, true)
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
  $('title').replaceChildren(document.createTextNode(detail ? '商品详情' : query))
  $('origin').textContent = source + (detail ? ' · 已选中 ' + detail.index + ' 号' : ' · 说编号时请以本页为准')
  $('grid').hidden = $('sync').hidden = !!detail
  $('detail').hidden = $('back').hidden = !detail
  $('detail').replaceChildren()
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
    $('grid').append(
      element('p', 'empty', '请查看京东窗口。安装扩展 2.0 可同步实时商品，未收到结果时不会使用示例替代。'),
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
$('form').onsubmit = (event) => {
  event.preventDefault()
  run($('command').value)
  $('command').value = ''
}
$('back').onclick = () => run({ action: 'back' })
$('sync').onclick = $('bridgeHelp').onclick = () => $('help').showModal()

$('cancel').onclick = () => {
  mic?.cancelQueued()
  stopTask()
  notify('已取消后续步骤。')
}
$('examples').onclick = () => {
  stopTask()
  bridge.reset()
  $('examples').hidden = true
  $('bridgeStatus').textContent = ''
  needsSync = false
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
    floating = await documentPictureInPicture.requestWindow({ width: 370, height: 110 })
    const doc = floating.document
    const link = doc.createElement('link')
    link.rel = 'stylesheet'
    link.href = new URL('./style.css', location.href).href
    doc.head.append(link)
    doc.body.className = 'floating'
    const status = doc.createElement('p')
    status.id = 'live'
    status.textContent = $('status').textContent
    const label = doc.createElement('strong')
    label.textContent = '京东语音助手 · MiniCPM-o 5.5'
    doc.body.append(label, status)
  } catch {
    notify('请在允许画中画的桌面浏览器中开启悬浮窗。', true)
  }
}
function setState(state) {
  const [headline, intro] = {
    idle: ['想看哪一件？', '开启麦克风，说出你的购物指令。'],
    starting: ['请允许使用麦克风', '请在浏览器的权限提示中点击“允许”。'],
    listening: ['我在听，请说', '可以连续说多个步骤，说完稍作停顿。'],
    speaking: ['正在听…', '说完后停顿，助手会自动识别。'],
    processing: ['正在识别…', '下一句话会按顺序处理。'],
  }[state]
  $('inputLevel').hidden = state === 'idle' || state === 'starting'
  if (state !== 'speaking') $('level').value = 0
  if (floating && !floating.closed) floating.document.querySelector('strong').textContent = '京东语音助手 · ' + headline
  $('headline').textContent = headline
  $('intro').textContent = intro
  $('mic').dataset.state = state
  $('mic').setAttribute('aria-pressed', String(!!mic))
  $('micText').textContent = mic ? '停止语音' : '开启语音'
  $('mic').disabled = !mic && !ready
}
function stop() {
  stopTask()
  mic?.close()
  mic = null
  setState('idle')
}
$('mic').onclick = async () => {
  if (mic) {
    stop()
    notify('麦克风已关闭。仍可点击款式或输入文字指令。')
    return
  }
  const input = (mic = new Microphone(run, setState, (message) => {
    if (mic === input) {
      stop()
      notify(typeof message === 'string' ? message : '麦克风已断开，请重新开启。', true)
    }
  }))
  let heardVoice = false
  input.onLevel = (rms) => {
    if (mic !== input) return
    $('level').value = Math.min(1, Math.sqrt(rms / 4500))
    if (input.gate.active) heardVoice = true
  }
  setState('starting')
  notify('如果没有看到授权提示，请在地址栏的站点设置中允许麦克风。')
  try {
    await input.start()
    if (mic !== input) return
    $('device').textContent = input.stream.getAudioTracks()[0].label || '麦克风'
    setTimeout(() => {
      if (mic === input && !heardVoice) $('intro').textContent = '尚未检测到语音，请检查麦克风选择和静音开关。'
    }, 8000)
    notify('麦克风已连接。请说“打开京东”或“搜索羽绒服”，说完稍作停顿。')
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
window.addEventListener('pagehide', stop)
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
  if (!mic) $('intro').textContent = ready ? '开启麦克风，说出你的购物指令。' : '模型未连接，可先点击或输入指令。'
  setTimeout(check, ready ? 15000 : 4000)
}
render()
check()
