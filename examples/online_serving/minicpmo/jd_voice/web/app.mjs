// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { cleanItem, fromSpeech, fromText, resolveCommand, shortlist } from './actions.mjs'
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
let shop,
  pendingPage,
  waitingForSync = false,
  detail = null
const shopOrigins = new Set([
  'https://www.jd.com',
  'https://global.jd.com',
  'https://search.jd.com',
  'https://item.jd.com',
])
let scrollOrigin,
  scrollRequest,
  viewingShop = false
let mic = null,
  controller = null,
  ready = false,
  generation = 0

function notify(text, error = false) {
  $('status').textContent = text
  $('status').dataset.error = error
}
// Request the microphone on the visible page. Only open a window once
// a valid command has produced a concrete JD destination.
function navigate(page) {
  scrollRequest = null
  scrollOrigin = null
  viewingShop = false
  $('bridgeHint').hidden = true
  $('bridgeStatus').textContent = ''
  try {
    if (shop && !shop.closed) {
      shop.location.replace(page.url)
      shop.focus()
    } else {
      const width = Math.max(500, Math.min(1100, Math.floor(screen.availWidth * 0.68)))
      const height = Math.min(screen.availHeight, 900)
      const left = Math.max(0, screen.availWidth - width)
      shop = window.open(page.url, '_blank', `popup,width=${width},height=${height},left=${left},top=24`)
    }
  } catch {
    shop = null
  }
  if (!shop || shop.closed) {
    // Browsers may require a fresh click after asynchronous voice recognition.
    pendingPage = page
    $('retry').textContent = '点击继续 · ' + page.label + ' ↗'
    $('blocked').hidden = false
    notify('已识别“' + page.label + '”。浏览器拦截了新窗口，请点击上方按钮继续。', true)
    return
  }
  viewingShop = true
  pendingPage = null
  $('blocked').hidden = true
  notify(page.message + '。' + (page.action === 'search' ? '请按导购页的编号选款。' : ''))
}
$('retry').onclick = () => {
  if (pendingPage) navigate(pendingPage)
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
    element('p', '', item.description || '京东商品'),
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
    block.append(element('p', 'sku', '京东商品编号 ' + item.sku), open)
    $('detail').append(photo(item, index), block)
    return
  }
  $('title').append(element('small', '', items.length + ' 件'))
  $('grid').replaceChildren()
  if (!items.length) {
    $('grid').append(
      element(
        'p',
        'empty',
        '榜单示例中没有符合条件的款式。请在京东窗口查看实时结果，或说“搜索羽绒服”查看全部示例。',
      ),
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

function scrollPage(command) {
  const remote = viewingShop && shop && !shop.closed
  if (!remote || !scrollOrigin) return scrollLocal(command.direction, !!remote)
  const id = generation
  scrollRequest = { id, direction: command.direction }
  shop.postMessage({ type: 'jd-scroll-v1', id, direction: command.direction }, scrollOrigin)
  notify('已请求京东页面' + command.label + '。')
  setTimeout(() => {
    if (scrollRequest?.id !== id || generation !== id) return
    scrollRequest = null
    $('bridgeStatus').textContent = ''
    notify('京东窗口没有响应。请确认页面已加载并完成验证，再试一次。', true)
  }, 2400)
}

window.addEventListener('message', ({ origin, source, data }) => {
  if (!shop || source !== shop || !shopOrigins.has(origin)) return
  if (viewingShop && data?.type === 'jd-scroll-ready-v1') {
    scrollOrigin = origin
    $('bridgeHint').hidden = true
    $('bridgeStatus').textContent = '京东滚动已连接'
    return
  }
  if (
    data?.type !== 'jd-scroll-result-v1' ||
    origin !== scrollOrigin ||
    !scrollRequest ||
    data.id !== generation ||
    scrollRequest.id !== data.id ||
    ![-1, 0, 1].includes(data.delta)
  )
    return
  const down = ['down', 'bottom'].includes(scrollRequest.direction)
  scrollRequest = null
  if (!data.delta) return notify('京东页面已到' + (down ? '底部' : '顶部') + '，或当前页面无法滚动。')
  notify('京东页面已向' + (data.delta > 0 ? '下' : '上') + '滚动。')
})

function run(command) {
  generation++
  const next = resolveCommand(command, items)
  if (next.error) return notify(next.error, true)
  if (next.action === 'scroll') return scrollPage(next)
  $('bridgeHint').hidden = true
  viewingShop = false
  $('bridgeStatus').textContent = ''
  waitingForSync = next.action === 'search'
  detail = next.action === 'detail' ? next : null
  if (next.action === 'search' || next.action === 'home') {
    query = next.query || '羽绒服'
    items = shortlist(catalog, query)
    source = '京东公开榜单选款'
  }
  render()
  if (next.url) return navigate(next)
  pendingPage = null
  $('blocked').hidden = true
  notify(next.message + '。')
  window.focus()
}

// The optional extension sends public product fields from this popup only.
// Never follow a URL from the message. Rebuild item links from validated SKUs.
window.addEventListener('message', (event) => {
  if (!waitingForSync || !shop || event.origin !== 'https://search.jd.com' || event.source !== shop) return
  const data = event.data
  if (data?.type !== 'jd-voice-results-v1' || data.query !== query || !Array.isArray(data.items)) return
  const rows = data.items.slice(0, 6).map(cleanItem)
  if (!rows.length || !rows.every(Boolean) || new Set(rows.map((row) => row.sku)).size !== rows.length) return
  if (controller || mic?.gate.active) return
  waitingForSync = false
  source = '京东搜索页同步'
  items = rows
  render()
  notify('已同步 ' + rows.length + ' 件商品，请按本页编号说“打开第几件”。')
})
document.querySelectorAll('[data-command]').forEach((btn) => {
  btn.onclick = () => run(fromText(btn.dataset.command))
})
$('form').onsubmit = (event) => {
  event.preventDefault()
  run(fromText($('command').value))
  $('command').value = ''
}
$('back').onclick = () => run({ action: 'back' })
$('sync').onclick = $('bridgeHelp').onclick = () => $('help').showModal()

function setState(state) {
  const [headline, intro] = {
    idle: ['想看哪一件？', '开启麦克风，说出你的购物指令。'],
    starting: ['请允许使用麦克风', '请在浏览器的权限提示中点击“允许”。'],
    listening: ['我在听，请说', '一次说一条指令，说完稍作停顿。'],
    speaking: ['正在听…', '说完后停顿，助手会自动识别。'],
    processing: ['正在识别…', '请等识别完成后再说下一句。'],
  }[state]
  $('inputLevel').hidden = state === 'idle' || state === 'starting'
  if (state !== 'speaking') $('level').value = 0
  $('headline').textContent = headline
  $('intro').textContent = intro
  $('mic').dataset.state = state
  $('mic').setAttribute('aria-pressed', String(!!mic))
  $('micText').textContent = mic ? '停止语音' : '开启语音'
  $('mic').disabled = !mic && !ready
}
async function speech(pcm) {
  const turn = ++generation
  const pending = (controller = new AbortController())
  try {
    const res = await fetch('/api/voice', {
      method: 'POST',
      body: pcm,
      signal: pending.signal,
      headers: { 'Content-Type': 'application/octet-stream' },
    })
    const command = await res.json()
    if (turn !== generation || !mic) return
    if (!res.ok) return notify(command.error || '识别失败，请再说一次。', true)
    run(fromSpeech(command))
  } catch {
    if (turn === generation && mic) notify('无法连接语音服务，请检查连接。', true)
  } finally {
    if (controller === pending) controller = null
  }
}
function stop() {
  generation++
  controller?.abort()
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
  const input = (mic = new Microphone(speech, setState, () => {
    if (mic === input) {
      stop()
      notify('麦克风已断开，请重新开启。', true)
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
    notify('麦克风已连接。请说“打开京东”或“搜索羽绒服”，说完停顿半秒。')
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
    ready = res.ok && (await res.json()).ready === true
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
