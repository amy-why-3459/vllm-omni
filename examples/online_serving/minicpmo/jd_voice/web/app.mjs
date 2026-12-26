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
  lastURL,
  waitingForSync = false,
  detail = null
let mic = null,
  controller = null,
  ready = false,
  generation = 0

function notify(text, error = false) {
  $('status').textContent = text
  $('status').dataset.error = error
}
function reserve() {
  if (shop && !shop.closed) return true
  const width = Math.max(500, Math.min(1100, Math.floor(screen.availWidth * 0.68)))
  shop = window.open(
    './standby.html',
    '_blank',
    'popup,width=' +
      width +
      ',height=' +
      Math.min(screen.availHeight, 900) +
      ',left=' +
      Math.max(0, screen.availWidth - width) +
      ',top=24',
  )
  return !!shop
}
function navigate(url) {
  lastURL = url
  try {
    if ((!shop || shop.closed) && !(navigator.userActivation.isActive && reserve())) return false
    shop.location.replace(url)
    shop.focus()
    $('retry').hidden = true
    return true
  } catch {
    shop = null
    return false
  }
}
function showBlocked() {
  notify('京东窗口已关闭或被浏览器拦截。请允许弹窗，点击下方按钮继续。', true)
  $('retry').hidden = false
}
$('retry').onclick = () => {
  if (!reserve()) return showBlocked()
  if (lastURL && !navigate(lastURL)) return showBlocked()
  $('retry').hidden = true
  notify('已请求打开新窗口，请在京东完成验证。')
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
function run(command) {
  generation++
  const next = resolveCommand(command, items)
  if (next.error) return notify(next.error, true)
  waitingForSync = next.action === 'search'
  detail = next.action === 'detail' ? next : null
  if (next.action === 'search' || next.action === 'home') {
    query = next.query || '羽绒服'
    items = shortlist(catalog, query)
    source = '京东公开榜单选款'
  }
  render()
  if (next.url && !navigate(next.url)) return showBlocked()
  notify(next.message + '。' + (next.action === 'search' ? '当前编号按本页榜单选款排列。' : ''))
  if (next.action === 'back') {
    $('retry').hidden = true
    window.focus()
  }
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
$('sync').onclick = () => $('help').showModal()

function setState(state) {
  const [headline, intro] = {
    idle: ['想看哪一件？', '开启麦克风，说出你的购物指令。'],
    starting: ['正在连接麦克风', '请在浏览器中允许使用麦克风。'],
    listening: ['我在听，请说', '一次说一条指令，说完稍作停顿。'],
    speaking: ['正在听…', '说完后停顿，助手会自动识别。'],
    processing: ['正在识别…', '请等识别完成后再说下一句。'],
  }[state]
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
  setState('starting')
  if (!reserve()) showBlocked()
  else {
    window.focus()
    notify('京东将在新窗口打开。说“打开京东”开始，随时可以停止语音。')
  }
  try {
    await input.start()
  } catch (e) {
    if (mic !== input) return
    stop()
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
