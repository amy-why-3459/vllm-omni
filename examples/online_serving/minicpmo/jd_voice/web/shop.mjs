// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { cleanItem, resolveCommand } from './actions.mjs'
import { Microphone } from './voice.mjs'
import { BrowserWindow } from './browser.mjs'
import { initial, intent, shortlistFor, ask, explain, labelFor, speechText } from './shopping.mjs'

const $ = (id) => document.getElementById(id)
const el = (tag, css, text) => {
  const node = document.createElement(tag)
  if (css) node.className = css
  if (text != null) node.textContent = text
  return node
}
function link(text, url) {
  const a = el('a', '', text)
  a.href = url
  a.target = '_blank'
  a.rel = 'noopener noreferrer'
  return a
}
function button(text, action) {
  const btn = el('button', '', text)
  btn.onclick = action
  return btn
}
const bridge = new BrowserWindow(() => {}, { tab: true })
const catalog = (await (await fetch('./products.json')).json()).map(cleanItem).filter(Boolean)
let state = initial(),
  rows = [],
  shown = [],
  comparison = [],
  origin = '',
  source = '',
  active,
  mic,
  ready = false,
  offlineVoice = false,
  playback
const greeting = '想买什么？告诉我品类就行。我会先找几款，再和你一起挑。'
let lastAnswer = ''
function message(who, text) {
  const turn = el('div', 'turn ' + who)
  if (who === 'assistant') turn.append(el('small', '', '京东选购助手'))
  turn.append(el('p', '', text))
  $('chat').append(turn)
  if ($('chat').childElementCount > 36) $('chat').firstElementChild.remove()
  $('chat').scrollTop = $('chat').scrollHeight
  return turn
}
function status(text) {
  $('status').textContent = text
}
function controls() {
  $('stop').hidden = !active && !playback
  $('listen').disabled = !mic && !ready
  $('listen').setAttribute('aria-pressed', String(!!mic))
  $('listen').querySelector('b').textContent = mic ? '结束语音' : '开启语音'
}
function silence() {
  playback?.abort()
  playback = null
  controls()
}
function speak(text, turn) {
  silence()
  if ($('read').getAttribute('aria-pressed') !== 'true') return
  const controller = (playback = new AbortController())
  const { signal } = controller
  const done = () => {
    delete turn.dataset.speaking
    if (playback === controller) {
      playback = null
      controls()
    }
  }
  signal.onabort = done
  controls()
  const fallback = () => {
    if (signal.aborted) return
    const voice = window.speechSynthesis?.getVoices().find((v) => v.localService && /^zh[-_]/i.test(v.lang))
    if (!voice) {
      status('没有可用的本地中文语音，已显示文字回复。')
      done()
      return
    }
    const u = new SpeechSynthesisUtterance(text)
    u.voice = voice
    u.lang = voice.lang
    u.onend = u.onerror = done
    turn.dataset.speaking = 'true'
    signal.addEventListener('abort', () => speechSynthesis.cancel(), { once: true })
    speechSynthesis.speak(u)
  }
  if (!offlineVoice) return queueMicrotask(fallback)
  fetch('/api/speech', { method: 'POST', headers: { 'Content-Type': 'text/plain' }, body: speechText(text), signal })
    .then(async (response) => {
      if (!response.ok) throw Error()
      const audio = new Audio()
      const blob = await response.blob()
      signal.throwIfAborted()
      const url = URL.createObjectURL(blob)
      const finish = () => {
        URL.revokeObjectURL(url)
        done()
      }
      signal.addEventListener(
        'abort',
        () => {
          audio.pause()
          finish()
        },
        { once: true },
      )
      audio.onended = finish
      audio.onerror = finish
      audio.src = url
      try {
        await audio.play()
        if (!signal.aborted) turn.dataset.speaking = 'true'
      } catch {
        URL.revokeObjectURL(url)
        fallback()
      }
    })
    .catch(fallback)
}
function reply(text) {
  lastAnswer = text
  const turn = message('assistant', text)
  speak(text, turn)
}
function choices(labels) {
  $('choices').replaceChildren(...labels.map((v) => button(v, () => submit(v))))
}
function card(row, index, selected, preview = false) {
  const node = el('article', 'card' + (selected ? ' picked' : ''))
  node.dataset.sku = row.sku
  const photo = el('div', 'photo')
  if (row.image) {
    const img = el('img')
    img.alt = row.title
    img.referrerPolicy = 'no-referrer'
    img.onerror = () => photo.replaceChildren(el('s', '', '暂无图片'))
    img.src = row.image
    photo.append(img)
  } else photo.append(el('s', '', '暂无图片'))
  const badge = el('span', 'badge', preview ? '榜单示例' : index + 1 + ' 号' + (selected ? ' · 入选' : ''))
  const info = el('div', 'info')
  info.append(el('h3', '', preview ? row.brand : labelFor(row).replace('，', ' · ')))
  const name = el('div', 'description', row.title)
  name.title = row.title
  info.append(name)
  const attrs = el('div', 'attributes')
  for (const tag of [...new Set([...(row.matches || []), ...(row.tags || [row.description])])].slice(0, 5))
    attrs.append(el('span', row.matches?.includes(tag) ? 'on' : '', tag))
  info.append(attrs)
  if (row.specs) info.append(el('div', 'description', row.specs))
  if (row.reviews) info.append(el('div', 'description', row.reviews))
  const price = el('div', 'price')
  price.append(
    el('strong', row.price ? '' : 'unknown', row.price ? '¥' + row.price : state.budget ? '预算待核实' : '价格未显示'),
    link('去京东 ↗', 'https://item.jd.com/' + row.sku + '.html'),
  )
  info.append(price)
  node.append(photo, info, badge)
  return node
}
function render(text = '', selected = [], kind = '选购建议') {
  const welcome = !state.product
  $('kicker').textContent = welcome ? '我的选购清单' : origin || (kind === '正在查找' ? '正在找款' : '选购清单')
  $('title').textContent = welcome
    ? '今天想买点什么？'
    : state.product + (shown.length ? ' · ' + shown.length + ' 款候选' : '')
  const tags = [...state.wants, ...state.extra, ...state.avoid.map((v) => '排除' + v)]
  if (state.budget) tags.push((state.strict ? '低于 ¥' : '最高 ¥') + state.budget)
  if (state.anyPrice) tags.push('预算不限')
  $('needs').replaceChildren(...tags.map((t) => el('span', 'on', t)))
  $('actions').replaceChildren()
  const result = $('results')
  result.replaceChildren()
  const grid = el('div', 'cards')
  if (welcome) {
    const head = el('div', 'welcome')
    head.append(
      el('b', '', '先说想买什么，细节慢慢补。'),
      el('p', '', '试试“我想买件羽绒服”，再告诉我给谁穿、在哪穿。'),
    )
    result.append(head)
    for (const i of [0, 2, 1]) grid.append(card(catalog[i], i, false, true))
    $('origin').textContent = '示例来自京东公开榜单。自动找款优先使用可用的公开榜单，其他品类连接京东搜索。'
  } else {
    shown.forEach((r, i) => grid.append(card(r, i, selected.includes(i + 1))))
    $('origin').textContent =
      origin === '京东公开榜单'
        ? '商品来自京东公开榜单，已按标题和商品编号去重。款式以商品页为准。'
        : origin === '榜单示例'
          ? '本地榜单示例，仅供体验，不代表实时在售。'
          : '实际价格、规格和库存以京东商品页为准。'
    if (shown.length > 1) $('actions').append(button('比较前两款', () => submit('比较前两款')))
    if (shown.length > 2) $('actions').append(button('三款一起比', () => submit('比较这三款')))
    if (lastAnswer && text)
      $('actions').append(
        button('再听一次', () => {
          $('read').setAttribute('aria-pressed', 'true')
          $('read').querySelector('span').textContent = '朗读开'
          speak(lastAnswer, $('chat').lastElementChild)
        }),
      )
    const page = resolveCommand(
      { action: 'search', site: 'jd', keyword: [state.product, ...state.wants].join(' ').slice(0, 48) },
      [],
    )
    if (!page.error) $('actions').append(link('在京东搜索 ↗', page.url))
    if (!rows.length) $('actions').append(button('重新查找', () => submit('直接找', true)))
  }
  if (grid.childElementCount) result.append(grid)
  if (text) {
    const advice = el('div', 'advice')
    advice.append(el('b', '', kind), el('p', '', text))
    result.append(advice)
  }
}
function stop() {
  active?.abort()
  active = null
  silence()
  mic?.cancelQueued()
  status('已停止当前任务。可以继续说新的需求。')
}
function reset() {
  stop()
  bridge.reset()
  state = initial()
  rows = []
  shown = []
  comparison = []
  source = origin = lastAnswer = ''
  $('chat').replaceChildren()
  message('assistant', greeting)
  choices(['我想买件羽绒服', '帮我选耳机', '找一台显示器'])
  render()
  status('可直接打字，也可以开启语音。')
}
async function search(signal) {
  const useRanking = state.product === '羽绒服' && source === 'auto'
  if (source === 'example') {
    if (state.product !== '羽绒服') throw Error('榜单示例只有羽绒服。请切换到自动找款，搜索其他商品。')
    return { rows: catalog, origin: '榜单示例' }
  }
  if (useRanking) {
    const response = await fetch('/api/ranking', { signal })
    if (!response.ok) throw Error('暂时读不到公开榜单。可以切换到京东搜索，或选择榜单示例。')
    const data = await response.json()
    return { rows: data.items.map(cleanItem).filter(Boolean), origin: '京东公开榜单' }
  }
  const page = resolveCommand(
    { action: 'search', site: 'jd', keyword: [state.product, ...state.wants].join(' ').slice(0, 48) },
    [],
  )
  if (page.error) throw Error(page.error)
  if (!bridge.installed) throw Error('请安装扩展 3.0，在本机 7867 端口刷新后重新查找。也可以点“在京东搜索”自行浏览。')
  if (!(await bridge.open(page, signal))) throw Error('浏览器拦截了搜索窗口。请允许弹窗后点击重新查找。')
  const data = await bridge.read(signal)
  if (!data?.length) throw Error('未收到商品列表。请检查京东页是否要求登录或验证，手动完成后再查找。')
  return { rows: data, origin: '京东搜索' }
}
function clarify(question) {
  state.asked++
  state.lastQuestion = question
  reply(question)
  choices(
    state.product === '羽绒服'
      ? ['男款，通勤穿', '女款，想要轻薄', '直接推荐']
      : ['预算五百以内', '预算不限', '直接推荐'],
  )
}
async function handle(event, force = false) {
  if (!event.spoken?.trim()) return { ok: false, error: 'empty' }
  if (active) active.abort()
  silence()
  const control = (active = new AbortController())
  const { signal } = control
  controls()
  let turn,
    pendingQuestion = ''
  try {
    turn = intent(state, event)
    if (turn.reset) {
      reset()
      return { ok: true, steps: ['reset'] }
    }
    if (turn.stop) {
      stop()
      return { ok: true, steps: ['stopped'] }
    }
    message('user', event.spoken)
    if (turn.needProduct) {
      reply('想买哪类商品？比如羽绒服、显示器或耳机。')
      return { ok: true, steps: ['ask_product'], question: lastAnswer }
    }
    const refresh = force || turn.change || source !== $('source').value || !rows.length
    // Resolve spoken card numbers before re-ranking. A follow-up like
    // "which of 1 and 3 is warmer?" must keep both original SKU bindings.
    if (!refresh && turn.compare) {
      if (!turn.selected.length && turn.samePair && comparison.length) turn.selected = comparison
      const updated = shortlistFor(turn.state, shown)
      if (updated.length !== shown.length) throw Error('新条件会改变候选清单，请先更新条件，再按新编号比较。')
      shown = shown.map((row) => updated.find((item) => item.sku === row.sku))
    } else comparison = []
    state = turn.state
    if (refresh) {
      source = $('source').value
      rows = []
      shown = []
      origin = ''
      bridge.reset()
      lastAnswer = ''
      choices([])
      render('我在查找' + state.product + '，可以继续告诉我用途和预算。', [], '正在查找')
      status('正在查找商品…')
      // Start navigation in the user gesture. A slow search must not delay the first question.
      const pending = search(signal)
      if (turn.change && !state.wants.length && !state.avoid.length) {
        pendingQuestion = ask(turn, [])
        if (pendingQuestion) clarify(pendingQuestion)
      }
      const data = await pending
      signal.throwIfAborted()
      rows = data.rows
      origin = data.origin
      if (!rows.length) throw Error('没有读到可用商品。请切换来源后重试。')
    }
    if (!turn.compare || refresh) shown = shortlistFor(state, rows)
    const question = pendingQuestion || ask(turn, rows)
    let selected = [],
      kind = '选购建议'
    if (question) {
      kind = '再确认一下'
      if (!pendingQuestion) clarify(question)
    } else {
      const answer = explain(turn, shown)
      selected = answer.indexes
      if (answer.error) {
        reply(answer.say)
        render(answer.say, [], '需要确认')
        status('可以调整偏好或更换商品。')
        return { ok: false, error: answer.error }
      }
      if (turn.compare) comparison = selected
      kind = turn.compare ? '横向对比' : '选购建议'
      reply(answer.say)
      choices(
        state.product === '羽绒服'
          ? ['更想要户外保暖', '更喜欢休闲款', '比较前两款']
          : ['预算不限', '比较前两款', '重新选'],
      )
    }
    render(lastAnswer, selected, kind)
    status(mic ? '麦克风已开启，随时可以补充需求。' : '可继续补充偏好，或指定要比较的编号。')
    return {
      ok: true,
      steps: [question ? 'clarify' : turn.compare ? 'compare' : 'recommend'],
      product: state.product,
      wants: state.wants,
      budget: state.budget,
      source: origin,
      question,
      count: shown.length,
      items: shown.map(({ title, price }) => ({ title: title.slice(0, 60), price })),
    }
  } catch (e) {
    if (signal.aborted) return { ok: false, error: 'cancelled' }
    const text = e instanceof TypeError ? '暂时无法连接数据源，请稍后重新查找。' : e.message
    const question = pendingQuestion || (turn?.state && !rows.length ? ask(turn, []) : '')
    if (!pendingQuestion) {
      if (question) clarify(question)
      else reply(text)
    }
    if (question) message('notice', text)
    render(text, [], '需要确认')
    status('未继续执行，可调整需求后重试。')
    return { ok: false, question, error: text.slice(0, 160) }
  } finally {
    if (active === control) active = null
    controls()
  }
}
function submit(spoken, force = false) {
  mic?.cancelQueued()
  return handle({ spoken }, force)
}
$('form').onsubmit = (e) => {
  e.preventDefault()
  const s = $('message').value
  $('message').value = ''
  submit(s)
}
$('source').onchange = () => {
  if (state.product) submit('直接找', true)
}
$('read').onclick = () => {
  const enabled = $('read').getAttribute('aria-pressed') !== 'true'
  $('read').setAttribute('aria-pressed', String(enabled))
  $('read').querySelector('span').textContent = enabled ? '朗读开' : '朗读关'
  if (!enabled) silence()
}
$('stop').onclick = stop
$('reset').onclick = reset
function disconnect() {
  stop()
  mic?.close()
  mic = null
  controls()
  status('麦克风已关闭。')
}
$('listen').onclick = async () => {
  if (mic) return disconnect()
  silence()
  const input = (mic = new Microphone(
    handle,
    () => status('正在聆听，可以直接说你想买什么。'),
    (msg) => {
      if (mic !== input) return
      disconnect()
      status(typeof msg === 'string' ? msg : '语音会话已结束。')
    },
    stop,
    { shopping: true },
  ))
  input.onLevel = (level) => {
    for (const [i, b] of [...$('meter').children].entries())
      b.style.height = 4 + Math.min(1, level / 3000) * [6, 13, 20, 13, 6][i] + 'px'
  }
  controls()
  status('正在连接麦克风…')
  try {
    await input.start()
  } catch {
    if (mic === input) {
      disconnect()
      status('无法启动语音，请检查麦克风权限和模型服务。')
    }
  }
}
window.addEventListener('pagehide', () => {
  disconnect()
  bridge.reset()
})
async function health() {
  try {
    const response = await (await fetch('/api/status', { signal: AbortSignal.timeout(4500) })).json()
    ready = response.ready
    offlineVoice = response.shopSpeech
  } catch {
    ready = false
  }
  $('health').textContent = ready ? '模型就绪' : '文字模式'
  $('health').dataset.ready = ready
  $('extension').hidden = bridge.installed
  controls()
  setTimeout(health, ready ? 15000 : 4000)
}
reset()
health()
