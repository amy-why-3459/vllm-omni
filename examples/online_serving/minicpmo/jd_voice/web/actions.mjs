// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export const HOME = 'https://www.jd.com/'
export const SEARCH = 'https://search.jd.com/Search'
export const NO_ACTION = '没有执行操作。可以说“搜索羽绒服”“向下滑”或“打开第二件”。'
export const INVALID = '只能浏览商品，不能加购、下单或支付。'
const forbidden = /下单|支付|结算|加购|购物车|购买|付款|转账|确认收货|提交订单|买下|买第|付钱|下个单/
const cancel = /不要|不用|不想|别|取消|停止|不看|不打开|忽略/
const numbers = '零一二三四五六七八九十'
const safeSku = (sku) => typeof sku === 'string' && /^\d{5,18}$/.test(sku)

export function cleanItem(row) {
  if (!row || !safeSku(row.sku) || typeof row.title !== 'string' || !row.title.trim()) return null
  let image = ''
  try {
    const url = new URL(row.image)
    if (
      url.protocol === 'https:' &&
      /^img\d+\.360buyimg\.com$/.test(url.hostname) &&
      !url.port &&
      !url.username &&
      !url.password
    )
      image = url.href
  } catch {
    /* Keep the text and SKU if the photo is missing. */
  }
  return {
    sku: row.sku,
    image,
    title: row.title.trim().slice(0, 100),
    brand: typeof row.brand === 'string' ? row.brand.slice(0, 24) : '',
    description: typeof row.description === 'string' ? row.description.slice(0, 48) : '',
  }
}

const directions = new Map([
  ['down', '向下滑'],
  ['up', '向上滑'],
  ['top', '回到顶部'],
  ['bottom', '滑到底部'],
])

function scrollDirection(text) {
  const phrase = text
    .replace(/^(?:请|麻烦|帮我|给我|再|继续|把页面|页面|屏幕)+/, '')
    .replace(/(?:一下子|一下|一点点|一点儿|一点|一页|看看|一些|点儿|点|吧|好吗|谢谢)+$/, '')
  if (/^(?:回到|返回|回|到|滑到|划到|滚到|翻到)(?:最上面|最上方|页顶|顶部|顶端|顶)$/.test(phrase)) return 'top'
  if (/^(?:回到|到|滑到|划到|滚到|翻到)(?:最下面|最下方|页底|底部|底端|底)$/.test(phrase)) return 'bottom'
  const match =
    phrase.match(/^(?:向|往|朝)?([上下])(?:滑|划|翻|滚)(?:动|页|屏|一屏|一滑)?$/) ||
    phrase.match(/^(?:向|往|朝)([上下])(?:看|拉|走)?$/) ||
    phrase.match(/^(?:翻|滑|滚动|划)(?:向|往)([上下])$/)
  if (match) return match[1] === '下' ? 'down' : 'up'
}

export function fromText(raw) {
  if (typeof raw !== 'string' || raw.length > 64) return { action: 'ignore' }
  const text = raw.normalize('NFKC').replace(/[\s。，、！!?？]/gu, '')
  if (forbidden.test(text)) return { action: 'blocked' }
  if (cancel.test(text) || /[/:=&#%]/u.test(text)) return { action: 'ignore' }
  const direction = scrollDirection(text)
  if (direction) return { action: 'scroll', direction }
  if (/返回|回到列表|上一页/.test(text)) return { action: 'back' }
  if ((text.match(/第/g) || []).length > 1) return { action: 'ignore' }
  if (/最后一[件款个条]/.test(text)) return { action: 'detail', index: -1 }
  const n =
    text.match(/第([0-9]+|[一二三四五六七八九十两])(?:件|款|个|号|条|商品|羽绒服|$)/) ||
    text.match(/^(?:打开|看看|选择|选|查看)?([0-9]+|[一二三四五六七八九十两])(?:号|$)/)
  if (n)
    return {
      action: 'detail',
      index: n[1] === '两' ? 2 : numbers.includes(n[1]) ? numbers.indexOf(n[1]) : Number(n[1]),
    }
  if (text.includes('第')) return { action: 'ignore' }
  if (/羽绒服|羽绒衣|羽绒外套|鹅绒服/.test(text)) {
    const keyword = text
      .replace(/^.*?(?:搜索|搜一下|查找|帮我找|想看|看看|搜)/, '')
      .replace(/^(一下|一件|京东)/, '')
    return { action: 'search', keyword }
  }
  if (/^(请|帮我|麻烦|请帮我)?(打开|进入|访问|去|回到)?京东(商城|首页|网站|主页)?$/.test(text))
    return { action: 'home' }
  return { action: 'ignore' }
}

// Both fields come from the same utterance. Reject unsafe wording and index conflicts.
export function fromSpeech({ spoken, text }) {
  if (!spoken || typeof spoken !== 'string' || cancel.test(spoken)) return { action: 'ignore' }
  if (forbidden.test(spoken)) return { action: 'blocked' }
  const raw = fromText(spoken)
  const normalized = fromText(text)
  if (raw.action === 'scroll' || normalized.action === 'scroll') {
    if (raw.direction !== normalized.direction) return { action: 'ignore' }
    return normalized
  }
  if (normalized.action === 'detail' && (raw.action !== 'detail' || raw.index !== normalized.index))
    return { action: 'ignore' }
  if (raw.action === 'detail' && normalized.action !== 'detail') return { action: 'ignore' }
  if (normalized.action === 'home' && !spoken.includes('京东')) return { action: 'ignore' }
  return normalized
}

export function resolveCommand(command, rows) {
  const { action, index, keyword = '' } = command || {}
  if (typeof keyword !== 'string') return { error: NO_ACTION }
  if (action === 'blocked' || forbidden.test(keyword)) return { error: INVALID }
  if (action === 'scroll' && directions.has(command.direction)) {
    return { action, direction: command.direction, label: directions.get(command.direction) }
  }
  if (action === 'home') return { action, url: HOME, label: '打开京东', message: '已请求打开京东首页' }
  if (action === 'search') {
    const q = keyword.trim().replace(/羽绒衣|羽绒外套/g, '羽绒服')
    if (cancel.test(q) || !/^[\p{Script=Han}a-zA-Z0-9\s]{1,32}$/u.test(q) || !/羽绒服|鹅绒服/.test(q))
      return { error: '这个演示只支持搜索羽绒服，请试试“搜索羽绒服”。' }
    const url = new URL(SEARCH)
    url.searchParams.set('keyword', q)
    url.searchParams.set('enc', 'utf-8')
    return { action, url: url.href, query: q, label: '搜索' + q, message: '已请求京东搜索“' + q + '”' }
  }
  if (action === 'back') return { action, label: '返回列表', message: '已回到选款列表' }
  if (action === 'detail') {
    if (!rows.length) return { error: '当前列表为空，请先搜索羽绒服。' }
    if (!Number.isInteger(index) || (index !== -1 && (index < 1 || index > rows.length)))
      return { error: '请说清商品编号，可选 1 到 ' + rows.length + '。' }
    const position = index === -1 ? rows.length : index
    const item = rows[position - 1]
    if (!item || !safeSku(item.sku)) return { error: '当前列表没有该商品，请重新选择。' }
    return {
      action,
      index: position,
      url: 'https://item.jd.com/' + item.sku + '.html',
      item,
      label: '打开第 ' + position + ' 件',
      message: '已选中 ' + position + ' 号 · ' + item.title,
    }
  }
  return { error: NO_ACTION }
}

// Keep the displayed shortlist stable until an explicit new search.
export function shortlist(rows, query) {
  const words = [
    '波司登',
    '伯希和',
    '男款',
    '女款',
    '连帽',
    '长款',
    '短款',
    '毛领',
    '工装',
    '加厚',
    '防风',
    '户外',
  ]
  const normalized = query.replace(/男士|男生|男装|男式/, '男款').replace(/女士|女生|女装|女式/, '女款')
  const terms = words.filter((s) => normalized.includes(s))
  return rows.filter((row) => terms.every((s) => (row.title + row.brand + row.description).includes(s)))
}
