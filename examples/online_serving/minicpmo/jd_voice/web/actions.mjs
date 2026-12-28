// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { sites } from './sites.mjs'

export const START = './?mode=start'
export const NO_ACTION = '未识别指令。试试“打开浏览器”或“在京东搜索耳机”。'
export const INVALID = '仅支持浏览和搜索，不能登录、发帖、加购、下单或支付。'
export const forbidden =
  /登录|验证码|密码|发帖|发布评论|发送私信|自动点赞|领券|收藏|加入购物袋|买单|现在买|下单|支付|结算|加购|购物车|购买|付款|转账|确认收货|提交订单|买下|买第|付钱|下个单/
export const cancel = /不要|不用|不想|别|取消|停止|不看|不打开|忽略/
const validKeyword = (q) =>
  !cancel.test(q) && /^[\p{Script=Han}a-zA-Z0-9 .+_-]{1,48}$/u.test(q) && /[\p{Script=Han}a-zA-Z0-9]/u.test(q)

export function number(word) {
  if (/^\d+(\.\d+)?$/.test(word)) return Number(word)
  const digits = '零一二三四五六七八九'
  let total = 0,
    n = 0
  for (const c of word.replaceAll('两', '二')) {
    if (digits.includes(c)) n = digits.indexOf(c)
    else {
      total += (n || 1) * { 十: 10, 百: 100, 千: 1000, 万: 10000 }[c]
      n = 0
    }
  }
  return total + n
}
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
  const field = (v, max) =>
    typeof v === 'string'
      ? v
          .replace(/[\u0000-\u001f]/g, ' ')
          .trim()
          .slice(0, max)
      : ''
  return {
    sku: row.sku,
    price: Number.isFinite(row.price) && row.price > 0 && row.price <= 1e8 ? row.price : null,
    reviews: field(row.reviews, 38),
    shop: field(row.shop, 60),
    specs: field(row.specs, 180),
    image,
    title: field(row.title, 120),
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
    .replace(/(?:一下子|一下|一点点|一点儿|一点|一页|看看|一些|点儿|点|吧|好吗|谢谢|页面|网页|屏幕)+$/, '')
  if (
    /^(?:回到|返回|回|到|滑到|划到|滚到|翻到|滚动到|滑动到)(?:页面|网页)?(?:最上面|最上方|页顶|顶部|顶端|顶)$/.test(
      phrase,
    )
  )
    return 'top'
  if (/^(?:回到|到|滑到|划到|滚到|翻到|滚动到|滑动到)(?:页面|网页)?(?:最下面|最下方|页底|底部|底端|底)$/.test(phrase))
    return 'bottom'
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
  if (
    /^(?:查看|读取|刷新|显示|看看)(?:一下)?(?:当前)?(?:网页|页面|目录|章节|列表|结果|搜索结果)(?:内容|标题)?$/.test(
      text,
    )
  )
    return { action: 'inspect' }
  if (/^(?:(?:返回|回到)(?:上一个?|上次的?)?(?:搜索)?(?:结果)?(?:列表|页面|页)?|上一页|后退)$/.test(text))
    return { action: 'back' }
  if ((text.match(/第/g) || []).length > 1) return { action: 'ignore' }
  if (/最后一(?:件|款|个|条|篇|部|个视频|个结果)/.test(text)) return { action: 'detail', index: -1 }
  const n =
    text.match(/第([0-9]+|[一二三四五六七八九十两]{1,3})(?:件|款|个|号|条|篇|部|章|节|段|商品|视频|结果|羽绒服|$)/) ||
    text.match(/^(?:打开|看看|选择|选|查看)?([0-9]+|[一二三四五六七八九十两]{1,3})(?:号|$)/)
  if (n)
    return {
      action: 'detail',
      index: number(n[1]),
    }
  if (text.includes('第')) return { action: 'ignore' }
  if (/搜索|搜一下|查找|帮我找|搜|羽绒服|羽绒衣|羽绒外套|鹅绒服/.test(text)) {
    const keyword = text.replace(/^.*?(?:搜索|搜一下|查找|帮我找|想看|看看|搜)/, '').replace(/^(一下|一件|京东)/, '')
    return { action: 'search', keyword }
  }
  if (/^(请|帮我|麻烦|请帮我)?(打开|进入|访问|去|回到)?京东(商城|首页|网站|主页)?$/.test(text))
    return { action: 'home' }
  return { action: 'ignore' }
}

export function resolveCommand(command, rows) {
  const { action, index, keyword = '' } = command || {}
  if (typeof keyword !== 'string') return { error: NO_ACTION }
  if (action === 'blocked' || forbidden.test(keyword)) return { error: INVALID }
  if (action === 'browser') return { action, url: START, label: '打开浏览器' }
  const site = command.site ?? 'jd'
  const target = sites.get(site)
  if (!target) return { error: NO_ACTION }
  if (action === 'home') {
    return { action, site, url: target.home, label: '打开' + target.name, message: '已请求打开' + target.name + '首页' }
  }
  if (action === 'search') {
    const q = target.products ? keyword.trim().replace(/羽绒衣|羽绒外套/g, '羽绒服') : keyword.trim()
    if (!validKeyword(q)) return { error: '请输入有效的搜索词，最多 48 个字符。' }
    const url = new URL(target.search)
    url.searchParams.set(target.param, q)
    if (target.products) url.searchParams.set('enc', 'utf-8')
    const label = target.name + '搜索“' + q + '”'
    return { action, site, url: url.href, query: q, label, message: '已请求' + label }
  }
  if (action === 'scroll' && directions.has(command.direction)) {
    return { action, direction: command.direction, label: directions.get(command.direction) }
  }
  if (action === 'back') return { action, label: '返回列表', message: '已回到选款列表' }
  if (action === 'detail') {
    if (!rows.length) return { error: '当前列表为空，请先搜索并同步结果。' }
    if (!Number.isInteger(index) || (index !== -1 && (index < 1 || index > rows.length)))
      return { error: '请说清结果编号，可选 1 到 ' + rows.length + '。' }
    const position = index === -1 ? rows.length : index
    const item = rows[position - 1]
    if (!target.products) {
      if (item?.site !== site || !item.href || target.result(new URL(item.href)) !== item.href)
        return { error: '结果已失效，请重新搜索。' }
      return {
        action,
        site,
        index: position,
        url: item.href,
        item,
        label: '打开第 ' + position + ' 个',
        message: '已请求打开 ' + item.title,
      }
    }
    if (!item || !safeSku(item.sku)) return { error: '当前列表没有该商品，请重新选择。' }
    return {
      action,
      site,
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
  if (!/羽绒服|鹅绒服/.test(query)) return []
  const words = ['波司登', '伯希和', '男款', '女款', '连帽', '长款', '短款', '毛领', '工装', '加厚', '防风', '户外']
  const normalized = query.replace(/男士|男生|男装|男式/, '男款').replace(/女士|女生|女装|女式/, '女款')
  const terms = words.filter((s) => normalized.includes(s))
  return rows.filter((row) => terms.every((s) => (row.title + row.brand + row.description).includes(s)))
}
