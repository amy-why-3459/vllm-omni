// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { cancel, forbidden, fromText, number, INVALID, NO_ACTION, resolveCommand } from './actions.mjs'
import { sites } from './sites.mjs'

const save = /备忘录|保存|下载清单|导出|记下来|记到|写入笔记/
const compare = /对比|比较|比一下|整理|汇总|总结|清单|按价格|排序|最便宜|最贵/
const limit =
  /(?:前|最便宜的?|最贵的?|以内的?|以下的?|找出|挑出|选出|挑选|选|查看|看|这|整理|比较|对比)([零一二三四五六七八九十两\d]+)(?:件|款|个|条|名)/
const price = /([零一二三四五六七八九十百千万两\d.]+)(?:元|块钱|块)?(?:以内|以下|之内|封顶)/
const cap = /(?:不超过|低于|上限为?|最多|预算为?)([零一二三四五六七八九十百千万两\d.]+)(?:元|块钱|块)?/
const reject = (message = NO_ACTION) => {
  throw new Error(message)
}

function addAnalysis(steps, clause) {
  const amount = clause.match(price) || clause.match(cap)
  const count = clause.match(limit) || clause.match(/的([零一二三四五六七八九十两\d]+)(?:件|款|个|条)/)
  const descending = /从高到低|降序|最贵/.test(clause)
  if (!amount && !count && !compare.test(clause) && !save.test(clause)) return false
  const last = steps.at(-1)
  const step = last?.action === 'compare' ? last : { action: 'compare' }
  if (/规格|参数|配置/.test(clause)) step.specs = true
  if (amount) {
    step.maxPrice = number(amount[1])
    if (!(step.maxPrice > 0 && step.maxPrice <= 1e8)) reject('请说清价格上限。')
    step.exclusive = /低于/.test(clause)
  }
  if (count) {
    step.limit = number(count[1])
    if (!(step.limit >= 1 && step.limit <= 60)) reject('每次最多整理 60 件商品。')
  }
  if (!step.limit && /最便宜|最贵/.test(clause)) step.limit = 1
  if (descending || /最便宜|按价格|从低到高|升序|价格排序/.test(clause)) step.sort = descending ? -1 : 1
  if (last !== step) steps.push(step)
  if (save.test(clause)) steps.push({ action: 'save', notes: /备忘录/.test(clause) })
  return true
}

function requestText(text) {
  return text
    .trim()
    .replace(/^(?:(?:请你?|麻烦你?|帮我|给我|我想要?|我要|先|再)\s*)+/, '')
    .replace(/^(?:把|将)\s*([^,。!?、;\n]{1,20}?)\s*打开(?:一下)?/, '打开$1')
}

const browserPrefix =
  /^(?:(?:打开|启动|开启|使用|用|在|进入)\s*(?:一下|一个|个)?\s*)?(?:(?:(?:系统默认|默认|系统|谷歌的?|chrome|edge)\s*)?浏览器|新标签页)(?:里|中|上|后)?[,。!?、;\s]*/i
const aliases = new Map()
for (const [key, site] of sites) {
  for (const name of [site.name, ...(site.aliases || [])]) aliases.set(name.toLowerCase(), key)
}
const names = [...aliases.keys()].map((name) => name.replaceAll('.', '\\.').replace('b站', 'b\\s*站'))
const sitePrefix = new RegExp(
  String.raw`^(?:(?:打开|点开|进入?|访问|前往|切换到|换到|回到|返回|去|上|用|到|在)\s*(?:一下)?\s*)*(${names.join('|')})(?![a-z\d.])(?:的?(?:商城|官方网站|网(?:站)?|官网|首页|主页))*(?:上|里|中)?\s*`,
  'i',
)
const searchPrefix = /^(?:搜索|搜一下|搜一搜|搜|查找|查询|查一下|找一下)(?:一下)?\s*/

function destination(step) {
  if (step?.action === 'browser') return 'browser'
  if (step?.action === 'home' || step?.action === 'search') return step.site
}

// Parse the entire task before executing anything. Never let an ordinal bypass a preceding search.
export function plan(raw, currentSite = 'jd') {
  if (typeof raw !== 'string' || !raw.trim() || raw.length > 256) reject()
  let text = requestText(raw.normalize('NFKC'))
  if (forbidden.test(text.replace(/\s/g, ''))) reject(INVALID)
  if (cancel.test(text.replace(/\s/g, '')) || /[/:=&#%]/.test(text)) reject()
  if (!sites.has(currentSite)) reject()
  if (browserPrefix.test(text)) {
    currentSite = 'baidu'
    text = text.replace(browserPrefix, '').trim()
    if (/^(?:吧|谢谢)?[,。!?、;\s]*$/.test(text)) return [{ action: 'browser' }]
  }
  const steps = []
  const clauses = text
    .replace(/((?:搜|查找|找一下)[^,。!?、;]*?)(?=打开第|点开第|查看第|滑到底部|向下滑|向上滑|回到顶部)/g, '$1,')
    .replace(/(京东|往下翻|向下滑|向上滑)(?=打开第|点开第|查看第|向下滑|向上滑)/g, '$1,')
    .split(
      /[,。!?、;\n]+|然后|接着|再帮我|并且|之后|接下来|并(?=搜|打开|整理|保存|导出|写入|比较)|再(?=搜|打开|比较|整理|保存|点开)/,
    )
  for (let part of clauses) {
    part = requestText(part)
    if (!part) continue
    const site = part.match(sitePrefix)
    if (site) {
      currentSite = aliases.get(site[1].replace(/\s/g, '').toLowerCase())
      part = part
        .slice(site[0].length)
        .replace(/^(?:帮我|请|给我|然后|并)+/, '')
        .trim()
      if (/^(?:看看|一下)?(?:吧|谢谢)?$/.test(part)) {
        steps.push({ action: 'home', site: currentSite })
        continue
      }
      if (!searchPrefix.test(part)) reject()
    }
    const products = sites.get(currentSite).products
    if (searchPrefix.test(part) && !/返回/.test(part)) {
      const term = part.replace(searchPrefix, '').trim()
      if (!term) reject('请说清搜索内容。')
      // A search already navigates to the site. Skip the intermediate homepage
      // and its extension handshake, especially when the user has no extension.
      const last = steps.at(-1)
      if (last && destination(last) === currentSite && !last.keyword) steps.pop()
      if (!products) {
        if (/按价格|价格排序|筛选出|导出清单|保存到备忘录/.test(term)) reject('商品筛选、比较和保存仅支持京东。')
        steps.push({ action: 'search', site: currentSite, keyword: term })
        continue
      }
      const [keyword, extra] = term.split(/(?=把前|按价格|找出|筛选|选出|挑出|比较|对比|整理|保存|导出)/, 2)
      const query = keyword.trim()
      if (!query) reject('请说清搜索的商品。')
      steps.push({ action: 'search', site: currentSite, keyword: query })
      if (extra && !addAnalysis(steps, term.slice(term.indexOf(extra)))) reject()
    } else {
      const match = part.match(
        /^(?:打开|点开|查看)(?:标题)?(?:包含|含有|带有|含)[“「]?(.{1,40}?)[”」]?的(?:那个|那条|结果|视频|文章|商品|那篇|章节|标题)$/u,
      )
      if (match) {
        steps.push({ action: 'find', site: currentSite, term: match[1] })
        continue
      }
      if (products && addAnalysis(steps, part)) continue
      const cmd = fromText(part)
      if (!products && !['detail', 'scroll', 'back', 'inspect'].includes(cmd.action))
        reject('请说出浏览操作，商品筛选、比较和保存仅支持京东。')
      if (cmd.action === 'ignore' || cmd.action === 'blocked') reject()
      steps.push({ ...cmd, site: currentSite })
    }
  }
  // A malformed search must fail before an earlier step can open a window.
  if (steps.some((s) => s.action === 'search' && resolveCommand(s, []).error)) reject('请说清搜索内容。')
  if (!steps.length || steps.length > 10 || steps.slice(0, -1).some((s) => s.action === 'save')) reject()
  return steps
}

// Only the explicit search field treats plain words as a query. Background
// speech still needs a recognized command, even when a site is selected.
export function typedPlan(value, site) {
  const text = value.normalize('NFKC').trim()
  const request = requestText(text)
  if (
    browserPrefix.test(request) ||
    sitePrefix.test(request) ||
    searchPrefix.test(request) ||
    /打开|进入|访问|切换|跳到|定位|搜索|查找|搜|浏览器|查看|读取|刷新|显示|看看|上一页|后退|返回|回到|滑|翻|滚动|比较|对比|排序|选出|找出|筛选|导出|保存|清单|第|付款|下单|取消|忽略/.test(
      text,
    )
  )
    return plan(text, site)
  if (!text || /[,。!?、;\n]/.test(text)) reject()
  return plan('搜索' + text, site)
}

export function voicePlan({ spoken, text }, currentSite = 'jd') {
  if (!spoken || !text || cancel.test(text) || forbidden.test(text)) reject()
  const raw = plan(spoken, currentSite)
  // Only the transcript can authorize a search, a new price constraint or saving.
  // Cross-check each direction and ordinal against the normalized command as well.
  const selectors = (steps) => steps.filter((s) => ['scroll', 'detail', 'find', 'back', 'inspect'].includes(s.action))
  const normalized = plan(text, currentSite)
  const destinations = (steps) =>
    steps
      .map(destination)
      .filter(Boolean)
      .filter((site, i, all) => site !== all[i - 1])
  if (JSON.stringify(destinations(raw)) !== JSON.stringify(destinations(normalized)))
    reject('两次识别的网站不一致，请再说一次。')
  if (
    raw.some((s) => s.action === 'save') !== normalized.some((s) => s.action === 'save') ||
    (raw.at(-1).notes && !normalized.at(-1).notes)
  )
    reject('未确认保存要求，请再说一次。')
  if (JSON.stringify(selectors(raw)) !== JSON.stringify(selectors(normalized)))
    reject('序号或滚动方向不一致，请再说一次。')
  return raw
}

// A title match must be unique in the current snapshot. Never guess on ties.
export function findResult(items, term) {
  const normalize = (value) => value.normalize('NFKC').toLowerCase().replace(/\s+/g, '')
  const needle = normalize(term)
  const matches = items.filter((row) => needle && normalize(row.title).includes(needle))
  if (!matches.length) reject('当前列表里没有匹配的标题，请换个关键词或说编号。')
  if (matches.length > 1) reject('有多个标题匹配，请说清要打开的编号。')
  return items.indexOf(matches[0]) + 1
}

export function selectRows(rows, { maxPrice, exclusive, sort, limit }) {
  let result = rows.slice()
  if (maxPrice || sort) result = result.filter((row) => row.price != null)
  if (maxPrice) result = result.filter((row) => (exclusive ? row.price < maxPrice : row.price <= maxPrice))
  if (sort) result.sort((a, b) => sort * (a.price - b.price))
  return result.slice(0, limit)
}

export function describe(row) {
  return [row.price != null ? '¥' + row.price : '价格未显示', row.reviews || '评价未显示', row.shop, row.specs]
    .filter(Boolean)
    .join(' · ')
}

export function report(query, source, rows, items) {
  const position = (row) => items.findIndex((item) => item.sku === row.sku) + 1
  const priced = rows.filter((row) => row.price != null).sort((a, b) => a.price - b.price)
  const lines = ['京东选购清单 · ' + query, source + ' · 已读取 ' + items.length + ' 件，列出 ' + rows.length + ' 件']
  if (priced.length) {
    const low = priced[0],
      high = priced.at(-1)
    lines.push('已知价格 ¥' + low.price + ' – ¥' + high.price + '，最低价为第 ' + position(low) + ' 件。')
  }
  rows.forEach((row) =>
    lines.push('', position(row) + '. ' + row.title, describe(row), 'https://item.jd.com/' + row.sku + '.html'),
  )
  return lines.join('\n')
}
