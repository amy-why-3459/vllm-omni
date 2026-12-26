// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { cancel, forbidden, fromText, number, INVALID, NO_ACTION, resolveCommand } from './actions.mjs'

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

// Parse the entire task before executing anything. Never let an ordinal bypass a preceding search.
export function plan(raw) {
  if (typeof raw !== 'string' || !raw.trim() || raw.length > 256) reject()
  const text = raw.normalize('NFKC').trim()
  if (forbidden.test(text.replace(/\s/g, ''))) reject(INVALID)
  if (cancel.test(text.replace(/\s/g, '')) || /[/:=&#%]/.test(text)) reject()
  const steps = []
  const clauses = text
    .replace(/(京东(?:商城|首页)?)(?=搜|查找)/g, '$1,')
    .replace(/((?:搜|查找|找一下)[^,。!?、;]*?)(?=打开第|点开第|查看第|滑到底部|向下滑|向上滑|回到顶部)/g, '$1,')
    .replace(/(京东|往下翻|向下滑|向上滑)(?=打开第|点开第|查看第|向下滑|向上滑)/g, '$1,')
    .split(
      /[,。!?、;\n]+|然后|接着|再帮我|并且|之后|接下来|并(?=打开|整理|保存|导出|写入|比较)|再(?=搜|打开|比较|整理|保存|点开)/,
    )
  for (let part of clauses) {
    part = part.trim().replace(/^(?:请|麻烦|帮我|给我|再|在)+/, '')
    if (!part) continue
    const search = part.match(/^(?:京东)?(?:搜索|搜一下|搜|查找|找一下)(?:一下)?(.+)$/)
    if (search && !/返回/.test(part)) {
      const [keyword, extra] = search[1].split(/(?=把前|按价格|找出|筛选|选出|挑出|比较|对比|整理|保存|导出)/, 2)
      const query = keyword.trim()
      if (!query) reject('请说清搜索的商品。')
      steps.push({ action: 'search', keyword: query })
      if (extra && !addAnalysis(steps, part.slice(part.indexOf(extra)))) reject()
    } else if (!addAnalysis(steps, part)) {
      const cmd = fromText(part)
      if (cmd.action === 'ignore' || cmd.action === 'blocked') reject()
      steps.push(cmd)
    }
  }
  // A malformed search must fail before an earlier step can open a window.
  if (steps.some((s) => s.action === 'search' && resolveCommand(s, []).error)) reject('请说清搜索的商品。')
  if (!steps.length || steps.length > 10 || steps.slice(0, -1).some((s) => s.action === 'save')) reject()
  return steps
}

export function voicePlan({ spoken, text }) {
  if (!spoken || !text || cancel.test(text) || forbidden.test(text)) reject()
  const raw = plan(spoken)
  // Only the transcript can authorize a search, a new price constraint or saving.
  // Cross-check each direction and ordinal against the normalized command as well.
  const selectors = (steps) => steps.filter((s) => s.action === 'scroll' || s.action === 'detail')
  const normalized = plan(text)
  if (
    raw.some((s) => s.action === 'save') !== normalized.some((s) => s.action === 'save') ||
    (raw.at(-1).notes && !normalized.at(-1).notes)
  )
    reject('未确认保存要求，请再说一次。')
  if (JSON.stringify(selectors(raw)) !== JSON.stringify(selectors(normalized)))
    reject('序号或滚动方向不一致，请再说一次。')
  return raw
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
