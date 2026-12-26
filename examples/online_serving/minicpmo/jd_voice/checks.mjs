// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { cleanItem, fromText, resolveCommand, shortlist } from './web/actions.mjs'
import { AudioQueue, SpeechGate } from './web/voice.mjs'
import { plan, voicePlan, selectRows, report } from './web/tasks.mjs'
import { matches, readRows, waitFor } from './web/browser.mjs'

const items = JSON.parse(readFileSync(new URL('./web/products.json', import.meta.url))).map(cleanItem)
const select = (text, rows = items) => resolveCommand(fromText(text), rows)

test('home and search use fixed HTTPS destinations', () => {
  assert.equal(select('请帮我打开京东').url, 'https://www.jd.com/')
  const u = new URL(select('帮我搜一下羽绒服').url)
  assert.equal(u.origin + u.pathname, 'https://search.jd.com/Search')
  assert.equal(u.searchParams.get('keyword'), '羽绒服')
  assert.equal(select('返回搜索结果').action, 'back')
})

test('ordinals always refer to the current snapshot', () => {
  assert.equal(items.length, 6)
  for (const [i, c] of Array.from('一二三四五六').entries()) {
    assert.equal(select('点开第' + c + '件羽绒服的详情').url, 'https://item.jd.com/' + items[i].sku + '.html')
  }
  const rows = shortlist(items, '女士羽绒服')
  assert.equal(rows.length, 2)
  assert.equal(select('打开第一件', rows).item.sku, items[1].sku)
  assert.equal(select('２号', rows).item.sku, items[5].sku)
  assert.equal(select('打开最后一件', rows).index, 2)
  assert.ok(select('打开第三个', rows).error)
  assert.ok(select('看看最后一件', []).error)
})

test('no orders, untrusted URL, invalid index or conflicting recognition', () => {
  for (const phrase of [
    '买下第一件',
    '付款',
    '下单',
    '不要打开第二件',
    '别打开京东',
    '打开第零件',
    '打开第七件',
    '第十一件羽绒服',
    '第一个和第二个',
    'https://example.org/羽绒服',
    '现在几点',
  ])
    assert.equal(select(phrase).url, undefined, phrase)
  for (const spoken of ['打开第三件', '别打开第二件', '买下第二件', '提交订单', '今天天气', ''])
    assert.throws(() => voicePlan({ spoken, text: '打开第二件' }))
  assert.equal(voicePlan({ spoken: '打开第二件羽绒服的详情', text: '打开第二件' })[0].index, 2)
  assert.ok(resolveCommand({ action: 'checkout' }, items).error)
})

test('external cards cannot control destinations', () => {
  assert.equal(cleanItem({ title: 'x', sku: '12345/?key=1' }), null)
  const row = cleanItem({
    title: 'example',
    sku: '121212',
    image: 'https://img14.360buyimg.com.example.com/img.jpg',
    url: 'https://example.com',
  })
  assert.equal(row.image, '')
  assert.equal(select('第一件', [row]).url, 'https://item.jd.com/121212.html')
})

test('speech gate discards silence and isolated clicks and bounds recording', () => {
  const gate = new SpeechGate()
  const quiet = new Int16Array(1600),
    loud = new Int16Array(1600).fill(4000)
  for (let i = 0; i < 20; i++) assert.equal(gate.push(i === 5 ? loud : quiet), undefined)
  gate.push(loud)
  gate.push(loud)
  assert.ok(gate.active)
  for (let i = 0; i < 7; i++) assert.equal(gate.push(quiet), undefined)
  assert.equal(gate.push(quiet).length, 13 * 1600)
  assert.ok(!gate.active)
  for (let i = 0; i < 299; i++) assert.equal(gate.push(loud), undefined)
  assert.throws(() => gate.push(loud), /30 秒/)
})

test('scroll directions, destinations and spoken variants do not navigate', () => {
  for (const [phrase, direction] of [
    ['向下滑', 'down'],
    ['往下划一点', 'down'],
    ['请继续往下翻一页', 'down'],
    ['下滑', 'down'],
    ['往上翻', 'up'],
    ['向上滚动一下', 'up'],
    ['返回顶部', 'top'],
    ['回到顶部', 'top'],
    ['滑到底部', 'bottom'],
  ]) {
    const cmd = select(phrase)
    assert.equal(cmd.action, 'scroll', phrase)
    assert.equal(cmd.direction, direction, phrase)
    assert.equal(cmd.url, undefined)
    assert.equal(voicePlan({ spoken: phrase, text: cmd.label })[0].direction, direction)
  }
  assert.throws(() => voicePlan({ spoken: '向上滑', text: '向下滑' }))
  assert.throws(() => voicePlan({ spoken: '不要向下滑', text: '向下滑' }))
  assert.throws(() => voicePlan({ spoken: '打开第二件', text: '向下滑' }))
  assert.ok(resolveCommand({ action: 'scroll', direction: 'checkout' }, items).error)
  assert.ok(select('向下滑并付款').error)
})

test('a command longer than the original 8.5 s streams through its final word once', () => {
  const chunks = []
  const gate = new SpeechGate((blocks) => chunks.push(...blocks))
  for (let i = 0; i < 130; i++) {
    assert.equal(gate.push(new Int16Array(1600).fill(i + 500)), undefined)
    if (i === 99) assert.equal(chunks.length, 100)
  }
  for (let i = 0; i < 8; i++) gate.push(new Int16Array(1600))
  assert.equal(chunks.length, 138)
  assert.equal(chunks[129][0], 629)
  assert.equal(gate.active, false)
})

test('a second utterance during processing waits behind the actual browser result', () => {
  const sent = []
  const q = new AudioQueue((value) => sent.push(value))
  const a = new Int16Array([42]),
    b = new Int16Array([73])
  for (const part of [a, null, b, null]) q.push(part)
  assert.deepEqual(sent, [a, '{"type":"end"}'])
  q.result(1, { ok: true, count: 8 })
  assert.deepEqual(JSON.parse(sent[2]), { type: 'result', turn: 1, result: { ok: true, count: 8 } })
  assert.deepEqual(sent.slice(3), [b, '{"type":"end"}'])
})

test('whole task is checked before execution, with no implicit orders or changes to selectors', () => {
  const expected = [
    { action: 'search', keyword: '智能门锁' },
    { action: 'detail', index: 2 },
  ]
  assert.deepEqual(plan('搜索智能门锁，打开第二件'), expected)
  assert.deepEqual(plan('搜索智能门锁打开第二件'), expected)
  assert.deepEqual(
    plan('打开京东搜索手机然后向下滑再打开第十二件').map((s) => s.action),
    ['home', 'search', 'scroll', 'detail'],
  )
  assert.equal(plan('打开第十二件')[0].index, 12)
  assert.deepEqual(plan('搜索iPhone 16 Pro'), [{ action: 'search', keyword: 'iPhone 16 Pro' }])
  assert.deepEqual(shortlist(items, '智能门锁'), [])
  for (const text of [
    '搜索羽绒服，付款',
    '搜索相机，取消',
    '搜索手机，打开 https://example.com',
    '在京东登录',
    '比较前九十款',
    '搜索手机，然后删除文件',
  ])
    assert.throws(() => plan(text))
  assert.throws(() => voicePlan({ spoken: '搜索耳机，打开第二件', text: '搜索耳机，打开第三件' }))
  assert.throws(() => voicePlan({ spoken: '搜索手机，然后写入备忘录', text: '搜索手机' }))
})

test('filter available prices, preserve the guide numbers and report uncertainty', () => {
  const task =
    '打开京东，搜索波司登男士羽绒服，找出价格在一千元以内的三款，比较一下它们的价格和评价，然后整理到我的备忘录里。'
  const steps = voicePlan({
    spoken: task,
    text: '打开京东，搜索波司登男士羽绒服，筛选价格1000元以内，查看3款商品的价格和评价，保存到备忘录',
  })
  assert.deepEqual(
    steps.map((s) => s.action),
    ['home', 'search', 'compare', 'save'],
  )
  assert.equal(steps[2].maxPrice, 1000)
  assert.equal(steps[2].limit, 3)
  const rows = [1300, null, 999, 1000, 300, 400].map((price, i) => cleanItem({ ...items[i], price }))
  const selected = selectRows(rows, steps[2])
  assert.deepEqual(
    selected.map((row) => row.price),
    [999, 1000, 300],
  )
  assert.deepEqual(
    selectRows(rows, plan('按价格从低到高排序，选三件')[0]).map((row) => row.price),
    [300, 400, 999],
  )
  const note = report('羽绒服', '测试数据', selected, rows)
  assert.match(note, /最低价为第 5 件/)
  assert.match(note, /评价未显示/)
  assert.ok(note.includes('https://item.jd.com/' + items[4].sku + '.html'))
  assert.ok(!note.includes(items[1].sku))
  assert.equal(cleanItem({ ...items[0], price: -7 }).price, null)
})

test('the bridge binds the live query and SKU and rejects mismatched or duplicate products', () => {
  const page = resolveCommand({ action: 'search', keyword: '手机' }, [])
  const rows = [...items, { sku: '7654312', title: '7th', price: 9 }]
  assert.ok(matches(page, 'https://search.jd.com', { query: '手机' }))
  assert.ok(!matches(page, 'https://search.jd.com', { query: '羽绒服' }))
  assert.ok(!matches(page, 'https://passport.jd.com', { query: '手机' }))
  assert.equal(readRows(page, { items: rows }).length, 7)
  assert.equal(readRows(page, { items: [...rows, rows[0]] }), null)
  const detail = resolveCommand({ action: 'detail', index: 1 }, items)
  assert.equal(readRows(detail, { items: [rows[1]] }), null)
  assert.equal(readRows(detail, { items: [rows[0]] })[0].sku, items[0].sku)
})

test('cancel or timeout stops waiting for a navigation before the next step', async () => {
  const control = new AbortController()
  const pending = waitFor(() => false, control.signal, 5000)
  control.abort()
  await assert.rejects(pending, { name: 'AbortError' })
  assert.equal(await waitFor(() => false, new AbortController().signal, 0), false)
})
