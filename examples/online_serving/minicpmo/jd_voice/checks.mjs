// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { cleanItem, fromSpeech, fromText, resolveCommand, shortlist } from './web/actions.mjs'
import { SpeechGate } from './web/voice.mjs'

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
    assert.equal(resolveCommand(fromSpeech({ spoken, text: '打开第二件' }), items).url, undefined)
  assert.equal(fromSpeech({ spoken: '打开第二件羽绒服的详情', text: '打开第二件' }).index, 2)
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
  for (let i = 0; i < 5; i++) assert.equal(gate.push(quiet), undefined)
  assert.equal(gate.push(quiet).length, 11 * 1600)
  assert.ok(!gate.active)
  for (let i = 0; i < 84; i++) assert.equal(gate.push(loud), undefined)
  assert.equal(gate.push(loud).length, 85 * 1600)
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
    assert.equal(fromSpeech({ spoken: phrase, text: cmd.label }).direction, direction)
  }
  assert.equal(fromSpeech({ spoken: '向上滑', text: '向下滑' }).action, 'ignore')
  assert.equal(fromSpeech({ spoken: '不要向下滑', text: '向下滑' }).action, 'ignore')
  assert.equal(fromSpeech({ spoken: '打开第二件', text: '向下滑' }).action, 'ignore')
  assert.ok(resolveCommand({ action: 'scroll', direction: 'checkout' }, items).error)
  assert.ok(select('向下滑并付款').error)
})
