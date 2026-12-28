// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { cleanItem, fromText, resolveCommand, shortlist } from './web/actions.mjs'
import { Microphone } from './web/voice.mjs'
import { plan, typedPlan, voicePlan, selectRows, report, findResult } from './web/tasks.mjs'
import { readRows, waitFor } from './web/browser.mjs'

import { pageIdentity, readLinks } from './web/sites.mjs'

const items = JSON.parse(readFileSync(new URL('./web/products.json', import.meta.url))).map(cleanItem)
const select = (text, rows = items) => resolveCommand(fromText(text), rows)

test('opening the browser alone requests a start tab, never a third-party site', () => {
  for (const spoken of [
    '打开浏览器',
    '请帮我打开一下浏览器。',
    '帮我把浏览器打开',
    '打开一个浏览器吧',
    '启动默认浏览器',
    '打开新标签页',
  ]) {
    assert.deepEqual(voicePlan({ spoken, text: '打开浏览器' }, 'jd'), [{ action: 'browser' }])
    assert.deepEqual(typedPlan(spoken, 'baidu'), [{ action: 'browser' }])
  }
  assert.throws(() => voicePlan({ spoken: '打开浏览器', text: '打开百度' }))
  assert.throws(() => voicePlan({ spoken: '打开浏览器', text: '打开京东' }))
})

test('browser opens official destinations, with or without the browser prefix', () => {
  for (const [text, url] of [
    ['打开浏览器，打开京东', 'https://www.jd.com/'],
    ['请帮我把浏览器打开，然后帮我打开一下京东商城。', 'https://www.jd.com/'],
    ['帮我把京东打开', 'https://www.jd.com/'],
    ['我要用浏览器打开京东的官方网站', 'https://www.jd.com/'],
    ['回到京东首页', 'https://www.jd.com/'],
    ['打开 JD.com', 'https://www.jd.com/'],
    ['打开浏览器，去京东看看', 'https://www.jd.com/'],
    ['请帮我打开谷歌浏览器，然后进入淘宝网', 'https://www.taobao.com/'],
    ['打开知乎', 'https://www.zhihu.com/'],
    ['打开哔哩哔哩', 'https://www.bilibili.com/'],
    ['浏览器打开 B 站', 'https://www.bilibili.com/'],
    ['去bilibili', 'https://www.bilibili.com/'],
  ]) {
    const steps = voicePlan({ spoken: text, text }, 'baidu')
    assert.equal(steps.length, 1)
    assert.equal(resolveCommand(steps[0], []).url, url)
  }
})

test('a new browser search defaults to Baidu and follow-ups stay on the selected site', () => {
  for (const [text, current, target, key, term] of [
    ['打开浏览器，搜索Aqara智能家居官网', 'jd', 'www.baidu.com/s', 'wd', 'Aqara智能家居官网'],
    ['打开浏览器并搜索手机', 'jd', 'www.baidu.com/s', 'wd', '手机'],
    ['打开淘宝，搜索无线耳机', 'baidu', 's.taobao.com/search', 'q', '无线耳机'],
    ['在知乎上搜索人工智能', 'taobao', 'www.zhihu.com/search', 'q', '人工智能'],
    ['去B站搜熊猫', 'zhihu', 'search.bilibili.com/all', 'keyword', '熊猫'],
    ['搜索小猫', 'bilibili', 'search.bilibili.com/all', 'keyword', '小猫'],
    ['打开浏览器，打开京东，搜索蓝牙耳机', 'taobao', 'search.jd.com/Search', 'keyword', '蓝牙耳机'],
    ['请在京东上帮我搜一下 iPhone 16 Pro', 'baidu', 'search.jd.com/Search', 'keyword', 'iPhone 16 Pro'],
    ['用浏览器去 JD 搜手机', 'zhihu', 'search.jd.com/Search', 'keyword', '手机'],
    ['无线耳机', 'taobao', 's.taobao.com/search', 'q', '无线耳机'],
    ['iPhone 16 Pro', 'jd', 'search.jd.com/Search', 'keyword', 'iPhone 16 Pro'],
  ]) {
    const steps = typedPlan(text, current)
    assert.equal(steps.length, 1)
    const url = new URL(resolveCommand(steps[0], []).url)
    assert.equal(url.protocol, 'https:')
    assert.equal(url.host + url.pathname, target)
    assert.equal(url.searchParams.get(key), term)
  }
  assert.deepEqual(voicePlan({ spoken: '打开B站，搜索熊猫', text: '打开哔哩哔哩，搜索熊猫' }, 'baidu'), [
    { action: 'search', site: 'bilibili', keyword: '熊猫' },
  ])
})

test('reject mismatched sites and unsupported operations before navigation', () => {
  for (const text of [
    '别打开淘宝',
    '不要打开浏览器',
    '别帮我把京东打开',
    '打开浏览器，不要打开京东',
    '打开浏览器，访问 JD.com.example.org',
    '打开浏览器，打开京东，搜索',
    '打开浏览器，打开京东并下单',
    '打开知乎并发帖',
    '打开浏览器，访问https://example.org',
    '打开B站，然后登录',
    '在淘宝搜耳机按价格排序',
    '打开京东，搜索耳机，打开淘宝，比较前两件',
  ]) {
    assert.throws(() => plan(text, 'baidu'), text)
  }
  assert.throws(() => voicePlan({ spoken: '打开淘宝', text: '打开京东' }))
  assert.throws(() => voicePlan({ spoken: '去知乎搜耳机', text: '去B站搜耳机' }))
  assert.throws(() => voicePlan({ spoken: '明天天气', text: '打开知乎' }, 'baidu'))
  assert.equal(resolveCommand({ action: 'home', site: 'constructor', url: 'https://example.org' }, []).url, undefined)
  assert.equal(resolveCommand({ action: 'search', site: 'zhihu', keyword: '&redirect=bad' }, []).url, undefined)
})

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

function microphone(run, cancel) {
  const sent = []
  const mic = new Microphone(run, () => {}, assert.fail, cancel)
  mic.socket = { send: (frame) => sent.push(typeof frame === 'string' ? JSON.parse(frame) : frame), close() {} }
  return { mic, sent }
}

test('all microphone blocks stream in order without an endpoint, including silence and long speech', async () => {
  const { mic, sent } = microphone(assert.fail)
  const blocks = Array.from({ length: 400 }, (_, i) => new Int16Array(1600).fill(i > 19 && i < 380 ? 500 + i : 0))
  for (const block of blocks.slice(0, 3)) mic.sendAudio(block)
  assert.equal(sent.length, 0)
  await mic.receive({ type: 'ready' })
  for (const block of blocks.slice(3)) mic.sendAudio(block)
  assert.equal(sent.length, blocks.length)
  assert.ok(sent.every((block, i) => block === blocks[i]))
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

const command = (turn, text) => ({ type: 'command', turn, text, spoken: text })

test('browser commands keep their order while audio continues during navigation', async () => {
  const started = []
  let finish
  const { mic, sent } = microphone(async ({ turn }) => {
    started.push(turn)
    if (turn === 1) await new Promise((resolve) => (finish = resolve))
    return { ok: true }
  })
  await mic.receive({ type: 'ready' })
  const first = mic.receive(command(1, '搜索相机'))
  const block = new Int16Array(1600)
  mic.sendAudio(block)
  await mic.receive(command(2, '打开第二件'))
  mic.sendAudio(block)
  assert.deepEqual(sent, [block, block])
  assert.deepEqual(started, [1])
  finish()
  await first
  assert.deepEqual(started, [1, 2])
  assert.deepEqual(
    sent.slice(2),
    [1, 2].map((turn) => ({ type: 'result', turn, result: { ok: true } })),
  )
})

test('a spoken stop cancels active and queued tasks without closing the microphone', async () => {
  let finish
  const { mic, sent } = microphone(
    ({ turn }) => {
      assert.equal(turn, 1)
      return new Promise((resolve) => (finish = resolve))
    },
    () => finish({ ok: false, error: 'cancelled' }),
  )
  await mic.receive({ type: 'ready' })
  const active = mic.receive(command(1, '搜索手机'))
  await mic.receive(command(2, '打开第一件'))
  await mic.receive(command(3, '停止任务'))
  await active
  assert.deepEqual(
    sent.map(({ turn, result }) => [turn, result.ok]),
    [
      [2, false],
      [3, true],
      [1, false],
    ],
  )
  mic.sendAudio(new Int16Array(1600))
  assert.ok(sent.at(-1) instanceof Int16Array)
})

test('a closed microphone never executes queued commands or sends late receipts', async () => {
  let finish
  const { mic, sent } = microphone(() => new Promise((resolve) => (finish = resolve)))
  await mic.receive({ type: 'ready' })
  const active = mic.receive(command(1, '搜索手机'))
  await mic.receive(command(2, '打开第二件'))
  mic.close()
  finish({ ok: true })
  await active
  assert.deepEqual(sent, [])
})

test('whole task is checked before execution, with no implicit orders or changes to selectors', () => {
  const expected = [
    { action: 'search', site: 'jd', keyword: '智能门锁' },
    { action: 'detail', site: 'jd', index: 2 },
  ]
  assert.deepEqual(plan('搜索智能门锁，打开第二件'), expected)
  assert.deepEqual(plan('搜索智能门锁打开第二件'), expected)
  assert.deepEqual(
    plan('打开京东搜索手机然后向下滑再打开第十二件').map((s) => s.action),
    ['search', 'scroll', 'detail'],
  )
  assert.equal(plan('打开第十二件')[0].index, 12)
  assert.deepEqual(plan('搜索iPhone 16 Pro'), [{ action: 'search', site: 'jd', keyword: 'iPhone 16 Pro' }])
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
    ['search', 'compare', 'save'],
  )
  assert.equal(steps[1].maxPrice, 1000)
  assert.equal(steps[1].limit, 3)
  const rows = [1300, null, 999, 1000, 300, 400].map((price, i) => cleanItem({ ...items[i], price }))
  const selected = selectRows(rows, steps[1])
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
  assert.deepEqual(pageIdentity(page), {
    origin: 'https://search.jd.com',
    path: '/Search',
    results: true,
    param: 'keyword',
    value: '手机',
  })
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

test('the same plan runs on shopping, article, video and web search results', () => {
  for (const [name, site] of [
    ['B 站', 'bilibili'],
    ['知乎', 'zhihu'],
    ['淘宝', 'taobao'],
    ['京东', 'jd'],
    ['百度', 'baidu'],
  ]) {
    const spoken = '去' + name + '搜耳机，然后打开第二个，向下滑，返回列表，查看页面'
    const steps = voicePlan({ spoken, text: spoken }, 'baidu')
    assert.deepEqual(
      steps.map((step) => step.action),
      ['search', 'detail', 'scroll', 'back', 'inspect'],
    )
    assert.ok(steps.every((step) => step.site === site))
  }
  const [search, detail] = plan('去B站搜大熊猫打开第二个', 'baidu')
  assert.deepEqual(search, { action: 'search', site: 'bilibili', keyword: '大熊猫' })
  assert.equal(detail.index, 2)
  assert.throws(() => plan('打开知乎，比较前两件的价格'))
  assert.throws(() => plan('在淘宝搜索耳机，导出清单'))
  assert.throws(() => voicePlan({ spoken: '返回列表', text: '查看页面' }, 'zhihu'))
})

test('links are canonical, site-scoped and limited to public result routes', () => {
  for (const [site, href, url] of [
    ['zhihu', 'https://www.zhihu.com/question/123/answer/45?utm=1', 'https://www.zhihu.com/question/123/answer/45'],
    ['zhihu', 'https://zhuanlan.zhihu.com/p/42#title', 'https://zhuanlan.zhihu.com/p/42'],
    [
      'bilibili',
      'https://www.bilibili.com/video/BV1ab411c7xy?spm_id=9',
      'https://www.bilibili.com/video/BV1ab411c7xy/',
    ],
    ['taobao', 'https://item.taobao.com/item.htm?from=a&id=654321', 'https://item.taobao.com/item.htm?id=654321'],
    [
      'taobao',
      'https://detail.tmall.com/item.htm?id=12345678&extra=x',
      'https://detail.tmall.com/item.htm?id=12345678',
    ],
    ['baidu', 'https://baike.baidu.com/item/AI/123?from=foo', 'https://baike.baidu.com/item/AI/123'],
  ]) {
    const candidates = [
      href,
      href,
      href.replace('https://', 'https://name@'),
      href.replace('https:', 'http:'),
      'javascript:alert(1)',
      'https://www.zhihu.com.evil.invalid/question/1',
      'https://www.zhihu.com/signin',
      'https://www.baidu.com/link?url=abc',
      'https://item.taobao.com/item.htm?id=42x',
      'https://www.bilibili.com/account/',
    ]
    const rows = readLinks(
      site,
      candidates.map((href) => ({ href, title: '测试' })),
    )
    assert.deepEqual(rows, [{ site, title: '测试', href: url }])
    assert.equal(resolveCommand({ action: 'detail', index: 1, site }, rows).url, url)
    assert.ok(resolveCommand({ action: 'detail', index: 1, site: site === 'zhihu' ? 'bilibili' : 'zhihu' }, rows).error)
  }
  const links = Array.from({ length: 80 }, (_, i) => ({
    href: 'https://www.zhihu.com/question/' + i,
    title: '问题 ' + i,
  }))
  assert.equal(readLinks('zhihu', links).length, 60)
  assert.deepEqual(readLinks('zhihu', Array(181).fill(links[0])), [])
})

test('a title request must have a single match and agree with the transcript', () => {
  const rows = [{ title: '入门摄影' }, { title: '摄影进阶' }]
  const spoken = '打开标题包含进阶的文章'
  const [step] = voicePlan({ spoken, text: spoken }, 'zhihu')
  assert.equal(step.action, 'find')
  assert.equal(findResult(rows, step.term), 2)
  assert.throws(() => findResult(rows, '摄影'), /多个/)
  assert.throws(() => findResult(rows, '镜头'), /没有/)
  assert.throws(() => voicePlan({ spoken, text: '打开标题包含入门的文章' }, 'zhihu'))
})

test('spoken short commands and expanded model phrases authorize the same operation', () => {
  for (const [spoken, text, action] of [
    ['向下滑', '向下滑动页面', 'scroll'],
    ['回到顶部', '滚动到页面顶部', 'scroll'],
    ['返回搜索结果', '返回搜索结果页面', 'back'],
    ['打开第二件', '打开第二个搜索结果', 'detail'],
    ['跳到第二节', '打开第二个标题', 'detail'],
  ])
    assert.equal(voicePlan({ spoken, text }, 'bilibili')[0].action, action)
  assert.throws(() => voicePlan({ spoken: '向上滑', text: '向下滑动页面' }, 'bilibili'))
})
