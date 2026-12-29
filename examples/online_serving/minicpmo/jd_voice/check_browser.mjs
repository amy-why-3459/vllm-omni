// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Optional Chromium integration test. Launch the local guide on port 7867 first.
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

const { chromium } = createRequire(import.meta.url)('playwright-core')
const ext = fileURLToPath(new URL('./extension', import.meta.url))
const browser = await chromium.launchPersistentContext('', {
  headless: true,
  executablePath: process.env.CHROMIUM || chromium.executablePath(),
  args: [
    '--headless=new',
    '--disable-gpu',
    '--disable-extensions-except=' + ext,
    '--load-extension=' + ext,
    '--use-fake-ui-for-media-stream',
    '--use-fake-device-for-media-stream',
  ],
})
const page = browser.pages()[0]
const errors = []
const fixtures = {
  'www.zhihu.com': ['https://www.zhihu.com/question/111', 'https://zhuanlan.zhihu.com/p/222'],
  'search.bilibili.com': [
    'https://www.bilibili.com/video/BV1ab411c7xy/',
    'https://www.bilibili.com/video/BV2ab411c7xy/',
  ],
  's.taobao.com': ['https://item.taobao.com/item.htm?id=123456', 'https://detail.tmall.com/item.htm?id=654321'],
  'www.baidu.com': ['https://baike.baidu.com/item/AI/123', 'https://baike.baidu.com/item/AI/456'],
}
const supported = new Set([
  'www.taobao.com',
  ...Object.keys(fixtures),
  ...Object.values(fixtures)
    .flat()
    .map((href) => new URL(href).hostname),
])
const visits = []
for (const p of browser.pages()) p.on('pageerror', (e) => errors.push(e.message))
browser.on('page', (p) => p.on('pageerror', (e) => errors.push(e.message)))

function card(price, i) {
  const sku = 123450 + i
  return `<div class="gl-item"><a href="https://item.jd.com/${sku}.html">
    <img alt="商品" width="72" height="72"><div class="p-name"><em>商品 ${sku}</em></div></a>
    <p class="p-price">¥${price}</p><b class="p-commit">${sku} 条评价</b><div class="p-shop">测试店面</div></div>`
}

async function submit(text, tab = page) {
  await tab.fill('#command', text)
  await tab.press('#command', 'Enter')
}
async function finish() {
  await page.waitForFunction(() => document.querySelector('#cancel').hidden, null, { timeout: 18000 })
  return page.locator('#status').textContent()
}

try {
  await browser.route('**/*', (route) => {
    const url = new URL(route.request().url())
    if (url.origin === 'http://127.0.0.1:7867') return route.continue()
    if (url.hostname === 'search.bilibili.com' && url.pathname === '/all') {
      return route.fulfill({
        contentType: 'text/html',
        body: '<script>location.replace("/zh-Hans/all" + location.search)</script>',
      })
    }
    if (url.hostname === 'www.bilibili.com' && url.pathname.startsWith('/video/') && !url.search) {
      return route.fulfill({
        contentType: 'text/html; charset=utf-8',
        body: '<title>出错啦! - bilibili.com</title><script>setTimeout(() => location.replace("?ready=1"), 380)</script>',
      })
    }
    if (supported.has(url.hostname)) {
      visits.push(url)
      const pair = url.search && fixtures[url.hostname]
      const body = pair
        ? `
        <nav><a href="${pair[1]}">Ignore menu</a></nav>
        <main>
          <div class="user-video-info"><div class="video-list"><a href="${pair[1]}">非搜索结果</a></div></div>
          <a href="https://example.org/bad">外站</a>
          <a href="${pair[1]}" hidden>不可见</a>
          <a href="${pair[0]}">摄影入门</a>
          <a href="${pair[0]}#dup">重复结果</a>
          <a href="${pair[1]}">摄影进阶</a>
          <input value="private input">
        </main>`
        : '<main>详情</main>'
      return route.fulfill({
        contentType: 'text/html; charset=utf-8',
        body: '<title>页面标题</title><body style="height:5000px">' + body + '</body>',
      })
    }
    if (!url.hostname.endsWith('.jd.com')) return route.abort()
    visits.push(url)
    let body = '京东'
    if (url.hostname === 'search.jd.com') {
      const keyword = url.searchParams.get('keyword')
      if (keyword === '未授权测试')
        return route.fulfill({
          contentType: 'text/html',
          body: '<script>location.replace("https://passport.jd.com/")</script>',
        })
      body = '<div id="J_goodsList">' + [1200, 680, 999, 799, 566, 888, 1234, 780].map(card).join('') + '</div>'
    } else if (url.hostname === 'item.jd.com') {
      body =
        '<div class="sku-name">实时商品详情</div><div class="price">679.00</div><div id="parameter2">重量 300g</div>'
    }
    return route.fulfill({
      contentType: 'text/html; charset=utf-8',
      body: '<body style="height:5000px">' + body + '</body>',
    })
  })
  await page.goto('http://127.0.0.1:7867/?mode=browser')
  // The web entry must never use the example catalog to resolve a spoken ordinal.
  assert.equal(await page.locator('.item').count(), 0)
  assert.equal(await page.locator('#sync').isVisible(), false)
  assert.equal(await page.locator('#engine').inputValue(), 'baidu')
  assert.equal(await page.locator('#headline').textContent(), '语音浏览器')
  await page.selectOption('#engine', 'jd')
  await submit('打开第二件')
  assert.match(await finish(), /列表为空/)
  assert.equal(visits.length, 0)
  await page.evaluate(() => {
    const open = window.open
    window.open = (...args) => {
      window.openArgs = args
      return open.apply(window, args)
    }
  })
  const popup = page.waitForEvent('popup')
  await submit('搜索智能门锁，打开第二件')
  const shop = await popup
  const firstStatus = await finish()
  assert.match(firstStatus, /已读取/)
  const [url, target, features] = await page.evaluate(() => window.openArgs)
  assert.equal(url, 'about:blank')
  assert.equal(target, '_blank')
  assert.equal(features, undefined)
  assert.equal(await shop.evaluate(() => window.opener === null), true)
  assert.equal(shop.url(), 'https://item.jd.com/123451.html')
  assert.match(await page.locator('#detail').textContent(), /重量 300g/)
  await submit('返回列表')
  await finish()
  assert.equal(new URL(shop.url()).searchParams.get('keyword'), '智能门锁')
  assert.equal(await page.locator('.item').count(), 8)
  const download = page.waitForEvent('download')
  const beforeSearch = visits.length
  await submit('打开京东，搜索波司登男士羽绒服，找出价格在一千元以内的三款，比较一下它们的价格和评价，然后导出清单')
  assert.match(await finish(), /下载/)
  assert.deepEqual(
    visits.slice(beforeSearch).map((url) => url.hostname),
    ['search.jd.com'],
  )
  const report = await readFile(await (await download).path(), 'utf8')
  assert.match(report, /列出 3 件/)
  assert.match(report, /123451 条评价/)
  assert.doesNotMatch(report, /1200/)
  assert.equal(await page.locator('.item').count(), 8)
  await submit('向下滑')
  assert.match(await finish(), /已向下/)
  assert.ok(await shop.evaluate(() => scrollY > 0))
  await submit('对比前两件的规格')
  assert.match(await finish(), /已整理 2 件/)
  assert.match(await page.locator('#report').textContent(), /重量 300g/)
  const before = visits.length
  await submit('搜索手机，然后打开第二件并付款')
  assert.match(await finish(), /支付/)
  assert.equal(visits.length, before)
  await submit('搜索未授权测试，打开第二件')
  assert.match(await finish(), /未同步到京东商品/)
  assert.ok(!visits.slice(before).some((u) => u.hostname === 'item.jd.com'))
  assert.equal(await page.locator('.item').count(), 0)
  assert.equal(await page.locator('#examples').isVisible(), false)
  // Leave the login tab untouched and pair a fresh tab.
  const cameraTab = page.waitForEvent('popup')
  await submit('搜索相机')
  const camera = await cameraTab
  assert.match(await finish(), /已同步/)
  assert.equal(await page.locator('.item').count(), 8)
  assert.equal(new URL(shop.url()).hostname, 'passport.jd.com')
  // A cancelled cross-site popup must invalidate ordinals from the old results.
  await page.evaluate(() => {
    window.originalOpen = window.open
    window.open = () => null
  })
  await submit('打开淘宝')
  await page.waitForSelector('#retry')
  await page.click('#cancel')
  await page.evaluate(() => {
    window.open = window.originalOpen
  })
  const beforeCancel = visits.length
  await submit('打开第二件')
  assert.match(await finish(), /列表为空/)
  assert.equal(visits.length, beforeCancel)
  assert.equal(await page.locator('.item').count(), 0)
  await camera.close()
  for (const [cmd, host, key, expected] of [
    ['打开淘宝', 'www.taobao.com'],
    ['打开浏览器，去知乎搜索摄影', 'www.zhihu.com', 'q', '摄影'],
    ['相机', 'www.zhihu.com', 'q', '相机'],
    ['打开B站，搜索摄影', 'search.bilibili.com', 'keyword', '摄影'],
    ['打开百度', 'www.baidu.com'],
  ]) {
    const opened = browser.waitForEvent('page', { timeout: 5000 })
    await submit(cmd)
    const site = await opened
    await site.waitForURL((url) => url.hostname === host, { timeout: 5000 })
    assert.equal(await site.evaluate(() => window.opener === null), true)
    if (key) assert.equal(new URL(site.url()).searchParams.get(key), expected)
    assert.equal(await page.locator('.item').count(), 0)
    await finish()
    await site.close()
  }
  let beforeOrdinal = visits.length
  await submit('打开第二件')
  assert.match(await finish(), /列表为空|变化|同步/)
  assert.equal(visits.length, beforeOrdinal)
  if (!shop.isClosed()) await shop.close()
  for (const [site, host] of [
    ['B站', 'search.bilibili.com'],
    ['知乎', 'www.zhihu.com'],
    ['淘宝', 's.taobao.com'],
    ['百度', 'www.baidu.com'],
  ]) {
    const opened = page.waitForEvent('popup')
    await submit('在' + site + '搜索摄影，然后' + (site === '知乎' ? '打开标题包含进阶的文章' : '打开第二个'))
    const tab = await opened
    assert.match(await finish(), /已打开第 2 个/)
    assert.equal(tab.url(), fixtures[host][1] + (site === 'B站' ? '?ready=1' : ''))
    assert.equal(await tab.evaluate(() => window.opener === null), true)
    assert.match(await page.locator('#detail').textContent(), /摄影进阶/)
    await submit('向下滑')
    assert.match(await finish(), /已向下/)
    assert.ok(await tab.evaluate(() => scrollY > 0))
    await submit('返回列表')
    assert.match(await finish(), /已同步 2 条/)
    assert.equal(new URL(tab.url()).hostname, host)
    assert.equal(await page.locator('#grid .result').count(), 2)
    await submit('查看页面')
    assert.match(await finish(), /页面标题/)
    if (site === 'B站') {
      await tab.evaluate(() => history.replaceState(null, '', '?keyword=other'))
      const count = visits.length
      await submit('打开第二个')
      assert.match(await finish(), /变化/)
      assert.equal(visits.length, count)
    }
    if (site === '知乎') {
      await tab.reload()
      await submit('打开第一个')
      assert.match(await finish(), /变化/)
    }
    await tab.close()
  }
  beforeOrdinal = visits.length
  // No popup permission is required after opening a single start tab.
  await page.evaluate(() => {
    const open = window.open
    window.open = (...args) => {
      window.open = open
      return null
    }
  })
  await submit('打开浏览器')
  await page.waitForSelector('#retry')
  const newTab = page.waitForEvent('popup')
  await page.click('#retry')
  const start = await newTab
  await start.waitForURL('http://127.0.0.1:7867/?mode=start')
  assert.match(await finish(), /起始页/)
  assert.equal(await start.locator('#mic').isVisible(), false)
  assert.equal(visits.length, beforeOrdinal)
  await submit('帮我把浏览器打开')
  assert.match(await finish(), /起始页/)
  assert.equal(browser.pages().length, 2)
  await submit('打开京东并下单', start)
  await start.waitForFunction(() => document.getElementById('status').textContent.includes('支付'))
  assert.equal(visits.length, beforeOrdinal)
  await start.click('#sites [data-command="打开京东"]')
  await start.waitForURL('https://www.jd.com/')
  await finish()
  assert.equal(await page.locator('#bridgeStatus').textContent(), '京东网页已连接')
  await submit('搜索无线耳机')
  assert.match(await finish(), /已同步/)
  assert.equal(new URL(start.url()).searchParams.get('keyword'), '无线耳机')
  assert.equal(browser.pages().length, 2)
  await start.close()

  const otherTab = page.waitForEvent('popup')
  await page.click('#openBrowser')
  const other = await otherTab
  await other.selectOption('#engine', 'zhihu')
  await page.waitForFunction(() => document.getElementById('engine').value === 'zhihu')
  await submit('打开浏览器')
  await finish()
  assert.equal(await page.locator('#engine').inputValue(), 'zhihu')
  await page.selectOption('#engine', 'jd')
  await other.waitForFunction(() => document.getElementById('engine').value === 'jd')
  await other.selectOption('#engine', 'zhihu')
  await submit('人工智能', other)
  await other.waitForURL((url) => url.host === 'www.zhihu.com')
  assert.equal(new URL(other.url()).searchParams.get('q'), '人工智能')
  assert.equal(await other.evaluate(() => window.opener === null), true)
  await other.close()
  await finish()

  const independent = page.waitForEvent('popup')
  await submit('打开浏览器')
  const moved = await independent
  await moved.waitForSelector('#sites')
  await moved.goto('https://www.zhihu.com/')
  const direct = page.waitForEvent('popup')
  await submit('打开浏览器，打开京东')
  const jd = await direct
  await jd.waitForURL('https://www.jd.com/')
  await finish()
  assert.equal(new URL(moved.url()).hostname, 'www.zhihu.com')
  await moved.close()
  await jd.close()

  // Speak two separate commands, then a combined command on the same JD tab.
  await page.route('**/api/status', (route) => route.fulfill({ json: { ready: true } }))
  const navigation = []
  await page.routeWebSocket('**/api/session', (socket) => {
    const commands = [
      ['打开浏览器', '打开浏览器'],
      ['帮我把京东打开', '打开京东'],
      ['打开浏览器，打开京东，搜一下手机', '在京东搜索手机'],
    ]
    let sent = 0
    socket.onMessage((data) => {
      if (typeof data === 'string') navigation.push(JSON.parse(data).result)
      else if (sent < commands.length && navigation.length === sent) {
        const [spoken, text] = commands[sent++]
        socket.send(JSON.stringify({ type: 'command', turn: sent, spoken, text }))
      }
    })
    socket.send(JSON.stringify({ type: 'ready' }))
  })
  await page.reload()
  const beforeSpeech = visits.length
  await page.click('#mic')
  await page.waitForSelector('.item', { timeout: 12000 })
  await finish()
  assert.deepEqual(
    visits.slice(beforeSpeech).map((url) => url.hostname),
    ['www.jd.com', 'search.jd.com'],
  )
  assert.equal(browser.pages().length, 2)
  assert.equal(await page.locator('#engine').inputValue(), 'jd')
  await page.waitForFunction(() => document.getElementById('mic').dataset.state === 'listening')
  const receiptDeadline = Date.now() + 3000
  while (navigation.length < 3 && Date.now() < receiptDeadline) await page.waitForTimeout(50)
  assert.deepEqual(
    navigation.map((r) => r.steps),
    [['browser_opened'], ['home_loaded'], ['search_loaded']],
  )
  await page.click('#mic')
  await page.click('#modeLink')
  await page.waitForSelector('.item')
  assert.equal(await page.locator('.item').count(), 6)
  assert.equal(await page.locator('#sync').isVisible(), true)
  // Keep the real microphone worklet and browser, replace just the model session.
  const results = []
  let frames = 0
  await page.routeWebSocket('**/api/session', (socket) => {
    const command = (turn, text) => socket.send(JSON.stringify({ type: 'command', turn, spoken: text, text }))
    socket.onMessage((data) => {
      if (typeof data === 'string') {
        results.push(JSON.parse(data))
        return
      }
      assert.equal(data.byteLength, 3200)
      frames++
      if (frames === 2) command(1, '搜索未授权测试，打开第二件')
      if (frames === 17) command(2, '停止任务')
    })
    socket.send(JSON.stringify({ type: 'ready' }))
  })
  await page.reload()
  await page.click('#mic')
  await page.waitForFunction(() => document.querySelector('#status').textContent.includes('已取消后续步骤'), null, {
    timeout: 7000,
  })
  const deadline = Date.now() + 3000
  while ((frames <= 17 || results.length < 2) && Date.now() < deadline) await page.waitForTimeout(50)
  assert.ok(frames > 17)
  assert.ok(results.every((event) => event.type === 'result'))
  assert.equal(results.length, 2)
  assert.equal(results.find((event) => event.turn === 1).result.error, 'cancelled')
  assert.deepEqual(results.find((event) => event.turn === 2).result.steps, ['stopped'])
  assert.equal(await page.locator('#mic').getAttribute('data-state'), 'listening')
  await page.click('#mic')
  assert.equal(await page.locator('#mic').getAttribute('data-state'), 'idle')
  assert.deepEqual(errors, [])
  console.log('Voice browser and unpacked extension checks passed')
} finally {
  await browser.close()
}
