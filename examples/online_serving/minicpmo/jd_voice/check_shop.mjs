// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Run against a local server. No remote requests or model connection are needed.
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const { chromium } = createRequire(import.meta.url)('playwright-core')
const ext = fileURLToPath(new URL('./extension', import.meta.url))
const base = 'http://localhost:7867'
const browser = await chromium.launchPersistentContext('', {
  headless: true,
  executablePath: process.env.CHROMIUM || chromium.executablePath(),
  args: [
    '--headless=new',
    '--disable-gpu',
    '--disable-extensions-except=' + ext,
    '--load-extension=' + ext,
    // Keep the extension on its allowed origin when testing on an alternate loopback port.
    ...(process.env.SHOP_PORT
      ? ['--host-resolver-rules=MAP localhost:7867 127.0.0.1:' + Number(process.env.SHOP_PORT)]
      : []),
  ],
})
const page = browser.pages()[0]
const errors = [],
  queries = []
page.on('pageerror', (e) => errors.push(e.message))
const list = ['波司登男款通勤防风羽绒服', '休闲羽绒服男款', '鸭鸭户外长款保暖羽绒服男款'].map((title, i) => ({
  title,
  sku: String(123450 + i),
}))
const selection = () => page.locator('.card.picked').evaluateAll((nodes) => nodes.map((n) => n.dataset.sku))
const answer = () => page.locator('.advice p').innerText()
async function submit(text, wait = true) {
  await page.fill('#message', text)
  await page.press('#message', 'Enter')
  if (wait) await page.locator('#stop').waitFor({ state: 'hidden', timeout: 14000 })
}
function product(title, price, i) {
  return (
    '<div class="gl-item"><a href="https://item.jd.com/' +
    (654320 + i) +
    '.html"><img alt="商品" width="72" height="72"><div class="p-name"><em>' +
    title +
    '</em></div></a><p class="p-price">¥' +
    price +
    '</p></div>'
  )
}
let release
try {
  await browser.route('**/*', async (route) => {
    const url = new URL(route.request().url())
    if (url.pathname === '/api/ranking') {
      await new Promise((resolve) => {
        release = resolve
      })
      return route.fulfill({ json: { items: list } })
    }
    if (url.origin === base) return route.continue()
    if (url.hostname !== 'search.jd.com') return route.abort()
    queries.push(url.searchParams.get('keyword'))
    const body =
      '<div id="J_goodsList">' +
      product('无线降噪耳机', 469, 1) +
      product('入耳式降噪耳机', 499, 2) +
      product('有线耳机', 900, 3) +
      '</div>'
    return route.fulfill({ contentType: 'text/html; charset=utf-8', body: '<!doctype html>' + body })
  })
  await page.goto(base + '/')
  await page.waitForSelector('html[data-voice-bridge="3"]')
  await page.click('#read')
  await submit('我想买东西')
  assert.match(await page.locator('#chat p').last().innerText(), /哪类商品/)
  const loading = page.waitForRequest('**/api/ranking')
  await submit('我想买件羽绒服', false)
  await loading
  assert.match(await page.locator('#chat p').last().innerText(), /通勤.*户外/)
  await page.click('#stop')
  release()
  await page.click('#reset')
  const pending = page.waitForRequest('**/api/ranking')
  await submit('帮我找羽绒服', false)
  await pending
  release()
  await page.locator('#stop').waitFor({ state: 'hidden' })
  assert.equal(await page.locator('.card').count(), 3)
  await submit('男款，通勤穿')
  assert.deepEqual(await selection(), ['123450'])
  await submit('比较第一款和第三款')
  assert.deepEqual(await selection(), ['123450', '123452'])
  assert.match(await answer(), /通勤.*户外.*没有标价/)
  await submit('第一款和第三款哪个更适合户外保暖？')
  assert.deepEqual(await selection(), ['123450', '123452'])
  assert.match(await answer(), /更推荐第三款/)
  await submit('这两款哪款更便宜？')
  assert.deepEqual(await selection(), ['123450', '123452'])
  assert.match(await answer(), /价格不全/)
  await submit('我更想要户外保暖的')
  assert.deepEqual(await selection(), ['123452'])
  await submit('我想买耳机，降噪，预算五百元以内')
  assert.deepEqual(queries, ['耳机 降噪'])
  assert.equal(await page.locator('#kicker').innerText(), '京东搜索')
  assert.equal(await page.locator('.card').count(), 2)
  await submit('对比前两款')
  assert.match(await answer(), /相差30元/)
  await submit('这两款哪款更便宜？')
  assert.match(await answer(), /第一款价格最低/)
  await submit('帮我下单')
  assert.match(await answer(), /不会操作账户或下单/)
  assert.equal(queries.length, 1)
  await page.click('#reset')
  await page.selectOption('#source', 'example')
  await submit('想买件羽绒服')
  assert.equal(await page.locator('#kicker').innerText(), '榜单示例')
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
  assert.deepEqual(errors, [])
  console.log('Shopping, interruption, JD extension search and mobile layout passed')
} finally {
  release?.()
  await browser.close()
}
