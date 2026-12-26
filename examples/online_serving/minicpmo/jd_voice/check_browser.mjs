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
  args: ['--headless=new', '--disable-gpu', '--disable-extensions-except=' + ext, '--load-extension=' + ext],
})
const page = browser.pages()[0]
const errors = []
const visits = []
for (const p of browser.pages()) p.on('pageerror', (e) => errors.push(e.message))
browser.on('page', (p) => p.on('pageerror', (e) => errors.push(e.message)))

function card(price, i) {
  const sku = 123450 + i
  return `<div class="gl-item"><a href="https://item.jd.com/${sku}.html">
    <img alt="商品" width="72" height="72"><div class="p-name"><em>商品 ${sku}</em></div></a>
    <p class="p-price">¥${price}</p><b class="p-commit">${sku} 条评价</b><div class="p-shop">测试店面</div></div>`
}

async function submit(text) {
  await page.fill('#command', text)
  await page.press('#command', 'Enter')
}
async function finish() {
  await page.waitForFunction(() => document.querySelector('#cancel').hidden, null, { timeout: 18000 })
  return page.locator('#status').textContent()
}

try {
  await browser.route('**/*', (route) => {
    const url = new URL(route.request().url())
    if (url.origin === 'http://127.0.0.1:7867') return route.continue()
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
  await page.goto('http://127.0.0.1:7867/')
  const popup = page.waitForEvent('popup')
  await submit('搜索智能门锁，打开第二件')
  const shop = await popup
  assert.match(await finish(), /已读取/)
  assert.equal(shop.url(), 'https://item.jd.com/123451.html')
  assert.match(await page.locator('#detail').textContent(), /重量 300g/)
  await submit('返回列表')
  await finish()
  const download = page.waitForEvent('download')
  await submit('打开京东，搜索波司登男士羽绒服，找出价格在一千元以内的三款，比较一下它们的价格和评价，然后导出清单')
  assert.match(await finish(), /下载/)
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
  assert.deepEqual(errors, [])
  console.log('JD browser and unpacked extension checks passed')
} finally {
  await browser.close()
}
