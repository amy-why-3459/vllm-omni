// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// A headless browser cannot click Chrome's toolbar. Give only the disposable
// fixture extension a grant for a synthetic origin, then invoke its real handler.
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { cp, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
const { chromium } = createRequire(import.meta.url)('playwright-core')
const ext = await mkdtemp(join(tmpdir(), 'voice-browser-'))
let browser
try {
  await cp(new URL('./extension/', import.meta.url), ext, { recursive: true })
  const manifest = join(ext, 'manifest.json')
  const config = JSON.parse(await readFile(manifest, 'utf8'))
  assert.equal(config.host_permissions, undefined)
  config.host_permissions = ['https://manual.example.test/*']
  await writeFile(manifest, JSON.stringify(config))
  browser = await chromium.launchPersistentContext('', {
    headless: true,
    executablePath: process.env.CHROMIUM || chromium.executablePath(),
    args: ['--headless=new', '--disable-gpu', '--disable-extensions-except=' + ext, '--load-extension=' + ext],
  })
  const controller = browser.pages()[0]
  const errors = []
  controller.on('pageerror', (e) => errors.push(e.message))
  await controller.goto('http://127.0.0.1:7867/?mode=browser')
  await controller.waitForSelector('#attach', { timeout: 5000 })
  const page = await browser.newPage()
  await page.route('**/*', (route) =>
    route.fulfill({
      contentType: 'text/html; charset=utf-8',
      body: `
    <title>示例文档</title><body style="height:5000px">
    <nav><h2>导航</h2></nav><h1>安装</h1><h2 hidden>隐藏</h2><form><h2>表单标题</h2><input value="secret"></form>
    <h2 style="margin-top:1800px">使用说明</h2><h3>常见问题</h3></body>`,
    }),
  )
  await page.goto('https://manual.example.test/docs')
  const worker = browser.serviceWorkers()[0] || (await browser.waitForEvent('serviceworker'))
  async function grant() {
    await worker.evaluate(async () => {
      const [tab] = await chrome.tabs.query({ url: 'https://manual.example.test/*' })
      await attach(tab)
    })
  }
  async function submit(text) {
    await controller.fill('#command', text)
    await controller.press('#command', 'Enter')
    await controller.waitForFunction(() => document.getElementById('cancel').hidden)
    return controller.locator('#status').textContent()
  }
  await grant()
  assert.equal(await controller.locator('.result').count(), 0)
  await controller.click('#attach')
  await controller.waitForSelector('#cancel')
  await controller.click('#cancel')
  await grant()
  assert.equal(await controller.locator('.result').count(), 0)
  await controller.click('#attach')
  await controller.waitForSelector('#cancel')
  await worker.evaluate(async () => {
    for (let count = 0; !waiting && count < 50; count++) await new Promise((resolve) => setTimeout(resolve, 20))
  })
  await grant()
  await controller
    .waitForSelector('.result', { timeout: 4000 })
    .catch(async () => assert.fail((await controller.locator('#status').textContent()) + ' ' + errors.join()))
  assert.deepEqual(await controller.locator('.result strong').allTextContents(), ['安装', '使用说明', '常见问题'])
  assert.match(await submit('跳到第二节'), /使用说明/)
  assert.ok(await page.evaluate(() => scrollY > 1500))
  assert.match(await submit('回到顶部'), /滚动/)
  assert.equal(await page.evaluate(() => scrollY), 0)
  await page.locator('h3').evaluate((node) => (node.textContent = '新标题'))
  assert.match(await submit('打开第三个'), /变化/)
  assert.match(await submit('查看目录'), /3 个标题/)
  assert.match(await submit('打开标题包含新标题的章节'), /已定位/)
  await page.evaluate(() => history.pushState(null, '', '/other'))
  assert.match(await submit('向下滑'), /变化/)
  await controller.click('#attach')
  assert.equal(await controller.locator('.result').count(), 0)
  assert.deepEqual(errors, [])
  console.log('Manual page attachment and outline navigation passed')
} finally {
  await browser?.close()
  await rm(ext, { recursive: true, force: true })
}
