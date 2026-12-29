// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { START } from './actions.mjs'
import { sites } from './sites.mjs'

const $ = (id) => document.getElementById(id)
for (const [key, site] of sites) $('engine').add(new Option(site.name, key))

// The start tab shares the controller's microphone and command queue. It never
// requests a second recording session or accepts a destination from the URL.
if (location.search === '?mode=connect') {
  document.body.textContent = '正在连接浏览器扩展…'
} else if (location.href === new URL(START, location.href).href && window.opener) {
  document.title = '新标签页 · MiniCPM-o 5.5'
  $('headline').textContent = '新标签页'
  $('intro').textContent = '选择网站或输入关键词，开启语音后也可以说“打开京东”'
  $('command').placeholder = '搜索内容或输入指令'
  $('status').textContent = ''
  $('dock').hidden = $('modeLink').hidden = $('install').hidden = true
  $('openBrowser').remove()
  const back = document.createElement('a')
  back.href = './?mode=browser'
  back.textContent = '返回助手'
  back.onclick = (event) => {
    if (window.opener && !window.opener.closed) {
      event.preventDefault()
      window.opener.focus()
      window.close()
    }
  }
  $('health').replaceWith(back)
  function submit(text) {
    if (!window.opener || window.opener.closed) {
      $('status').textContent = '助手页已关闭，请点击“返回助手”重新开始。'
      return
    }
    window.opener.postMessage({ type: 'start-command', text, site: $('engine').value }, location.origin)
  }
  $('form').onsubmit = (event) => {
    event.preventDefault()
    submit($('command').value)
  }
  $('engine').onchange = () =>
    window.opener?.postMessage({ type: 'start-site', site: $('engine').value }, location.origin)
  for (const button of $('sites').querySelectorAll('[data-command]'))
    button.onclick = () => submit(button.dataset.command)
  window.addEventListener('message', ({ origin, source, data }) => {
    if (origin !== location.origin || source !== window.opener) return
    if (data?.type === 'start-status') $('status').textContent = data.label
    if (data?.type === 'start-site' && sites.has(data.site)) $('engine').value = data.site
  })
  window.opener.postMessage({ type: 'start-ready' }, location.origin)
  $('command').focus()
} else {
  await import('./app.mjs')
}
