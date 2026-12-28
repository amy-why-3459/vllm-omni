// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// No script on a remote website gets a channel to the microphone controller.
;(() => {
  if (location.port !== '7867' || location.pathname !== '/') return
  if (location.search === '?mode=connect') {
    chrome.runtime.sendMessage({ op: 'pair' }).then((binding) => {
      if (binding) window.opener?.postMessage({ type: 'browser-paired', binding }, location.origin)
    })
    return
  }
  window.addEventListener('message', async ({ source, origin, data }) => {
    if (source !== window || origin !== location.origin || data?.type !== 'browser-request') return
    const { id, request } = data
    let result = null
    try {
      result = await chrome.runtime.sendMessage(request)
    } catch {
      // The extension can be reloaded while the assistant is open.
    }
    window.postMessage({ type: 'browser-reply', id, result }, location.origin)
  })
  document.addEventListener('DOMContentLoaded', () => {
    document.documentElement.dataset.voiceBridge = '3'
  })
})()
