// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Runs in Chrome's isolated world only after the user clicks the toolbar action.
// Never read form values, follow links, or send the URL to the model.
function outlineAction(op, args) {
  if (location.protocol !== 'https:' || document.querySelector('input[type=password], iframe[src*="captcha" i]'))
    return null
  if (op === 'attach') {
    globalThis.voicePage = { href: location.href, doc: crypto.randomUUID() }
  }
  const state = globalThis.voicePage
  if (!state || state.href !== location.href || (op !== 'attach' && args.doc !== state.doc)) return null
  const { doc } = state
  if (op === 'scroll') {
    const root = document.scrollingElement
    const start = root.scrollTop
    const step = Math.round(root.clientHeight * 0.78)
    const top = { up: start - step, down: start + step, top: 0, bottom: root.scrollHeight }[args.direction]
    if (!Number.isFinite(top)) return null
    window.scrollTo({ top, behavior: 'instant' })
    return { doc, delta: Math.sign(root.scrollTop - start) }
  }
  if (op === 'jump') {
    const selected = state.outline?.[args.index - 1]
    if (
      !selected ||
      !selected.node.isConnected ||
      !selected.node.getClientRects().length ||
      selected.node.innerText.trim().slice(0, 120) !== selected.title
    )
      return null
    selected.node.scrollIntoView({ behavior: 'instant', block: 'start' })
    return { doc, index: args.index }
  }
  if (op !== 'attach' && op !== 'read') return null
  state.outline = []
  for (const node of document.querySelectorAll('h1,h2,h3,[role=heading]')) {
    if (!node.getClientRects().length || node.closest('form,nav,aside,footer,[contenteditable],[aria-hidden=true]'))
      continue
    const title = node.innerText?.trim().slice(0, 120)
    if (title) state.outline.push({ node, title })
    if (state.outline.length === 60) break
  }
  return { doc, title: document.title.slice(0, 100), items: state.outline.map(({ title }) => ({ title })) }
}
