// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Only public product fields are collected. Never scrape the whole page or account widgets.
;(() => {
  const parent = window.opener
  if (!parent) return
  const allowed = new Set(['http://127.0.0.1:7867', 'http://localhost:7867'])
  const field = (node, selector, max) =>
    node.querySelector(selector)?.textContent?.replace(/\s+/g, ' ').trim().slice(0, max) || ''
  function extract(card, sku, link) {
    const img = card.querySelector(link ? 'img' : '#spec-img,.preview img,[class*="mainImage" i] img')
    const title = link
      ? field(card, '.p-name em,[class*="title" i]', 120) || img?.alt || link.title
      : field(card, '.sku-name,h1,[class*="productTitle" i],[class*="skuName" i]', 120)
    if (!title?.trim()) return null
    const price = field(
      card,
      link
        ? '.p-price .price,.p-price,.price,.price-current,[class*="price" i]'
        : '.summary-price .price,.itemInfo-wrap .price,.price-current,.price,[class*="salePrice" i]',
      48,
    )
      .replace(/[,，\s]/g, '')
      .match(/\d+(?:\.\d{1,2})?/)
    const src = img?.getAttribute('data-lazy-img') || img?.getAttribute('data-src') || img?.currentSrc || img?.src
    return {
      sku,
      title: title.trim().slice(0, 120),
      image: src?.startsWith('//') ? 'https:' + src : src,
      price: price ? Number(price[0]) : null,
      reviews: field(
        card,
        link
          ? '.p-commit,.comment-count,[class*="comment" i],[class*="evaluate" i]'
          : '#comment-count,.comment-count,[class*="commentCount" i]',
        38,
      ),
      shop: field(card, '.p-shop,.shop-name,.name .shopName,[class*="shopName" i]', 60),
      specs: field(
        card,
        '.p-attr,.parameter2,#parameter2,.Ptable,.product-intro .summary-spec,[class*="attribute" i]',
        180,
      ),
    }
  }
  function collect() {
    const rows = new Map()
    const root = document.querySelector('#J_goodsList,#goods-list,.gl-warp') || document
    for (const link of root.querySelectorAll('a[href*="item.jd.com/"]')) {
      const id = link.href.match(/^https:\/\/item\.jd\.com\/(\d{5,18})\.html(?:[?#]|$)/)?.[1]
      if (!id || rows.has(id)) continue
      const card = link.closest('[data-sku],.gl-item,[class*="goodsItem" i]') || link
      if (!card.getClientRects().length || !card.querySelector('img')) continue
      const row = extract(card, id, link)
      if (row) rows.set(id, row)
      if (rows.size === 60) break
    }
    return [...rows.values()]
  }
  let last = 0
  window.addEventListener('message', ({ source, origin, data }) => {
    if (source !== parent || !allowed.has(origin) || data?.type !== 'jd-read-v2') return
    if (!Number.isSafeInteger(data.id) || data.id <= last) return
    last = data.id
    const page = new URL(location.href)
    const sku = page.hostname === 'item.jd.com' && page.pathname.match(/^\/(\d{5,18})\.html$/)?.[1]
    const query = page.hostname === 'search.jd.com' && page.searchParams.get('keyword')
    if (!query && !sku) return
    const items = sku ? [extract(document, sku)].filter(Boolean) : collect()
    parent.postMessage({ type: 'jd-items-v2', id: last, query, sku, items }, origin)
  })
})()
