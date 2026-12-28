// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Page text is untrusted. Rebuild each destination from a known route and a
// validated public ID. Never execute a DOM click or accept a URL from the model.
export const sites = new Map([
  [
    'baidu',
    {
      name: '百度',
      home: 'https://www.baidu.com/',
      search: 'https://www.baidu.com/s',
      param: 'wd',
      result(url) {
        if (url.origin === 'https://baike.baidu.com' && /^\/item\/[^/]+(?:\/\d+)?\/?$/.test(url.pathname))
          return url.origin + url.pathname
      },
    },
  ],
  [
    'jd',
    {
      name: '京东',
      aliases: ['JD.com', 'JD'],
      home: 'https://www.jd.com/',
      search: 'https://search.jd.com/Search',
      param: 'keyword',
      products: true,
    },
  ],
  [
    'taobao',
    {
      name: '淘宝',
      home: 'https://www.taobao.com/',
      search: 'https://s.taobao.com/search',
      param: 'q',
      result(url) {
        const id = url.searchParams.get('id')
        if (
          ['https://item.taobao.com', 'https://detail.tmall.com'].includes(url.origin) &&
          url.pathname === '/item.htm' &&
          /^\d{5,20}$/.test(id)
        )
          return url.origin + '/item.htm?id=' + id
      },
    },
  ],
  [
    'zhihu',
    {
      name: '知乎',
      home: 'https://www.zhihu.com/',
      search: 'https://www.zhihu.com/search?type=content',
      param: 'q',
      result(url) {
        if (
          (url.origin === 'https://www.zhihu.com' && /^\/question\/\d+(?:\/answer\/\d+)?\/?$/.test(url.pathname)) ||
          (url.origin === 'https://zhuanlan.zhihu.com' && /^\/p\/\d+\/?$/.test(url.pathname))
        )
          return url.origin + url.pathname.replace(/\/$/, '')
      },
    },
  ],
  [
    'bilibili',
    {
      name: '哔哩哔哩',
      aliases: ['B站', '哔站', 'bilibili'],
      home: 'https://www.bilibili.com/',
      search: 'https://search.bilibili.com/all',
      param: 'keyword',
      result(url) {
        const video = url.pathname.match(/^\/(?:(?:zh-Hans|zh-Hant|en)\/)?video\/(BV[a-zA-Z0-9]{10}|av\d+)\/?$/)
        if (url.origin === 'https://www.bilibili.com' && video) return url.origin + '/video/' + video[1] + '/'
      },
    },
  ],
])

export function readLinks(site, items) {
  const resolve = sites.get(site)?.result
  if (!resolve || !Array.isArray(items) || items.length > 180) return []
  const links = new Map()
  for (const item of items) {
    if (typeof item?.href !== 'string' || item.href.length > 1000 || typeof item.title !== 'string') continue
    const title = item.title
      .replace(/[\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]/g, ' ')
      .trim()
      .slice(0, 120)
    if (!title) continue
    let url
    try {
      url = new URL(item.href)
    } catch {
      continue
    }
    if (url.username || url.password || url.port) continue
    const href = resolve(url)
    if (href && !links.has(href)) links.set(href, { site, title, href })
    if (links.size === 60) break
  }
  return [...links.values()]
}

export function pageIdentity(page) {
  const url = new URL(page.url)
  const identity = { origin: url.origin, path: url.pathname.replace(/\/$/, '') }
  if (page.action === 'search') {
    identity.results = true
    identity.param = sites.get(page.site).param
    identity.value = page.query
  } else if (page.action === 'detail') {
    if (page.item.sku) identity.sku = page.item.sku
    if (url.searchParams.has('id')) {
      identity.param = 'id'
      identity.value = url.searchParams.get('id')
    }
  }
  return identity
}
