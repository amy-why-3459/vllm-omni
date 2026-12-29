// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import { forbidden, number } from './actions.mjs'

// The model can suggest a question and copy a product noun from the transcript.
// Only local code can select SKUs, compare prices or form a destination.
const categories =
  /羽绒服|羽绒衣|蓝牙耳机|耳机|显示器|笔记本电脑|笔记本|平板电脑|手机壳|手机|相机|运动鞋|跑鞋|智能门锁|洗衣机|冰箱|咖啡机|扫地机器人|空气净化器|双肩包|背包|键盘|鼠标|冲锋衣|充电宝|电动牙刷/
const features = [
  ['男款', /男款|男士|男生|男装|男朋友|爸爸|老公|男的|男用|男穿/],
  ['女款', /女款|女士|女生|女装|女朋友|妈妈|老婆|女的|女用|女穿/],
  ['通勤', /通勤|上班|上下班/],
  ['户外', /户外|爬山|徒步|登山|露营/],
  ['休闲', /休闲|日常/],
  ['防风', /防风|挡风/],
  ['保暖', /保暖|暖和|怕冷|御寒|极寒/],
  ['加厚', /加厚|厚实/],
  ['中长款', /中长款?/],
  ['长款', /(?<!中)长款/],
  ['短款', /短款/],
  ['连帽', /连帽|带帽/],
  ['可拆帽', /可拆卸帽|可拆帽|脱卸帽/],
  ['轻薄', /轻薄|轻便|轻盈|轻量/],
  ['鹅绒', /鹅绒/],
  ['鸭绒', /鸭绒/],
  ['工装', /工装/],
  ['毛领', /毛领/],
  ['办公', /办公|写代码|编程/],
  ['游戏', /游戏|电竞/],
  ['运动', /运动|跑步/],
  ['降噪', /降噪/],
  ['无线', /无线/],
  ['续航', /续航/],
  ['拍照', /拍照|摄影/],
  ['防水', /防水/],
  ['护眼', /护眼/],
  ['高刷', /高刷|高刷新率/],
]
const exclusive = [
  ['男款', '女款'],
  ['通勤', '户外', '休闲'],
  ['中长款', '长款', '短款'],
  ['办公', '游戏'],
]
const normalize = (s) =>
  s
    .normalize('NFKC')
    .replace(/\s+/g, '')
    .replace(/[。！？!?]+$/g, '')
    .replace(/羽绒衣/g, '羽绒服')
const questionWords = /预算|价格|价位|多少钱|元以内/
const priceWords =
  /(?:预算|不超过|最多|最高|控制在|上限|不高于|低于|小于)(?:是|在|大概|大约|为)?([零一二三四五六七八九十百千万两\d.]+)|([零一二三四五六七八九十百千万两\d.]+)(?:块钱|块|元|以内|以下)/
const generic =
  /^(?:东西|商品|产品|什么|点东西|好物|这款|那款|这个|那个|随便|推荐|买东西|买|我想买|我想买点东西|你好|在吗|帮我选)$/
export function initial() {
  return { product: '', wants: [], avoid: [], budget: null, anyPrice: false, strict: false, asked: 0, extra: [] }
}
export function intent(prev, event) {
  const s = normalize(event.spoken || '')
  if (
    !s ||
    s.length > 160 ||
    forbidden.test(s.replace(/想购买|打算购买/g, '')) ||
    /收件|银行卡|实名|手机号|身份证|[/:=&#%]|买它|买了吧|直接买|帮我买下|替我买|帮我买第/.test(s)
  )
    throw Error('我可以帮你选款、比较，但不会操作账户或下单。')
  if (/^(?:重来|重新选|重新开始|换个东西|清空需求|重置|取消)$/.test(s)) return { reset: true }
  if (/^(?:请|帮我)?(?:停止任务|停一下|停止|别说了|暂停)$/.test(s)) return { stop: true }
  if (
    /^(?:算了|不买了|不需要了)|^(?:我)?(?:不想|不要|别)(?:买|找|搜|推荐)|(?:取消|别|不要|不想)(?:比较|对比|打开|搜索)/.test(
      s,
    )
  )
    throw Error('已跳过这句，没有更改选购条件。')
  const pair = s.match(
    /第?([一二三四五六七八九十两\d]+)(?:款|件|个|号)?(?:和|跟|与|、)(?:第)?([一二三四五六七八九十两\d]+)(?:款|件|个|号|$)/,
  )
  const compare =
    !!pair ||
    /哪(?:个|款|件)(?:更|最|适合|便宜)|谁更|对比|比较(?!喜欢|在意|注重|看重|偏好|想要|怕冷)|区别|差别|哪个好|哪款好|怎么选|有什么不同/.test(
      s,
    )
  const direct =
    compare || /直接推荐|推荐一下|直接找|先看看|直接看|不用问|看结果|随便|都行|都可以|跳过|哪款|哪个更/.test(s)
  const purchase = /(?:想买|要买|想购买|打算买|换成|改看|想找|找一|搜一下|搜索|想要一|想看一|买一|找个|看一下)/.test(s)
  const found = s.match(categories)?.[0]
  if (!prev.product && !found && (generic.test(s) || /^(?:我)?想买(?:点|个|一件|一些)?东西$/.test(s)))
    return { needProduct: true }
  const hint = typeof event.product === 'string' ? normalize(event.product) : ''
  let product = found || ''
  if (prev.product && !purchase && prev.product.endsWith(product) && product) product = prev.product
  if (
    !product &&
    (!prev.product || purchase) &&
    hint.length >= 2 &&
    hint.length <= 36 &&
    s.includes(hint) &&
    !generic.test(hint) &&
    /^[\p{Script=Han}a-zA-Z0-9.+_-]+$/u.test(hint)
  )
    product = hint
  if (!product && (purchase || !prev.product) && !compare) {
    const noun = s
      .replace(
        /^(?:请|帮我|给我|我|打算|想要|想|需要|准备|要|找|买|看一下|看看|选|挑|推荐|搜一下|搜索|换成|改看|在京东|京东|购买|一下|点|个|一[件个副双台部款只套把支条块瓶本袋张对]|些)+/,
        '',
      )
      .split(/[,，。；]|预算|不超过|价格|用于|用来/)[0]
    if (
      noun.length >= 2 &&
      noun.length <= 36 &&
      !generic.test(noun) &&
      !(prev.product && features.some(([, pattern]) => pattern.test(noun)) && /的$|^换成|^改看/.test(s)) &&
      /^[\p{Script=Han}a-zA-Z0-9.+_-]+$/u.test(noun) &&
      !/^\d+$|^(?:不要|停止|继续|返回|比较|对比|怎么|有什么)/.test(noun)
    )
      product = noun
  }
  if (!product && !prev.product) return { needProduct: true }
  const change = !!product && product !== prev.product
  const state = change ? initial() : structuredClone(prev)
  state.product = product || prev.product
  const money = s.match(priceWords) || (prev.product && s.match(/^([零一二三四五六七八九十百千万两\d.]+)$/))
  if (/预算不限|不限预算|价格不限|不考虑价格|没有预算限制|预算不限制|先不看价格|不限价|不设预算/.test(s)) {
    state.anyPrice = true
    state.budget = null
    state.strict = false
  } else if (money) {
    const amount = number(money[1] || money[2])
    if (!Number.isFinite(amount) || amount <= 0 || amount > 1e8)
      throw Error('请把预算说成一个明确的金额，例如八百元以内。')
    state.budget = amount
    state.anyPrice = false
    state.strict = /低于|小于/.test(s)
  }
  const before = JSON.stringify([state.wants, state.avoid, state.extra])
  const terms = [...features]
  for (const brand of s.match(
    /波司登|鸭鸭|伯希和|雪中飞|雅鹿|苹果|小米|华为|索尼|联想|海尔|美的|荣耀|三星|飞利浦|漫步者/g,
  ) || [])
    terms.push([brand, brand])
  for (const m of s.matchAll(/(?:\d+(?:\.\d+)?(?:英寸|寸|GB|TB|Hz|毫安|升|公斤)|[248]K)/gi)) terms.push([m[0], m[0]])
  for (const m of s.matchAll(
    /(?:只要|喜欢|偏好|必须有|要有|不要|排除|品牌选)([\p{Script=Han}a-zA-Z0-9]{2,12})(?=[,，。]|$)/gu,
  )) {
    const word = m[1].replace(/的$/, '')
    if (
      !features.some(([, pattern]) => pattern.test(word)) &&
      word.length >= 2 &&
      !/预算|价格|比较|推荐|随便|商品/.test(word)
    )
      terms.push([word, word])
  }
  let recognized = false
  for (const [name, pattern] of terms) {
    const pos = typeof pattern === 'string' ? s.indexOf(pattern) : s.search(pattern)
    if (pos === -1) continue
    recognized = true
    const negative = /(?:不要|不想要|排除|不喜欢|不需要|不选|不考虑|不带|不爱)$/.test(s.slice(0, pos))
    const group = exclusive.find((g) => g.includes(name)) || [name]
    state.wants = state.wants.filter((w) => (negative ? w !== name : !group.includes(w)))
    state.avoid = state.avoid.filter((w) => w !== name)
    if (negative) state.avoid.push(name)
    else state.wants.push(name)
  }
  if (state.wants.length + state.avoid.length > 14) throw Error('偏好太多了，重选一次或只保留最重要的几项吧。')
  const changed = before !== JSON.stringify([state.wants, state.avoid, state.extra])
  if (
    !change &&
    !recognized &&
    !compare &&
    !direct &&
    !money &&
    !state.anyPrice &&
    !product &&
    s.length <= 22 &&
    /^[\p{Script=Han}a-zA-Z0-9]+$/u.test(s) &&
    !/^\d+$|[不没别]|预算|价格|哪|怎么|多少|第一|第二|自己穿|自用|自己用|给我自己|送人|给家人/.test(s)
  ) {
    const extra = s
      .replace(/^(?:我|想要|最好|主要|需要|偏向|更喜欢|比较喜欢|喜欢|用来|要|想)+/, '')
      .replace(/[的吧]+$/, '')
    if (extra.length >= 2) state.extra = [...new Set([...state.extra, extra])].slice(-3)
  }
  const indexes = compare
    ? [...s.matchAll(/第([一二三四五六七八九十两\d]+)|([一二三四五六七八九十两\d]+)号/g)].map((m) =>
        number(m[1] || m[2]),
      )
    : []
  const selected = pair && indexes.length < 3 ? [number(pair[1]), number(pair[2])] : indexes
  return {
    state,
    change,
    refined: !change && changed,
    compare,
    direct,
    selected,
    cheaper: /便宜|低价|最省|价钱更低|价格更低|价格最低/.test(s),
    samePair: /这两|那两|刚才|哪个更|哪款更/.test(s),
    limit: /前三|三款|三个|三件|全部/.test(s) ? 3 : 2,
    question: typeof event.question === 'string' ? event.question : '',
  }
}

function tagsFor(row) {
  const raw = [row.title, row.description, row.specs].join(' ')
  const both = /男女|情侣|中性/.test(raw)
  const tags = features.filter(([, p]) => p.test(raw)).map(([k]) => k)
  if (/男/.test(raw) && !tags.includes('男款')) tags.push('男款')
  if (/女/.test(raw) && !tags.includes('女款')) tags.push('女款')
  if (both) tags.push('男款', '女款')
  return [...new Set(tags)]
}

export function shortlistFor(state, rows) {
  const seen = new Set(),
    out = []
  const terms = [...state.wants, ...state.extra]
  for (const row of rows) {
    const tags = tagsFor(row)
    const haystack = normalize([row.brand, row.title, row.description, row.specs, ...tags].join(' ')).toLowerCase()
    const has = (t) => haystack.includes(t.toLowerCase())
    if (state.avoid.some(has)) continue
    if (state.wants.includes('男款') && tags.includes('女款') && !tags.includes('男款')) continue
    if (state.wants.includes('女款') && tags.includes('男款') && !tags.includes('女款')) continue
    if (state.budget && row.price != null && (state.strict ? row.price >= state.budget : row.price > state.budget))
      continue
    const matches = terms.filter(has)
    const missing = terms.filter((t) => !has(t))
    const key = row.title.split(/【店长推荐】|【明星同款】/)[0].trim()
    const verified = !state.budget || row.price != null
    const score = matches.reduce((sum, t) => sum + (['男款', '女款'].includes(t) ? 1 : 4), 0)
    out.push({ ...row, verified, tags, matches, missing, score, key })
  }
  out.sort(
    (a, b) => Number(b.verified) - Number(a.verified) || b.score - a.score || (state.budget ? a.price - b.price : 0),
  )
  const priced = state.budget && out.some((row) => row.verified)
  return out
    .filter((row) => !priced || row.verified)
    .filter((row) => {
      if (seen.has(row.key) || seen.has(row.sku)) return false
      seen.add(row.key)
      seen.add(row.sku)
      return true
    })
    .slice(0, 3)
}

export function ask(turn, rows) {
  const s = turn.state
  if (turn.direct || s.asked >= 2) return ''
  const detail = s.wants.length || s.extra.length || s.avoid.length
  if (detail && (s.anyPrice || s.budget || s.asked)) return ''
  let q = turn.question.trim()
  if (
    !/^[\p{Script=Han}a-zA-Z0-9 ，、,？?或]{5,60}[？?]$/u.test(q) ||
    forbidden.test(q) ||
    /多少岁|住址|电话|地址|年龄|微信|联系|姓名|邮箱|身份|便宜|最贵|\d+元|打开|点击|扫码/.test(q)
  )
    q = ''
  if ((s.budget || s.anyPrice || (rows.length && !rows.some((r) => r.price))) && questionWords.test(q)) q = ''
  if (s.wants.some((w) => q.includes(w)) || (s.asked && q === s.lastQuestion)) q = ''
  if (s.product === '羽绒服' && !detail && !s.asked && !/通勤|户外|男款|女款|场合|场景|用途|保暖|轻薄/.test(q))
    q = '平时通勤穿，还是更看重户外保暖？'
  if (q) return q
  if (detail && !s.budget && !s.anyPrice && rows.some((r) => r.price)) return '预算上限大概是多少？也可以说预算不限。'
  if (detail) return ''
  if (s.asked)
    return s.lastQuestion && questionWords.test(s.lastQuestion)
      ? '主要用在哪些场景？也可以说直接推荐。'
      : '还有什么必须满足的条件？也可以说直接推荐。'
  if (/耳机/.test(s.product)) return '你主要在通勤、运动还是办公时用？更在意降噪还是续航？'
  if (/显示器|电脑/.test(s.product)) return '主要用来办公还是玩游戏？对尺寸有什么要求？'
  return s.budget || s.anyPrice
    ? '你主要打算怎么用？有什么特别在意的功能吗？'
    : '你主要打算怎么用？有什么特别在意的功能或预算吗？'
}
export function labelFor(row) {
  const brand =
    row.brand ||
    row.title.match(
      /^(波司登|鸭鸭|伯希和|雪中飞|雅鹿|苹果|小米|华为|索尼|联想|海尔|美的|荣耀|三星|飞利浦|漫步者)/,
    )?.[1] ||
    ''
  const specs = (row.title + ' ' + row.specs).match(/(?:\d+(?:\.\d+)?(?:英寸|寸|GB|TB|Hz|毫安|升|公斤)|[248]K)/gi) || []
  const key = [...new Set([...specs, ...row.tags.filter((t) => !['男款', '女款'].includes(t))])].slice(0, 3)
  const desc = key.length ? key.join('、') : row.title.slice(0, 19)
  return brand && !desc.includes(brand) ? brand + '，' + desc : desc
}
function spokenLabel(row) {
  const [brand, detail] = labelFor(row).split('，')
  const cut = row.tags.find((t) => ['中长款', '长款', '短款', '工装', '连帽'].includes(t))
  if (!detail || !cut || !row.title.includes('羽绒')) return labelFor(row)
  const traits = row.tags.filter((t) => !['男款', '女款', cut, '加厚'].includes(t)).slice(0, 2)
  const fit = (row.tags.includes('加厚') ? '加厚' : '') + cut
  return brand + '的' + fit + (traits.length ? '，主打' + traits.join('和') : '')
}

export function speechText(text) {
  const cn = '零一二三四五六七八九'
  // Some local Chinese voices silently drop Arabic digits.
  return text.replace(/\d+(?:\.\d+)?/g, (digits) => {
    const [value, decimal] = digits.split('.')
    const read = (word) => [...word].map((d) => cn[d]).join('')
    let result = ''
    const fraction = decimal ? '点' + read(decimal) : ''
    if (value.length > 4 || value.startsWith('0')) return read(value) + fraction
    for (const [i, d] of [...value].entries()) {
      const power = value.length - 1 - i
      if (d !== '0') result += cn[d] + ['', '十', '百', '千'][power]
      else if (!result.endsWith('零')) result += '零'
    }
    return result.replace(/^一十/, '十').replace(/(.)零$/, '$1') + fraction
  })
}

export function explain(turn, shown) {
  const { state: s, compare, selected, limit } = turn
  const indexes = selected.length ? [...new Set(selected)] : shown.slice(0, limit).map((_, i) => i + 1)
  const rows = indexes.map((n) => shown[n - 1])
  if (rows.some((r) => !r) || (compare && indexes.length < 2))
    return { say: '请按卡片上的编号选两款，或放宽条件再试。', indexes: [], error: 'invalid_selection' }
  if (!shown.length)
    return { say: '没有符合当前条件的商品，试着调整预算或者减少一个要求吧。', indexes: [], error: 'empty' }
  const [a, b] = rows
  const ordinal = (n) => '第' + '零一二三'[n] + '款'
  const priceWarning = s.budget && rows.some((r) => !r.verified) ? '有商品没有公开价格，暂时不能确认是否在预算内。' : ''
  let say = ''
  if (compare) {
    say = rows
      .map((r, i) => ordinal(indexes[i]) + '是' + spokenLabel(r) + (r.price ? '，' + r.price + '元' : '') + '。')
      .join('')
    if (rows.length === 2 && a.price && b.price && a.price !== b.price)
      say += '两款相差' + Number(Math.abs(a.price - b.price).toFixed(2)) + '元。'
    if (!rows.some((r) => r.price) && !priceWarning) say += '页面没有标价。'
    if (turn.cheaper) {
      if (rows.some((r) => !r.price)) say += '价格不全，没法判断哪款更便宜。'
      else {
        const min = Math.min(...rows.map((r) => r.price))
        const cheapest = indexes.filter((_, i) => rows[i].price === min)
        say += cheapest.length === indexes.length ? '价格一样。' : cheapest.map(ordinal).join('和') + '价格最低。'
      }
    }
  } else if (a.matches.length) {
    say =
      (turn.refined && s.wants.includes('户外') && a.matches.includes('户外')
        ? '如果主要在户外穿，我会优先选'
        : '我会先看') +
      spokenLabel(a) +
      '。'
    if (b && !a.missing.length && !s.budget && !a.matches.includes('户外')) say += '想和哪一款比一比？'
  } else say = '先看看' + labelFor(a) + '。' + (b ? '还可以对比' + labelFor(b) + '。' : '')
  const best = rows.reduce((r, x) => (x.score > r.score ? x : r), a)
  if (compare && !turn.cheaper && best.matches.length && rows.some((r) => r.score < best.score))
    say +=
      '按你在意的' +
      (best.matches
        .filter((t) => !['男款', '女款'].includes(t))
        .slice(-2)
        .join('和') || best.matches[0]) +
      '，我更推荐' +
      ordinal(indexes[rows.indexOf(best)]) +
      '。'
  if (best.missing.length) say += '商品信息还没确认' + best.missing.slice(0, 2).join('和') + '。'

  return { say: (say + priceWarning).slice(0, 225), indexes: compare ? indexes : [1] }
}
