// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// MiniCPM-o 5.5 accepts one second of mono PCM16 and one JPEG per observation.
import {ROUND} from './engine.mjs'
import {fruitNames, colorNames, taskFor, targetFor} from './targets.mjs'

// Only synthetic silence can advance faster than the microphone clock.
const VISION_FPS = 3
const silence = new Int16Array(16000)
const silentAudio = pcm64(silence)

const tool = {
  type: 'function', name: 'slice_fruit',
  description: '按最新目标核对水果种类或果皮颜色，读取匹配水果中央的编号。没有目标时不调用。',
  parameters: {
    type: 'object', properties: { id: { type: 'integer', description: '水果中央显示的数字编号' } },
    required: ['id'],
  },
}

const targetTool = {
  type: 'function', name: 'set_target',
  description: '仅在“确认口令”时调用一次，按刚刚听到的完整语音切换目标。“听口令”表示话还没说完，此时必须等待。禁止根据画面中的水果切换。',
  parameters: {
    type: 'object', properties: {fruit: {type: 'string', description:
      '填水果名（' + fruitNames.join('、') + '）或颜色（' + colorNames.join('、') + '）。'
      + '保留组合和排除条件，例如红色和黄色、除了绿色都切、红色不要草莓、再加上绿色。'}},
    required: ['fruit'],
  },
}

export function sessionConfig(model, task, mic = false, speak = false) {
  const realtime = mic || speak
  return {
    model, modalities: speak ? ['text','audio'] : ['text'], temperature: 0,
    instructions: '你正在实时玩切水果。当前任务：' + (task || '等待指定水果或颜色') + '。'
      + (mic ? '用户的语音优先。画面提示“听口令”时只听不操作。出现“确认口令”时，调用 set_target，保留用户说的颜色和种类，不要把颜色换成水果名。' : '')
      + '每帧以画面顶部最新的“只切”指令为准。颜色只看完整果实的外皮，忽略叶片。匹配任一指定目标且未被排除时，立刻读取它中心的数字，调用 slice_fruit 出刀。'
      + '切完立刻看下一帧，连续出刀，不用等待确认。其他水果和炸弹都跳过，没有目标就等待。'
      + (speak ? '全程静默操作。仅当用户开口换目标时，简短回答“好，只切某某”。听到新指令要优先执行。禁止解说游戏。' : '只调用工具，不要说话。'),
    input_audio_format: 'pcm16', sample_rate_hz: 16000, turn_detection: null,
    overlap_policy: 'listen_only', playback_commit_policy: 'ack_only',
    audio: {input: {sample_rate_hz: 16000}},
    tools: mic ? [tool, targetTool] : [tool], extra_body: {
      auto_response: true, force_listen_count: ROUND * (realtime ? 1 : VISION_FPS) + Number(speak),
      ...(realtime ? {unit_receipts: true} : {clock: 'input'}),
      ls_speak_threshold: speak ? .3 : 1,
      slot_protocol: true, sliding_window_mode: 'off', listening_budget: 64, speaking_budget: 48,
    },
  }
}

export function parseCall(item) {
  if (item.name !== tool.name) return null
  try {
    const args = JSON.parse(item.arguments)
    if (!args || Object.keys(args).length !== 1 || !Number.isSafeInteger(args.id)) return null
    return args.id >= 1 && args.id <= 99 ? args.id : null
  } catch { return null }
}

function pcm64(pcm) {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength)
  let binary = ''
  for (let i = 0; i < bytes.length; i += 4096) binary += String.fromCharCode(...bytes.subarray(i, i + 4096))
  return btoa(binary)
}

function hasVoice(pcm) {
  return pcm.reduce((sum, sample) => sum + sample * sample, 0) / pcm.length > 180 ** 2
}

// Keep successive PCM chunks contiguous and acknowledge only completed playback.
export class VoicePlayback {
  constructor(context) {
    this.context = context
    this.next = 0
    this.sources = new Set()
    this.duration = new Map()
  }

  push(event, acknowledge) {
    const {response_id, item_id, sample_rate_hz: rate = 24000} = event
    const bytes = Uint8Array.from(atob(event.delta), c => c.charCodeAt(0))
    if (!bytes.length || bytes.length % 2 || (event.format && event.format !== 'pcm16')) return
    const samples = new DataView(bytes.buffer)
    const buffer = this.context.createBuffer(1, bytes.length/2, rate)
    const output = buffer.getChannelData(0)
    for (let i = 0; i < output.length; i++) output[i] = samples.getInt16(i*2,true) / 32768
    const source = this.context.createBufferSource()
    source.buffer = buffer
    source.connect(this.context.destination)
    const start = Math.max(this.next, this.context.currentTime)
    this.next = start + buffer.duration
    const total = (this.duration.get(response_id) || 0) + buffer.duration
    this.duration.set(response_id, total)
    const played_ms = Math.round(total * 1000)
    this.sources.add(source)
    source.onended = () => {
      if (!this.sources.delete(source)) return
      source.disconnect()
      acknowledge({type:'playback.ack', response_id, item_id, played_ms, committed_ms:played_ms})
    }
    source.start(start)
  }

  clear() {
    for (const source of this.sources) {
      source.onended = null
      source.stop()
      source.disconnect()
    }
    this.sources.clear()
    this.next = 0
  }
}

export class RealtimePlayer {
  constructor({endpoint, model, task, snapshot, onReady, onCall, onTarget, onText, onError, onListening, playback}) {
    Object.assign(this, {endpoint, model, task, snapshot, onReady, onCall, onTarget, onText, onError, onListening, playback})
    this.seen = new Set()
    this.audio = []
    this.seq = 0
    this.voiceUntil = 0
    this.closed = false
  }

  async connect(mic) {
    try {
      const url = new URL(this.endpoint)
      if (!['ws:', 'wss:'].includes(url.protocol) || !this.model.trim()) throw Error('请输入有效的 WebSocket 地址和模型名')
      if (mic && !this.stream) await this.openMic()
      if (this.closed) return
      url.searchParams.set('model', this.model)
      url.searchParams.set('duplex', '1')
      url.searchParams.set('autostart', '0')
      const socket = this.socket = new WebSocket(url)
      this.timeout = setTimeout(() => this.fail('连接超时，请确认模型服务已就绪'), 18000)
      const session = sessionConfig(this.model, this.task, mic, !!this.playback)
      this.inputClock = session.extra_body.clock === 'input'
      socket.onopen = () => this.send({type: 'session.update', session})
      socket.onmessage = e => {
        try { this.receive(JSON.parse(e.data)) }
        catch (error) { this.fail('处理模型消息失败：' + error.message) }
      }
      socket.onerror = () => this.fail('无法连接模型。请启动服务并检查地址，或观看实机回放。')
      socket.onclose = () => this.fail('模型连接已断开，请检查服务后重试。')
    } catch (err) {
      this.fail(err.name === 'NotAllowedError' ? '麦克风权限被拒绝，可关闭语音后重试。' : err.message)
    }
  }

  changeTask(task) {
    // The target is visible in the next frame. Instructions and tools are
    // immutable within a MiniCPM-o 5.5 session.
    if (this.closed) return
    this.task = task
    this.voiceUntil = 0
    this.audio = []
    this.awaitingFrame = true
  }

  async openMic() {
    if (!navigator.mediaDevices?.getUserMedia) throw Error('麦克风需要 HTTPS 或 localhost。')
    const context = this.context = new AudioContext({sampleRate: 16000})
    await context.resume()
    const stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true}})
    if (this.closed) { stream.getTracks().forEach(t => t.stop()); return }
    this.stream = stream
    await context.audioWorklet.addModule(new URL('./mic.js', import.meta.url))
    if (this.closed) return
    const node = this.node = new AudioWorkletNode(context, 'mono-pcm')
    node.port.onmessage = ({data}) => {
      if (this.closed || this.paused || !this.ready) return
      this.audio.push(data)
      if (this.audio.length > 12) this.audio.shift()
    }
    context.createMediaStreamSource(stream).connect(node).connect(context.destination)
  }

  send(data) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(data))
  }

  observe() {
    // Skip a tick when inference runs long. The next tick captures a fresh
    // board instead of queueing old frames behind an unfinished tool call.
    if (this.closed || this.paused || this.framePending) return
    if (this.socket.bufferedAmount > 1e6) { this.fail('模型连接拥堵，请检查网络后重试。'); return }
    const pcm = this.audio.length ? new Int16Array(16000) : silence
    const count = Math.min(10, this.audio.length)
    for (let i = 0; i < count; i++) pcm.set(this.audio.shift(), (10 - count + i) * 1600)
    // Recent microphone activity authorizes a voice change. It never switches
    // off the camera or starts a second session.
    if (count && hasVoice(pcm)) {
      if (!this.voiceUntil) this.onListening?.(true)
      this.voiceUntil = performance.now() + 4000
    } else if (this.voiceUntil && performance.now() >= this.voiceUntil) {
      this.voiceUntil = 0
      this.onListening?.(false)
    }
    // Never commit a guess made halfway through a fruit name. Wait until
    // the model has also received the end of the spoken command.
    this.speaking = this.voiceUntil > 0 && hasVoice(pcm.subarray(-3200))
    if (this.replyUntil && (this.speaking || this.seq >= this.replyUntil)) {
      this.replyUntil = 0
      this.send({type:'session.update',session:{extra_body:{force_listen_count:this.seq + ROUND}}})
    }
    const goal = this.voiceUntil ? (this.speaking ? '听口令' : '确认口令') : this.task
    this.awaitingFrame = false
    this.framePending = this.inputClock
    this.send({
      type: 'input_audio_buffer.append', format: 'pcm16', sample_rate_hz: 16000,
      audio: count ? pcm64(pcm) : silentAudio, duration_ms: 1000, audio_end_ms: ++this.seq * 1000,
      video_frames: [this.snapshot(goal)],
    })
  }

  receive(e) {
    if (this.closed) return
    if (e.type === 'error') return this.fail(e.error?.message || '模型会话出错')
    const connected = e.type === 'session.updated' && !this.ready && !this.warming
    if (connected && this.playback) {
      // The first speech unit can take several seconds to compile. Send one
      // empty board before starting the game clock or collecting microphone PCM.
      clearTimeout(this.timeout)
      this.warming = true
      this.timeout = setTimeout(() => this.fail('语音模型预热超时，请重试。'), 60000)
      this.observe()
      return
    }
    if (connected || (this.warming && e.type === 'input_audio_buffer.unit_done' && e.audio_end_us === 1000000)) {
      clearTimeout(this.timeout)
      this.warming = false
      this.ready = true
      this.onReady()
      this.timer = setInterval(() => this.observe(), this.inputClock ? 1000 / VISION_FPS : 1000)
    }
    if (e.type === 'input_audio_buffer.processed' && e.input_index === this.seq)
      this.framePending = false
    if (!this.paused && e.type === 'response.output_audio.delta' && e.delta) {
      this.replyId = e.response_id
      this.playback?.push(e, ack => this.send(ack))
    }
    if (this.replyUntil && e.type === 'response.output_audio.done' && e.response_id === this.replyId)
      this.replyUntil = this.seq
    if (!this.paused && e.type === 'response.output_audio_transcript.delta' && e.delta)
      this.onText?.(e.delta)
    // The arguments and the complete output item can both describe one call.
    const item = e.type === 'response.output_item.done' && e.item?.type === 'function_call'
      ? e.item : (e.type === 'response.function_call_arguments.done' && e.name ? e : null)
    if (!item?.call_id || this.seen.has(item.call_id)) return
    this.seen.add(item.call_id)
    let result
    if (this.warming) result = {ok:false, error:'warming_up'}
    else if (this.paused) result = {ok:false, error:'paused'}
    else if (item.name === targetTool.name) result = this.setVoiceTarget(item)
    else if (this.task === '' || this.awaitingFrame || this.voiceUntil) result = {ok:false, error:'awaiting_target', task:this.task}
    else {
      const id = parseCall(item)
      result = id === null ? {ok:false, error:'invalid_call'} : this.onCall(id)
    }
    this.send({type: 'conversation.item.create', item: {
      type: 'function_call_output', call_id: item.call_id, output: JSON.stringify(result),
    }})
    if (result.ok && item.name === targetTool.name && this.playback) {
      // Give the model a brief spoken turn to acknowledge the command.
      // The non-spoken slot keeps running even during forced listening.
      this.replyId = null
      this.replyUntil = this.seq + 3
      this.send({type:'session.update',session:{extra_body:{force_listen_count:0}}})
    }
    // The next observation consumes the tool result. Do not send response.create.
  }

  setVoiceTarget(item) {
    if (!this.stream || performance.now() >= this.voiceUntil) return {ok:false, error:'no_voice_command'}
    if (this.speaking) return {ok:false, error:'still_speaking', message:'目标尚未更新。请听完后半句，看到“确认口令”后重新调用 set_target。'}
    let args
    try { args = JSON.parse(item.arguments) } catch { return {ok:false, error:'invalid_call'} }
    if (!args || Object.keys(args).length !== 1 || typeof args.fruit !== 'string')
      return {ok:false, error:'invalid_target'}
    const rule = targetFor(args.fruit, targetFor(this.task))
    if (!rule || !this.onTarget(rule.label)) return {ok:false, error:'invalid_target'}
    this.changeTask(taskFor(rule.label))
    return {ok:true, target:rule.label}
  }

  pause(value) {
    this.paused = value
    this.voiceUntil = 0
    if (value) this.playback?.clear()
    this.audio = []
    this.stream?.getTracks().forEach(t => { t.enabled = !value })
  }

  fail(reason) {
    if (this.closed) return
    this.close()
    this.onError(reason)
  }

  disconnect() {
    clearTimeout(this.timeout)
    clearInterval(this.timer)
    if (!this.socket) return
    this.socket.onopen = this.socket.onmessage = this.socket.onerror = this.socket.onclose = null
    this.send({type: 'session.close'})
    this.socket.close()
    this.socket = null
  }

  close() {
    if (this.closed) return
    this.closed = true
    this.disconnect()
    this.playback?.clear()
    this.node?.disconnect()
    this.stream?.getTracks().forEach(t => t.stop())
    this.context?.close()
    this.audio = []
  }
}
