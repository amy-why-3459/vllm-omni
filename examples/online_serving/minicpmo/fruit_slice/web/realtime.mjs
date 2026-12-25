// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// MiniCPM-o 5.5 accepts one second of mono PCM16 and one JPEG per observation.
import {fruitNames} from './engine.mjs'

const tool = {
  type: 'function', name: 'slice_fruit',
  description: '只切用户指定种类的水果，先核对种类，再读取果实中央的编号。没有目标时不调用。',
  parameters: {
    type: 'object', properties: { id: { type: 'integer', description: '水果中央显示的数字编号' } },
    required: ['id'],
  },
}

const targetTool = {
  type: 'function', name: 'set_target',
  description: '仅当听到用户用语音点名一种水果时调用，切换此后唯一允许切的水果。禁止根据画面切换。',
  parameters: {
    type: 'object', properties: {fruit: {type: 'string', enum: fruitNames}},
    required: ['fruit'],
  },
}

export function sessionConfig(model, task, listening = false) {
  return {
    model, modalities: ['text'], temperature: 0,
    instructions: listening
      ? '听清用户的语音指令。用户要切哪一种水果？只调用 set_target，传入用户说的水果名。没有听清不要猜，不要说话。'
      : '你在实时玩切水果。当前任务：' + task + '。'
      + '已指定目标后无需等待用户说话。每一帧先辨认水果种类，只看目标水果中央的数字，立刻用 slice_fruit 切它。'
      + '多个目标时一帧切一个。其他水果和炸弹全部跳过。看不到目标就安静等待，不猜编号，不重复调用。'
      + '工具返回 wrong_target 表示选错了，保持原目标并重新观察。不要解说。',
    input_audio_format: 'pcm16', sample_rate_hz: 16000, turn_detection: null,
    overlap_policy: 'listen_only', playback_commit_policy: 'ack_only',
    audio: {input: {sample_rate_hz: 16000}},
    tools: listening ? [targetTool] : [tool], extra_body: {
      auto_response: true, force_listen_count: 0, unit_receipts: true,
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

export class RealtimePlayer {
  constructor({endpoint, model, task, snapshot, onReady, onCall, onTarget, onText, onError, onListening}) {
    Object.assign(this, {endpoint, model, task, snapshot, onReady, onCall, onTarget, onText, onError, onListening})
    this.seen = new Set()
    this.audio = []
    this.seq = 0
    this.voiceUntil = 0
    this.listening = task === ''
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
      socket.onopen = () => this.send({type: 'session.update', session: sessionConfig(this.model, this.task, this.listening)})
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

  changeTask(task, firstAudio = null) {
    // The duplex protocol fixes instructions at session creation. Keep the
    // current game and microphone, but discard any replies from the old goal.
    if (this.closed) return
    this.disconnect()
    this.ready = false
    this.seen.clear()
    this.seq = this.voiceUntil = 0
    this.audio = []
    this.task = task
    this.listening = !task || !!firstAudio
    this.firstAudio = firstAudio
    if (!firstAudio) this.preRoll = null
    if (firstAudio) this.onListening?.(true)
    this.connect(!!this.stream)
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
      if (this.closed || this.paused || !this.started) return
      this.audio.push(data)
      if (this.audio.length > 12) this.audio.shift()
    }
    context.createMediaStreamSource(stream).connect(node).connect(context.destination)
  }

  send(data) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(data))
  }

  observe() {
    if (this.closed || this.paused) return
    if (this.socket.bufferedAmount > 1e6) { this.fail('模型连接拥堵，请检查网络后重试。'); return }
    const pcm = new Int16Array(16000)
    const count = Math.min(10, this.audio.length)
    for (let i = 0; i < count; i++) pcm.set(this.audio.shift(), (10 - count + i) * 1600)
    // Give speech its own clean context. A previous fruit name or a visible
    // distractor must not be mistaken for the new spoken instruction.
    if (count && pcm.reduce((sum, sample) => sum + sample * sample, 0) / pcm.length > 180 ** 2) {
      if (!this.listening) return this.changeTask(this.task, pcm)
      this.voiceUntil = performance.now() + 4000
    }
    if (this.stream && !this.listening) this.preRoll = pcm
    if (this.listening && this.task && this.seq >= 5 && performance.now() >= this.voiceUntil) {
      this.onListening?.(false)
      return this.changeTask(this.task)
    }
    this.sendFrame(pcm)
  }

  sendFrame(pcm) {
    this.send({
      type: 'input_audio_buffer.append', format: 'pcm16', sample_rate_hz: 16000,
      audio: pcm64(pcm), duration_ms: 1000, audio_end_ms: ++this.seq * 1000,
      ...(!this.listening && {video_frames: [this.snapshot()]}),
    })
  }

  receive(e) {
    if (this.closed) return
    if (e.type === 'error') return this.fail(e.error?.message || '模型会话出错')
    if (e.type === 'session.updated' && !this.ready) {
      clearTimeout(this.timeout)
      this.ready = true
      if (!this.started) this.onReady()
      this.started = true
      if (this.firstAudio && !this.paused) {
        this.voiceUntil = performance.now() + 4000
        // Include the preceding quiet block so the first syllable isn't clipped.
        if (this.preRoll) this.sendFrame(this.preRoll)
        this.sendFrame(this.firstAudio)
      }
      this.preRoll = this.firstAudio = null
      this.timer = setInterval(() => this.observe(), 1000)
    }
    if (e.type === 'response.output_text.delta' && e.delta && !this.listening) this.onText?.(e.delta)
    // The arguments and the complete output item can both describe one call.
    const item = e.type === 'response.output_item.done' && e.item?.type === 'function_call'
      ? e.item : (e.type === 'response.function_call_arguments.done' && e.name ? e : null)
    if (!item?.call_id || this.seen.has(item.call_id)) return
    this.seen.add(item.call_id)
    let result
    if (this.paused) result = {ok:false, error:'paused'}
    else if (item.name === targetTool.name) result = this.setVoiceTarget(item)
    else if (this.listening) result = {ok:false, error:'awaiting_target'}
    else {
      const id = parseCall(item)
      result = id === null ? {ok:false, error:'invalid_call'} : this.onCall(id)
    }
    this.send({type: 'conversation.item.create', item: {
      type: 'function_call_output', call_id: item.call_id, output: JSON.stringify(result),
    }})
    if (result.ok && item.name === targetTool.name) this.changeTask('只切' + result.target)
    // The next observation consumes the tool result. Do not send response.create.
  }

  setVoiceTarget(item) {
    if (!this.listening || !this.stream || performance.now() >= this.voiceUntil) return {ok:false, error:'no_voice_command'}
    let args
    try { args = JSON.parse(item.arguments) } catch { return {ok:false, error:'invalid_call'} }
    if (!args || Object.keys(args).length !== 1 || !fruitNames.includes(args.fruit) || !this.onTarget(args.fruit))
      return {ok:false, error:'invalid_target'}
    this.voiceUntil = 0
    return {ok:true, target:args.fruit}
  }

  pause(value) {
    this.paused = value
    this.voiceUntil = 0
    this.preRoll = this.firstAudio = null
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
    this.node?.disconnect()
    this.stream?.getTracks().forEach(t => t.stop())
    this.context?.close()
    this.audio = []
  }
}
