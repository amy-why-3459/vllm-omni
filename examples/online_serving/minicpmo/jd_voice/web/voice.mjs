// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// AudioWorklet delivers mono blocks of 100 ms (1,600 signed 16-bit samples).
export class SpeechGate {
  constructor(onChunk) {
    this.onChunk = onChunk
    this.noise = 65
    this.reset()
  }
  reset() {
    this.blocks = []
    this.sent = 0
    this.active = false
    this.loud = this.quiet = 0
  }
  push(block) {
    const rms = Math.sqrt(block.reduce((s, x) => s + x * x, 0) / block.length)
    this.rms = rms
    const voice = rms > Math.max(190, this.noise * 3)
    if (!this.active && !voice) this.noise = 0.94 * this.noise + 0.06 * rms
    this.blocks.push(block)
    if (!this.active && this.blocks.length > 5) this.blocks.shift()
    this.loud = voice ? this.loud + 1 : 0
    if (this.loud >= 2) this.active = true
    if (!this.active) return
    this.quiet = voice ? 0 : this.quiet + 1
    // Stream full units immediately. Keep listening during recognition and browser work.
    if (this.quiet < 8) {
      if (this.blocks.length >= 300) throw Error('单次语音超过 30 秒，已取消。请分成两次说。')
      if (this.blocks.length - this.sent >= 10) {
        this.onChunk?.(this.blocks.slice(this.sent))
        this.sent = this.blocks.length
      }
      return
    }
    this.onChunk?.(this.blocks.slice(this.sent))
    const audio = new Int16Array(this.blocks.length * 1600)
    this.blocks.forEach((b, i) => audio.set(b, i * 1600))
    this.reset()
    return audio
  }
}

// A new utterance can arrive before the previous browser result. Preserve frame
// and end-marker order without interleaving two tasks in the model session.
export class AudioQueue {
  constructor(send) {
    this.send = send
    this.frames = []
    this.waiting = false
  }
  push(frame) {
    if (this.frames.length >= 600) throw Error('等待处理的语音过多，请稍后重试。')
    this.frames.push(frame)
    this.flush()
  }
  flush() {
    while (!this.waiting && this.frames.length) {
      const frame = this.frames.shift()
      this.waiting = frame === null
      this.send(frame ?? '{"type":"end"}')
    }
  }
  result(turn, result) {
    if (!this.waiting) throw Error('语音任务已失效。')
    this.send(JSON.stringify({ type: 'result', turn, result }))
    this.waiting = false
    this.flush()
  }
}

export class Microphone {
  constructor(onSpeech, onState, onStop) {
    this.gate = new SpeechGate((blocks) => blocks.forEach((block) => this.queue.push(block)))
    this.onSpeech = onSpeech
    this.onState = onState
    this.onStop = onStop
  }
  async start() {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode)
      throw Error('请在 Chrome 或 Edge 中通过 localhost 或 127.0.0.1 打开页面。')
    const ctx = (this.ctx = new AudioContext({ sampleRate: 16000 }))
    await ctx.resume()
    await ctx.audioWorklet.addModule('./mic.js')
    if (this.closed) return
    const stream = (this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    }))
    if (this.closed) {
      stream.getTracks().forEach((t) => t.stop())
      return
    }
    stream.getAudioTracks()[0].onended = this.onStop
    const node = (this.node = new AudioWorkletNode(ctx, 'mono-pcm'))
    ctx.createMediaStreamSource(stream).connect(node).connect(ctx.destination)
    const url = new URL('/api/session', location.href)
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
    const socket = (this.socket = new WebSocket(url))
    this.queue = new AudioQueue((frame) => socket.send(frame))
    this.queue.waiting = true
    this.tasks = []
    const fail = (message) => {
      if (!this.closed) this.onStop(message)
    }
    socket.onclose = () => fail('语音会话已断开，请重新开启。')
    socket.onmessage = async ({ data }) => {
      if (this.closed) return
      try {
        const event = JSON.parse(data)
        if (event.type === 'ready') {
          this.queue.waiting = false
          this.queue.flush()
          this.onState(this.gate.active ? 'speaking' : this.queue.waiting ? 'processing' : 'listening')
          return
        }
        if (event.type !== 'command') throw Error('无法读取语音任务。')
        // A manual command supersedes any utterance already awaiting recognition.
        const cancelled = this.tasks.shift()
        const result = cancelled ? { ok: false, error: 'cancelled' } : await this.onSpeech(event)
        if (this.closed) return
        this.queue.result(event.turn, result)
        this.onState(this.gate.active ? 'speaking' : this.queue.waiting ? 'processing' : 'listening')
      } catch (error) {
        fail(error.message)
      }
    }
    node.port.onmessage = ({ data }) => {
      if (this.closed) return
      try {
        const before = this.gate.active
        const pcm = this.gate.push(data)
        this.onLevel?.(this.gate.rms)
        if (!before && this.gate.active) this.onState('speaking')
        if (!pcm) return
        this.tasks.push(false)
        this.queue.push(null)
        this.onState('processing')
      } catch (error) {
        fail(error.message)
      }
    }
  }
  cancelQueued() {
    this.tasks?.fill(true)
  }
  close() {
    this.closed = true
    this.socket?.close()
    this.gate.reset()
    this.node?.disconnect()
    this.stream?.getTracks().forEach((t) => t.stop())
    this.ctx?.close()
  }
}
