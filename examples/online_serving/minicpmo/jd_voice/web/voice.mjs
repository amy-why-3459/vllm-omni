// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export class Microphone {
  constructor(onSpeech, onState, onStop, onCancel, { shopping = false } = {}) {
    this.shopping = shopping
    this.onSpeech = onSpeech
    this.onState = onState
    this.onStop = onStop
    this.onCancel = onCancel
    this.startup = []
    this.commands = []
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
    const url = new URL('/api/session', location.href)
    if (this.shopping) url.searchParams.set('mode', 'shop')
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
    const socket = (this.socket = new WebSocket(url))
    const fail = (message) => {
      if (!this.closed) this.onStop(message)
    }
    socket.onclose = () => fail('语音会话已断开，请重新开启。')
    socket.onmessage = async ({ data }) => {
      if (this.closed) return
      try {
        await this.receive(JSON.parse(data))
      } catch {
        fail('无法读取语音任务。')
      }
    }
    node.port.onmessage = ({ data }) => {
      if (this.closed) return
      try {
        this.sendAudio(data)
      } catch (error) {
        fail(error.message)
      }
    }
    ctx.createMediaStreamSource(stream).connect(node).connect(ctx.destination)
  }

  sendAudio(block) {
    // Every 100 ms block goes to the model, including silence. RMS is display-only.
    this.onLevel?.(Math.sqrt(block.reduce((sum, x) => sum + x * x, 0) / block.length))
    if (this.startup) {
      if (this.startup.length >= 50) throw Error('语音连接超时，请重新开启。')
      this.startup.push(block)
      return
    }
    if (this.socket.bufferedAmount > 160000) throw Error('语音连接拥堵，请重新开启。')
    this.socket.send(block)
  }

  async receive(event) {
    if (event.type === 'ready' && this.startup) {
      for (const block of this.startup) this.socket.send(block)
      this.startup = null
      this.onState('listening')
      return
    }
    if (event.type !== 'command' || this.startup) throw Error('Unexpected voice event')
    // A spoken stop bypasses navigation, even when the current page is still loading.
    if (event.text === '停止任务' && /^(?:请|帮我)?停止任务[。！!]?$/u.test(event.spoken)) {
      this.cancelQueued()
      this.onCancel()
      this.result(event.turn, { ok: true, steps: ['stopped'] })
      return
    }
    // Serialize browser actions that depend on earlier results, never microphone input.
    if (this.commands.length >= 8) return this.result(event.turn, { ok: false, error: 'busy' })
    this.commands.push({ event, queued: performance.now() })
    if (this.running) return
    this.running = true
    try {
      while (!this.closed && this.commands.length) {
        const { event: command, queued } = this.commands.shift()
        const result =
          performance.now() - queued > 25000 ? { ok: false, error: 'expired' } : await this.onSpeech(command)
        this.result(command.turn, result)
      }
    } finally {
      this.running = false
    }
  }

  result(turn, result) {
    if (!this.closed) this.socket.send(JSON.stringify({ type: 'result', turn, result }))
  }
  cancelQueued() {
    for (const { event } of this.commands.splice(0)) this.result(event.turn, { ok: false, error: 'cancelled' })
  }
  close() {
    this.closed = true
    this.commands.length = 0
    this.startup = null
    this.socket?.close()
    this.node?.disconnect()
    this.stream?.getTracks().forEach((t) => t.stop())
    this.ctx?.close()
  }
}
