// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// AudioWorklet delivers mono blocks of 100 ms (1,600 signed 16-bit samples).
export class SpeechGate {
  constructor() {
    this.noise = 65
    this.reset()
  }
  reset() {
    this.blocks = []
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
    if (this.quiet < 6 && this.blocks.length < 85) return
    const audio = new Int16Array(this.blocks.length * 1600)
    this.blocks.forEach((b, i) => audio.set(b, i * 1600))
    this.reset()
    return audio
  }
}

export class Microphone {
  constructor(onSpeech, onState, onStop) {
    this.gate = new SpeechGate()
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
    this.onState('listening')
    node.port.onmessage = async ({ data }) => {
      if (this.closed || this.pending) return
      const before = this.gate.active
      const pcm = this.gate.push(data)
      this.onLevel?.(this.gate.rms)
      if (!before && this.gate.active) this.onState('speaking')
      if (!pcm) return
      this.pending = true
      this.onState('processing')
      try {
        await this.onSpeech(pcm)
      } finally {
        this.pending = false
        if (!this.closed) this.onState('listening')
      }
    }
  }
  close() {
    this.closed = true
    this.gate.reset()
    this.node?.disconnect()
    this.stream?.getTracks().forEach((t) => t.stop())
    this.ctx?.close()
  }
}
