// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Gate on 100 ms of energy. Keep a short lead-in and wait for the end of
// the phrase before accepting a command. No browser speech service is used.
export class Utterance {
  constructor(onStart, onUnit) {
    this.onStart = onStart;
    this.onUnit = onUnit;
    this.reset();
  }

  reset() {
    this.audio = [];
    this.quiet = 0;
    this.active = false;
    this.block = new Int16Array(1600);
    this.offset = 0;
  }

  push(samples) {
    while (samples.length) {
      const take = Math.min(samples.length, this.block.length - this.offset);
      this.block.set(samples.subarray(0, take), this.offset);
      samples = samples.subarray(take);
      this.offset += take;
      if (this.offset !== this.block.length) continue;
      const chunk = this.block;
      this.block = new Int16Array(1600);
      this.offset = 0;
      const loud = chunk.reduce((sum, x) => sum + x * x, 0) > chunk.length * 250 ** 2;
      if (!this.active && loud) {
        this.active = true;
        this.onStart();
      }
      this.audio.push(chunk);
      if (!this.active) {
        if (this.audio.length > 2) this.audio.shift();
        continue;
      }
      this.quiet = loud ? 0 : this.quiet + 1;
      const final = this.quiet >= 3;
      if (this.audio.length === 10 || final) {
        const pcm = new Int16Array(16000);
        this.audio.forEach((frame, index) => pcm.set(frame, index * 1600));
        this.audio = [];
        if (final) this.active = false;
        this.onUnit(pcm, final);
      }
    }
  }
}

export class Microphone {
  async open(onSamples, onEnded) {
    if (!navigator.mediaDevices?.getUserMedia) throw Error('请通过 localhost 或 HTTPS 使用麦克风');
    const context = this.context = new AudioContext({sampleRate: 16000});
    await context.resume();
    await context.audioWorklet.addModule(new URL('../pcm_worklet.js', import.meta.url));
    if (this.closed) return;
    const stream = await navigator.mediaDevices.getUserMedia({audio: {
      channelCount: 1, echoCancellation: true, noiseSuppression: true,
    }});
    if (this.closed) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    this.stream = stream;
    stream.getAudioTracks()[0].onended = onEnded;
    const node = this.node = new AudioWorkletNode(context, 'fullduplex-pcm-capture');
    node.port.onmessage = event => onSamples(new Int16Array(event.data));
    context.createMediaStreamSource(stream).connect(node).connect(context.destination);
  }

  close() {
    this.closed = true;
    if (this.node) {
      this.node.port.onmessage = null;
      this.node.disconnect();
    }
    this.stream?.getTracks().forEach(track => track.stop());
    this.context?.close();
  }
}
