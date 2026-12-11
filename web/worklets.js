// AudioWorklet processors (run on the real-time audio thread).

// Mic capture: 16 kHz mono float -> 20 ms PCM16 frames + frame RMS for local barge-in.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Int16Array(320);
    this.n = 0;
    this.energy = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.frame[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      this.energy += s * s;
      if (this.n === 320) {
        const rms = Math.sqrt(this.energy / 320);
        this.port.postMessage({ pcm: this.frame.buffer, rms, t: currentTime }, [this.frame.buffer]);
        this.frame = new Int16Array(320);
        this.n = 0;
        this.energy = 0;
      }
    }
    return true;
  }
}
registerProcessor("capture-processor", CaptureProcessor);

// Playback: jitter-free ring buffer with instant flush and 5 ms duck ramp.
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(sampleRate * 60);
    this.r = 0; this.w = 0;
    this.gen = 0; this.played = 0; this.eos = false;
    this.gain = 1; this.target = 1;
    this.step = 1 / (0.005 * sampleRate);
    this.lastReport = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "push") {
        if (m.gen !== this.gen) { this.gen = m.gen; this.played = 0; this.eos = false; }
        const s = m.samples;
        for (let i = 0; i < s.length; i++) { this.buf[this.w] = s[i]; this.w = (this.w + 1) % this.buf.length; }
      } else if (m.type === "flush") {
        this.r = this.w; this.eos = false;
        this.port.postMessage({ type: "flushed", gen: this.gen, played: this.played });
      } else if (m.type === "eos") {
        this.eos = true;
      } else if (m.type === "duck") {
        this.target = m.on ? 0 : 1;
      }
    };
  }
  process(_, outputs) {
    const out = outputs[0][0];
    let had = false;
    for (let i = 0; i < out.length; i++) {
      if (this.gain < this.target) this.gain = Math.min(this.target, this.gain + this.step);
      else if (this.gain > this.target) this.gain = Math.max(this.target, this.gain - this.step);
      if (this.r !== this.w) {
        out[i] = this.buf[this.r] * this.gain;
        this.r = (this.r + 1) % this.buf.length;
        this.played++; had = true;
      } else out[i] = 0;
    }
    if (had && currentTime - this.lastReport > 0.1) {
      this.lastReport = currentTime;
      this.port.postMessage({ type: "progress", gen: this.gen, played: this.played });
    }
    if (!had && this.eos) {
      this.eos = false;
      this.port.postMessage({ type: "ended", gen: this.gen, played: this.played });
    }
    return true;
  }
}
registerProcessor("playback-processor", PlaybackProcessor);
