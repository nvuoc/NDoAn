export class BookingAudio {
  constructor(onMic, onDone, onStarted, onInterrupted) {
    this.onMic = onMic;
    this.onDone = onDone;
    this.onStarted = onStarted;
    this.onInterrupted = onInterrupted;
  }

  async start({ automatic = false } = {}) {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      throw new DOMException("Trình duyệt chưa hỗ trợ mic.", "NotSupportedError");
    }
    const context = this.context = new AudioContext({ latencyHint: "interactive" });
    try {
      const resume = context.resume();
      if (automatic) {
        const ready = await Promise.race([
          resume.then(() => true),
          new Promise(resolve => setTimeout(() => resolve(false), 600)),
        ]);
        if (!ready) throw new DOMException("Mở âm thanh cần thao tác trên trang.", "InvalidStateError");
      } else {
        await resume;
      }
      if (context !== this.context) return;
      const stream = await navigator.mediaDevices.getUserMedia({ audio: {
        channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true,
      } });
      if (context !== this.context) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      this.stream = stream;
      await context.audioWorklet.addModule("/static/mic-worklet.js");
      if (context !== this.context) return;
      const source = context.createMediaStreamSource(stream);
      const worklet = this.worklet = new AudioWorkletNode(context, "booking-mic", { channelCount: 1 });
      worklet.port.onmessage = event => this.onMic(event.data);
      const silent = context.createGain();
      silent.gain.value = 0;
      source.connect(worklet).connect(silent).connect(context.destination);
    } catch (error) {
      if (context === this.context) await this.stop();
      throw error;
    }
  }

  begin(id, rate) {
    this.clear();
    if (this.context) this.playback = { id, rate, tail: 0, sources: new Set(), ended: false };
  }

  enqueue(bytes) {
    const context = this.context;
    const playback = this.playback;
    if (!context || !playback || bytes.byteLength < 6 || bytes.byteLength % 2) return;
    const view = new DataView(bytes);
    if (view.getUint32(0, true) !== playback.id || playback.ended) return;
    const buffer = context.createBuffer(1, (bytes.byteLength - 4) / 2, playback.rate);
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i += 1) samples[i] = view.getInt16(4 + 2 * i, true) / 32768;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    const start = playback.tail > context.currentTime ? playback.tail : context.currentTime + .025;
    playback.tail = start + buffer.duration;
    playback.sources.add(source);
    source.onended = () => {
      source.disconnect();
      playback.sources.delete(source);
      this.maybeDone(playback);
    };
    source.start(start);
    if (!playback.reportedStart) {
      playback.reportedStart = true;
      const timestamp = context.getOutputTimestamp?.();
      const usableTimestamp = timestamp?.performanceTime > 0 && Number.isFinite(timestamp?.contextTime);
      const outputTime = usableTimestamp
        ? timestamp.performanceTime + (start - timestamp.contextTime) * 1000
        : performance.now() + (start - context.currentTime + (context.outputLatency || .04) + (context.baseLatency || 0)) * 1000;
      const timingSource = usableTimestamp ? "audio_output_timestamp" : "latency_estimate";
      this.onStarted(playback.id, (performance.timeOrigin + outputTime) / 1000, timingSource);
    }
  }

  end(id) {
    if (this.playback?.id !== id) return;
    this.playback.ended = true;
    this.maybeDone(this.playback);
  }

  maybeDone(playback) {
    if (this.playback !== playback || !playback.ended || playback.sources.size) return;
    const context = this.context;
    const timestamp = context.getOutputTimestamp?.();
    const remaining = timestamp?.performanceTime > 0
      ? playback.tail - timestamp.contextTime
      : playback.tail + (context.outputLatency || .04) + (context.baseLatency || 0) - context.currentTime;
    if (remaining > 0) {
      clearTimeout(this.completionTimer);
      this.completionTimer = setTimeout(() => this.maybeDone(playback), Math.max(8, remaining * 1000));
      return;
    }
    this.playback = null;
    this.onDone(playback.id);
  }

  clear(id) {
    const playback = this.playback;
    if (!playback || (id !== undefined && playback.id !== id)) return;
    this.playback = null;
    clearTimeout(this.completionTimer);
    for (const source of playback.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    if (playback.reportedStart) this.onInterrupted();
  }

  async stop() {
    this.clear();
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = null;
    if (this.worklet) this.worklet.port.onmessage = null;
    this.worklet = null;
    const context = this.context;
    this.context = null;
    if (context && context.state !== "closed") await context.close();
  }
}
