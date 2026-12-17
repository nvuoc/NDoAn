class BookingMic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.remaining = this.ratio;
    this.sum = 0;
    this.offset = 0;
    this.buffer = new DataView(new ArrayBuffer(640));
  }

  process(inputs) {
    const samples = inputs[0]?.[0];
    if (!samples) return true;
    for (const sample of samples) {
      let available = 1;
      while (available > 1e-8) {
        const amount = Math.min(available, this.remaining);
        this.sum += sample * amount;
        this.remaining -= amount;
        available -= amount;
        if (this.remaining < 1e-8) {
          const value = Math.max(-1, Math.min(1, this.sum / this.ratio));
          this.buffer.setInt16(this.offset, Math.round(value * (value < 0 ? 32768 : 32767)), true);
          this.offset += 2;
          this.sum = 0;
          this.remaining = this.ratio;
          if (this.offset === this.buffer.byteLength) {
            const message = this.buffer.buffer;
            this.port.postMessage(message, [message]);
            this.buffer = new DataView(new ArrayBuffer(640));
            this.offset = 0;
          }
        }
      }
    }
    return true;
  }
}

registerProcessor("booking-mic", BookingMic);
