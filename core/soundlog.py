"""Ghi WAV tùy chọn và đo âm thanh độc lập cho từng kết nối."""
import queue
import threading
import time
import wave
import numpy as np

from .telemetry import ms


class AudioWriter:
    def __init__(self, directory, voice_id, record, both):
        self.directory = directory / "audio" if both else directory
        self.mic = ("microphone_" if both else "mic-") + voice_id
        self.voice_id = voice_id
        self.record = record
        self.both = both
        self.queue = queue.Queue(512)
        self.lost = 0
        self.closed = False
        self.worker = threading.Thread(target=self.run, name="booking-wav", daemon=True)
        self.worker.start()

    def write(self, name, rate, pcm, final=False):
        if self.closed:
            return
        try:
            self.queue.put_nowait((name, rate, pcm, final))
        except queue.Full:
            self.lost += 1

    def close(self):
        self.closed = True
        self.queue.put(None)
        self.worker.join()
        if self.lost:
            self.record("recording_failed", missing_events=self.lost)

    def run(self):
        outputs = {}
        try:
            self.directory.mkdir(exist_ok=True)
            while (item := self.queue.get()) is not None:
                name, rate, pcm, final = item
                if pcm:
                    if name not in outputs:
                        out = wave.open(str(self.directory / (name + ".wav")), "wb")
                        outputs[name] = out
                        out.setparams((1, 2, rate, 0, "NONE", ""))
                    outputs[name].writeframesraw(pcm)
                if final and name in outputs:
                    outputs.pop(name).close()
        except Exception as exc:
            self.record("recording_failed", error_type=type(exc).__name__)
            # Drain until close() so a full queue can never block shutdown.
            while self.queue.get() is not None:
                pass
        finally:
            for out in outputs.values():
                try:
                    out.close()
                except Exception as exc:
                    self.record("recording_failed", error_type=type(exc).__name__)


class SignalStats:
    def __init__(self):
        self.count = self.clipped = self.quiet = self.peak = self.power = 0

    def add(self, pcm):
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        power = float(x @ x)
        self.count += len(x)
        self.power += power
        self.quiet += len(x) if power < len(x) * 104 ** 2 else 0
        level = np.abs(x)
        self.peak = max(self.peak, int(level.max()))
        self.clipped += int(np.count_nonzero(level >= 32767))

    def values(self):
        n = max(1, self.count)
        return dict(peak=self.peak, rms_dbfs=round(float(10 * np.log10(max(1e-12, self.power/n/32768**2))), 2),
                    clipped_pct=round(self.clipped*100/n, 4), silent_pct=round(self.quiet*100/n, 2))


class VadProbe:
    """Đo trực tiếp ONNX, gộp mẫu theo luồng VAD và theo giây."""
    def __init__(self, session, record, role):
        self.session, self.record, self.role = session, record, role
        self.lock = threading.Lock()
        self.windows = []

    def run(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            out = self.session.run(*args, **kwargs)
        except Exception as exc:
            self.record("component_timing", component="vad", operation=self.role, status="error",
                        error_type=type(exc).__name__, elapsed_ms=ms(start))
            raise
        duration = ms(start)
        probability = round(float(out[0].reshape(-1)[0]), 5)
        with self.lock:
            self.windows.append((duration, probability))
        self.record("vad_window", role=self.role, inference_ms=duration, probability=probability)
        return out

    def flush(self):
        with self.lock:
            samples, self.windows = self.windows, []
        if samples:
            times, probabilities = zip(*samples)
            mean = round(sum(times)/len(times), 4)
            self.record("component_timing", component="vad", operation=self.role, status="ok",
                        frame_count=len(times), inference_ms=mean, elapsed_ms=mean,
                        max_ms=max(times), work_ms=round(sum(times), 4), max_probability=max(probabilities))
