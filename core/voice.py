"""Nhận dạng Zipformer, tổng hợp Kokoro và xử lý lượt thoại qua LiveKit."""

import asyncio
import copy
from .telemetry import measure, ms
from .soundlog import SignalStats, VadProbe
import json
import logging
import re
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnxruntime as ort
import sherpa_onnx
from livekit import rtc
from livekit.agents import Agent, AgentSession, StopResponse, stt, tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.voice import io
from livekit.plugins import silero
from vig2p import VietnameseG2P
from zerotts import normalize_vi_text

from .fields import clean, contains
from .language import short_command
from .models import SubmitText
from .service import Effect, Turn, question, waiting


LOG = logging.getLogger(__name__)
MIC_RATE = 16000
MIC_SAMPLES = 320
# Zipformer can transcribe “tạo cuốc” as “tạo quốc” or “tạo quốc tế”.
CONFIRMATION_MISHEARD = re.compile(r"(?:dong y|xac nhan) tao quoc(?: te)?(?: (?:nhe|nha|a))?")


# Bộ nhận dạng và tổng hợp tiếng Việt chạy cục bộ.
class ZipformerSTT(stt.STT):
    def __init__(self, models: Path):
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        model = models / "zipformer"
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model / "encoder-epoch-20-avg-10.int8.onnx"),
            decoder=str(model / "decoder-epoch-20-avg-10.int8.onnx"),
            joiner=str(model / "joiner-epoch-20-avg-10.int8.onnx"),
            tokens=str(model / "tokens.txt"), num_threads=4, sample_rate=16000,
            feature_dim=80, decoding_method="modified_beam_search", max_active_paths=8,
            provider="cpu",
        )
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zipformer")

    owner = None

    def decode(self, samples, sample_rate, stats=None, queued=None):
        if stats is not None:
            stats["queue_ms"] = ms(queued)
        start = time.perf_counter()
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        if stats is not None:
            stats["preprocess_ms"] += ms(start)
        start = time.perf_counter()
        self.recognizer.decode_stream(stream)
        inference = ms(start)
        start = time.perf_counter()
        text = stream.result.text.strip()
        if stats is not None:
            stats.update(inference_ms=inference, postprocess_ms=ms(start))
        return text

    async def warmup(self):
        await asyncio.get_running_loop().run_in_executor(
            self.executor, self.decode, np.zeros(8000, dtype=np.float32), 16000
        )

    async def _recognize_impl(self, buffer, *, language=None, conn_options):
        owner = self.owner
        action_id = str(owner.turn_id) if owner and owner.turn_id else None
        with measure("asr", "zipformer", action_id=action_id,
                     **({"record": owner.record} if owner else {})) as stats:
            start = time.perf_counter()
            frame = utils.merge_frames(buffer)
            matrix = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
            samples = matrix.mean(axis=1, dtype=np.float32) / 32768
            stats.update(preprocess_ms=ms(start), audio_ms=round(len(samples)*1000/frame.sample_rate, 2))
            if owner and owner.audio and owner.audio.both:
                name = f"turn_{action_id or 'unmatched'}_{stats['span_id']}_input"
                owner.audio.write(name, frame.sample_rate, (samples*32768).astype("<i2").tobytes(), True)
                stats["audio_file"] = name + ".wav"
            text = await asyncio.get_running_loop().run_in_executor(
                self.executor, self.decode, samples, frame.sample_rate, stats, time.perf_counter()
            )
            stats["work_ms"] = round(stats["inference_ms"] + stats["preprocess_ms"] + stats["postprocess_ms"], 4)
            if stats["audio_ms"]:
                stats["rtf"] = round(stats["work_ms"]/stats["audio_ms"], 5)
            if owner:
                owner.record("asr_decoded", action_id=action_id, span_id=stats["span_id"], text=text)
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="vi", text=text)],
        )

    async def aclose(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


class KokoroTTS(tts.TTS):
    """Local Kokoro Lite, male Duc Duy (voice 1), CPU only."""

    def __init__(self, models: Path):
        model = models / "kokoro-lite"
        self.vocab = json.loads((model / "config.json").read_text(encoding="utf-8"))["vocab"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.voice = ort.InferenceSession(str(model / "kokoro_vi_lite.onnx"),
                                          sess_options=options, providers=["CPUExecutionProvider"])
        self.phonemize = VietnameseG2P()
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False),
                         sample_rate=24000, num_channels=1)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kokoro")

    owner = None

    def chunks(self, text, stats=None):
        start = time.perf_counter()
        # Expand numbers before G2P, including mixed house numbers such as 57B.
        text = normalize_vi_text(text)
        if stats is not None:
            stats["normalize_ms"] = ms(start)
            stats["normalized_text"] = text
        for sentence in re.split(r"(?<=[.!?;])\s+", text.strip()):
            if not sentence:
                continue
            yield from self._sentence_chunks(sentence, stats)

    def _sentence_chunks(self, text, stats=None):
        start = time.perf_counter()
        phones = self.phonemize(text)
        tokens = [self.vocab[c] for c in phones if c in self.vocab]
        if stats is not None:
            stats["g2p_ms"] += ms(start)
        if len(tokens) < 0.85 * len(phones):
            raise ValueError("Too many unsupported Kokoro phonemes")
        if len(tokens) > 510:
            words = text.split()
            if len(words) < 2:
                raise ValueError("Kokoro input exceeds 510 phoneme tokens")
            middle = len(words) // 2
            yield from self._sentence_chunks(" ".join(words[:middle]), stats)
            yield from self._sentence_chunks(" ".join(words[middle:]), stats)
            return
        if tokens:
            inputs = {
                "input_ids": np.array([[0, *tokens, 0]], dtype=np.int64),
                "voice": np.array([1], dtype=np.int64),
                "speed": np.array([1.0], dtype=np.float32),
            }
            start = time.perf_counter()
            chunk = self.voice.run(["waveform"], inputs)[0]
            if stats is not None:
                stats["inference_ms"] += ms(start)
                stats["phonemes"] += len(phones)
            yield chunk

    async def warmup(self):
        await asyncio.get_running_loop().run_in_executor(
            self.executor, lambda: list(self.chunks("Xin chào."))
        )

    def synthesize(self, text, *, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        stream = KokoroStream(tts=self, input_text=text, conn_options=conn_options)
        stream.trace_info = self.owner.playback_info if self.owner else {}
        return stream

    async def aclose(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


class KokoroStream(tts.ChunkedStream):
    async def _run(self, output_emitter):
        engine = self._tts
        output_emitter.initialize(
            request_id=uuid4().hex, sample_rate=engine.sample_rate,
            num_channels=1, mime_type="audio/pcm", frame_size_ms=20,
        )
        owner = engine.owner
        with measure("tts", "kokoro", **self.trace_info,
                     **({"record": owner.record} if owner else {})) as stats:
            stats.update(normalize_ms=0, g2p_ms=0, phonemes=0, inference_ms=0, postprocess_ms=0, queue_ms=0)
            chunks = engine.chunks(self._input_text, stats)
            loop = asyncio.get_running_loop()
            size = 0

            def next_pcm(queued):
                stats["queue_ms"] += ms(queued)
                chunk = next(chunks, None)
                if chunk is None:
                    return None
                start = time.perf_counter()
                pcm = (np.clip(np.asarray(chunk).reshape(-1), -1, 1) * 32767).astype("<i2").tobytes()
                stats["postprocess_ms"] += ms(start)
                return pcm

            try:
                while True:
                    pcm = await loop.run_in_executor(engine.executor, next_pcm, time.perf_counter())
                    if pcm is None:
                        break
                    size += len(pcm)
                    output_emitter.push(pcm)
            finally:
                await loop.run_in_executor(engine.executor, chunks.close)
                stats["audio_ms"] = round(size*500/engine.sample_rate, 2)
                stats["preprocess_ms"] = round(stats["normalize_ms"] + stats["g2p_ms"], 4)
                stats["work_ms"] = round(stats["inference_ms"] + stats["preprocess_ms"] + stats["postprocess_ms"], 4)
                if stats["audio_ms"]:
                    stats["rtf"] = round(stats["work_ms"]/stats["audio_ms"], 5)


# Ghép lượt nói và chuyển âm thanh giữa trình duyệt và LiveKit.
def match_turn(turns, started_at):
    """Ghép lời nói theo thời điểm bắt đầu để tránh gán cho câu hỏi mới."""
    if started_at is None:
        return "unmatched", None
    for entry in reversed(turns):
        stamp, turn, _, _ = entry
        if stamp <= started_at + 0.06 and started_at - stamp < 2:
            if not turn.valid or not turn.valid():
                return "superseded", entry
            return "matched", entry
    return "unmatched", None


class BrowserMic(io.AudioInput):
    def __init__(self):
        super().__init__(label="booking-websocket-mic")
        self.frames = asyncio.Queue(maxsize=50)
        self.received = self.dropped = 0
        self.last_frame_at = time.monotonic()
        self.stats = SignalStats()

    def push(self, pcm):
        self.received += 1
        self.last_frame_at = time.monotonic()
        self.stats.add(pcm)
        if self.frames.full():
            self.dropped += 1
            self.frames.get_nowait()
        self.frames.put_nowait(pcm)

    async def __anext__(self):
        pcm = await self.frames.get()
        return rtc.AudioFrame(pcm, sample_rate=MIC_RATE, num_channels=1, samples_per_channel=MIC_SAMPLES)


@dataclass
class Playback:
    id: int
    summary_revision: int | None
    caption: str = ""
    duration: float = 0
    sent_end: bool = False


class BrowserSpeaker(io.AudioOutput):
    def __init__(self, send, sample_rate, on_heard, record):
        super().__init__(label="booking-websocket-speaker", sample_rate=sample_rate,
                         capabilities=io.AudioOutputCapabilities(pause=False))
        self.send = send
        self.on_heard = on_heard
        self.record = record
        self.sequence = 0
        self.current = None

    def begin(self, summary_revision, caption=""):
        self.sequence += 1
        self.current = Playback(self.sequence, summary_revision, caption)

    async def capture_frame(self, frame):
        playback = self.current
        if not playback:
            return
        await super().capture_frame(frame)
        if playback.duration == 0:
            started_at = time.time()
            self.record("tts_first_pcm", playback_id=playback.id, started_at=started_at)
            self.send({"type": "playback_start", "playback_id": playback.id, "sample_rate": frame.sample_rate,
                       "caption": playback.caption})
            self.on_playback_started(created_at=started_at)
        playback.duration += frame.samples_per_channel / frame.sample_rate
        self.send(struct.pack("<I", playback.id) + frame.data.cast("B").tobytes())

    def flush(self):
        super().flush()
        playback = self.current
        if playback and playback.duration and not playback.sent_end:
            playback.sent_end = True
            self.send({"type": "playback_end", "playback_id": playback.id})

    def clear_buffer(self):
        super().flush()
        playback, self.current = self.current, None
        if playback and playback.duration:
            self.record("playback_interrupted", playback_id=playback.id)
            self.send({"type": "playback_stop", "playback_id": playback.id})
            self.on_playback_finished(playback_position=0, interrupted=True)

    def acknowledge(self, playback_id):
        playback = self.current
        if playback and playback.id == playback_id and playback.sent_end:
            self.current = None
            self.on_heard(playback.summary_revision)
            self.on_playback_finished(playback_position=playback.duration, interrupted=False)


class BookingVoiceAgent(Agent):
    def __init__(self, process_turn):
        super().__init__(instructions="Điều phối lượt nói cho ứng dụng đặt xe.")
        self.process_turn = process_turn

    async def on_user_turn_completed(self, turn_ctx, new_message):
        self.process_turn(new_message.text_content or "", new_message.metrics.get("started_speaking_at"),
                          new_message.metrics.get("stopped_speaking_at"))
        raise StopResponse()


class VoiceModels:
    def __init__(self, zipformer, kokoro, vad):
        self.zipformer = zipformer
        self.kokoro = kokoro
        self.vad = vad

    @classmethod
    async def load(cls, paths, events=None):
        async def load_stage(name, fn, *args, **kwargs):
            with measure(name, "load", **({"record":events.record} if events else {})):
                return await asyncio.to_thread(fn, *args, **kwargs)

        async def warm(name, fn, *args):
            with measure(name, "warmup", **({"record":events.record} if events else {})):
                await fn(*args)

        zipformer = await load_stage("asr", ZipformerSTT, paths)
        kokoro = None
        try:
            kokoro = await load_stage("tts", KokoroTTS, paths)
            vad = await load_stage("vad", silero.VAD.load, min_silence_duration=0.35, max_buffered_speech=15)
            async with asyncio.TaskGroup() as group:
                group.create_task(warm("asr", zipformer.warmup))
                group.create_task(warm("tts", kokoro.warmup))
                group.create_task(warm("vad", cls.warm_vad, vad))
            return cls(zipformer, kokoro, vad)
        except BaseException:
            await zipformer.aclose()
            if kokoro:
                await kokoro.aclose()
            raise

    @staticmethod
    async def warm_vad(vad):
        stream = vad.stream()
        try:
            for _ in range(12):
                stream.push_frame(rtc.AudioFrame.create(MIC_RATE, 1, MIC_SAMPLES))
            stream.end_input()
            async for _ in stream:
                pass
        finally:
            await stream.aclose()

    async def aclose(self):
        await self.zipformer.aclose()
        await self.kokoro.aclose()


class VoiceConnection:
    def __init__(self, models, send, submit, record):
        self.send = send
        self.submit = submit
        self.voice_id = uuid4().hex
        self.record = lambda event, **fields: record(event, voice_id=self.voice_id, **fields)
        self.turn_id = None
        self.following = None
        self.closed = False
        self.mic = BrowserMic()
        self.speaker = BrowserSpeaker(send, models.kokoro.sample_rate, self.on_heard, self.record)
        self.audio = None
        self.playback_info = {}
        self.probes = []
        # Only the model weights and executors are shared. Never put a peer ID on a shared model.
        asr, tts_engine = copy.copy(models.zipformer), copy.copy(models.kokoro)
        asr.owner = tts_engine.owner = self

        def vad(role):
            if not hasattr(models.vad, "_onnx_session") or not hasattr(models.vad, "_opts"):
                self.record("probe_unavailable", component="vad", role=role)
                return models.vad
            probe = VadProbe(models.vad._onnx_session, self.record, role)
            self.probes.append(probe)
            return silero.VAD(session=probe, opts=copy.copy(models.vad._opts))

        self.stt = stt.StreamAdapter(stt=asr, vad=vad("asr_gate"))
        self.tts = tts.StreamAdapter(tts=tts_engine)
        self.session = AgentSession(
            stt=self.stt, vad=vad("turn_gate"), tts=self.tts, transcription_timeout=2, aec_warmup_duration=0,
            turn_handling={
                "turn_detection": "vad", "endpointing": {"min_delay": 0.15},
                "interruption": {"mode": "vad", "min_duration": 0.1, "resume_false_interruption": False},
                "preemptive_generation": {"enabled": False},
            },
        )
        self.session.input.audio = self.mic
        self.session.output.audio = self.speaker
        self.session.on("user_state_changed", self.user_state)
        self.session.on("user_transcription_timeout", self.transcription_timeout)
        self.session.on("error", self.session_error)
        self.draft = None
        self.receipt = None
        self.route = None
        self.heard_revision = None
        self.heard_at = 0.0
        self.draft_history = deque(maxlen=32)
        self.turns = deque(maxlen=12)
        self.last_repeat = None
        self.delivered = deque(maxlen=12)
        self.active_text = ""
        self.speech = None
        self.worker = None
        self.next_line = None
        self.still_listening = False
        self.loading_notice = None
        self.health_task = None

    async def start(self):
        await self.session.start(BookingVoiceAgent(self.process_turn), session_host=False, record=False)
        self.health_task = asyncio.create_task(self.monitor_mic())

    async def monitor_mic(self):
        while True:
            await asyncio.sleep(1)
            self.report_health()

    def report_health(self):
        for probe in self.probes:
            probe.flush()
        if self.mic.received:
            self.record("mic_health", frames=self.mic.received, dropped=self.mic.dropped,
                        queue_size=self.mic.frames.qsize(), **self.mic.stats.values(),
                        mic_lost_pct=round(100*self.mic.dropped/self.mic.received, 3),
                        last_frame_age_ms=round((time.monotonic() - self.mic.last_frame_at) * 1000))

    def on_heard(self, revision):
        self.record("playback_completed", playback_id=self.speaker.sequence, summary_revision=revision)
        self.heard_revision = revision
        if self.following:
            self.next_line, self.following = self.following, None
        self.heard_at = time.time()

    def update(self, draft, receipt, effect=None):
        self.draft, self.receipt = draft, receipt
        self.draft_history.append((time.time(), draft))
        immediate = draft.pending_question and draft.pending_question.kind in {"cancel", "retain", "restart", "pickup_time"}
        if self.loading_notice and (not waiting(draft) or immediate):
            self.loading_notice.cancel()
            self.loading_notice = None
        if effect and not effect.announce:
            return
        if waiting(draft) and not immediate and (not effect or not effect.text):
            if not self.loading_notice:
                self.loading_notice = asyncio.get_running_loop().call_later(
                    0.75, self.say_notice, effect.action_id if effect else None,
                )
            return
        notice = effect.text if effect else None
        revision = None
        if effect and effect.prompt:
            prompt = effect.prompt
            self.heard_revision = None
        elif not notice or effect.follow_up:
            prompt = question(draft, receipt, spoken=True, route=getattr(self, "route", None))
            revision = (draft.summary_revision if not receipt and
                        not (draft.pending_question and draft.pending_question.kind == "cancel") else None)
        else:
            prompt = None
        text = " ".join(part for part in (notice, prompt) if part)
        if effect and effect.prompt and (text == self.active_text or self.next_line and self.next_line[0] == text):
            return
        action_id = effect.action_id if effect else None
        if effect and effect.next_step and effect.next_step != "summary":
            revision = None
        if notice and prompt and (revision is not None or effect.playback_kind == "faq"):
            self.say(notice, action_id=action_id, kind=effect.playback_kind)
            self.following = (prompt, revision, action_id, False, "summary" if revision is not None else "question")
        else:
            self.say(text, revision, action_id=action_id, kind=effect.playback_kind if effect else "notice")

    def say_notice(self, action_id):
        if waiting(self.draft):
            self.say("Mình đang tra địa điểm.", action_id=action_id, progress=True)

    def after_current_line(self, text):
        # A turn starting during the receipt discards this optional route update.
        if self.next_line:
            line, revision, action_id, progress, kind = self.next_line
            self.next_line = (line + " " + text, revision, action_id, progress, kind)
        elif self.speech:
            self.next_line = (text, None, None, False, "notice")
        else:
            self.say(text)

    def say(self, text, summary_revision=None, *, action_id=None, progress=False, kind="notice"):
        self.following = None
        self.heard_revision = None
        if summary_revision is not None:
            kind = "summary"
        self.next_line = (text, summary_revision, action_id, progress, kind)
        if self.speech:
            self.speech.interrupt()
            self.speaker.clear_buffer()
        if not self.still_listening and (self.worker is None or self.worker.done()):
            self.worker = asyncio.create_task(self.play_lines())

    async def play_lines(self):
        while self.next_line and not self.still_listening:
            text, revision, action_id, progress, kind = self.next_line
            self.next_line = None
            self.active_text = text
            if revision is not None:
                self.heard_revision = None
            self.speaker.begin(revision, text)
            self.record("assistant_transcript", text=text, playback_id=self.speaker.sequence, summary_revision=revision,
                        action_id=str(action_id) if action_id else None, progress=progress, playback_kind=kind)
            self.playback_info = dict(playback_id=self.speaker.sequence, action_id=str(action_id) if action_id else None)
            self.speech = self.session.say(text, allow_interruptions=True, add_to_chat_ctx=False)
            try:
                await asyncio.wait_for(self.speech.wait_for_playout(), timeout=45)
            except TimeoutError:
                self.record("playback_timeout", **self.playback_info)
                self.speech.interrupt()
                self.send({"type": "voice_warning", "message": "Âm thanh phản hồi bị gián đoạn. Bạn nói đọc lại để nghe lại nhé."})
                self.speaker.clear_buffer()
                await self.speech.wait_for_playout()
            finally:
                self.speaker.clear_buffer()
                self.speech = None
                self.active_text = ""

    def user_state(self, event):
        self.still_listening = event.new_state == "speaking"
        self.send({"type": "listening", "speaking": self.still_listening})
        if not self.still_listening:
            if self.turn_id:
                self.record("speech_stopped", action_id=str(self.turn_id), stopped_at=event.created_at,
                            sample_offset=self.mic.received * MIC_SAMPLES)
            if self.next_line and (self.worker is None or self.worker.done()):
                self.worker = asyncio.create_task(self.play_lines())
            return
        eligible = (self.heard_revision if self.speaker.current is None and event.created_at > self.heard_at
                    else None)
        at_start = next((draft for timestamp, draft in reversed(self.draft_history)
                         if timestamp <= event.created_at), self.draft)
        self.turn_id = action_id = uuid4()
        self.heard_revision = None
        self.following = None
        turn = Turn.capture(at_start, eligible, event.created_at)
        turn = replace(turn, valid=lambda: not self.closed and self.turn_id == action_id)
        self.record("speech_started", action_id=str(action_id), started_at=event.created_at,
                    sample_offset=self.mic.received * MIC_SAMPLES, question_id=turn.question_id,
                    summary_revision=eligible, generations=turn.generations)
        self.turns.append((event.created_at, turn, self.active_text, action_id))
        self.next_line = None
        if self.speech:
            self.speech.interrupt()
            self.speaker.clear_buffer()

    def process_turn(self, text, started_at, stopped_at=None):
        raw_text = text
        action_id = uuid4()
        asr_at = time.time()
        text = text.strip()[:350].strip()
        reason, entry = match_turn(self.turns, started_at)
        if entry:
            _, turn, overlap, action_id = entry
            if action_id in self.delivered:
                reason="duplicate"
        if reason != "matched":
            self.record("asr_transcript", disposition=reason, action_id=str(action_id), text=raw_text,
                        started_at=started_at, stopped_at=stopped_at, asr_at=asr_at)
            # A newer utterance owns the response. Never prompt over it or consume its consent.
            if (reason=="unmatched" and not self.closed and not self.still_listening
                    and self.last_repeat!=self.turn_id and self.turn_id not in self.delivered):
                self.last_repeat=self.turn_id
                self.update(self.draft, self.receipt, Effect(text="Bạn nói lại giúp mình nhé.", follow_up=True))
            return
        self.delivered.append(action_id)
        plain = clean(text)
        if not text or (overlap and len(plain.split()) >= 8 and not short_command(text) and contains(clean(overlap), plain)):
            self.record("asr_transcript", action_id=str(action_id), text=raw_text, started_at=started_at,
                        stopped_at=stopped_at, asr_at=asr_at, disposition="echo" if text else "empty")
            if self.draft.summary_revision is not None:
                self.update(self.draft, self.receipt)
            return
        # Zipformer can hear “chọn số một” as “trong số một”.
        if turn.choices.get(turn.focus) and plain in {"trong so mot", "trong so 1"}:
            text = "Chọn số một"
        elif turn.summary_revision is not None and CONFIRMATION_MISHEARD.fullmatch(plain):
            text = "Đồng ý tạo cuốc"
        self.record("asr_transcript", action_id=str(action_id), text=raw_text, submitted_text=text,
                    started_at=started_at, stopped_at=stopped_at, asr_at=asr_at,
                    disposition="submitted", focus=turn.focus,
                    summary_revision=turn.summary_revision, question_id=turn.question_id, question_kind=turn.question_kind)
        self.send({"type": "user_caption", "text": raw_text})
        self.submit(SubmitText(type="submit_text", action_id=action_id, text=text,
                               summary_revision=turn.summary_revision, question_id=turn.question_id), turn)

    def transcription_timeout(self, _event):
        self.record("asr_timeout", action_id=str(self.turn_id))
        if (not self.closed and not self.still_listening and self.last_repeat != self.turn_id
                and self.turn_id not in self.delivered):
            self.last_repeat = self.turn_id
            self.update(self.draft, self.receipt, Effect(text="Mình chưa nhận đủ lời bạn nói.", follow_up=True))

    def session_error(self, event):
        LOG.warning("booking_voice_error %s", type(event.error).__name__)
        self.record("voice_session_error", error_type=type(event.error).__name__)
        self.send({"type": "voice_warning", "message": "Giọng nói đang gián đoạn. Hãy tải lại trang để thử lại."})

    async def aclose(self):
        self.closed = True
        self.following = None
        if self.health_task:
            self.health_task.cancel()
            await asyncio.gather(self.health_task, return_exceptions=True)
        if self.loading_notice:
            self.loading_notice.cancel()
        if self.speech:
            self.speech.interrupt()
        self.speaker.clear_buffer()
        if self.worker:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
        try:
            await self.session.aclose()
        finally:
            await self.stt.aclose()
            await self.tts.aclose()
            self.report_health()
