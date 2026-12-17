"""Backend HTTP và WebSocket chạy riêng trên loopback."""

import argparse
import asyncio
import json
import logging
import os
import signal
import sqlite3
import time
from .soundlog import AudioWriter
from .telemetry import ms
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from aiohttp import WSMsgType, web
from dotenv import load_dotenv
from pydantic import ValidationError

from .diagnostics import ConversationLog, SecretFormatter, open_run_directory
from .dialogue import answer, estimate
from .fields import pickup_label
from .language import BookingLanguage, voice_control
from .models import ACTION, ROLES, BookingError, BookingStore, SubmitText
from .paths import ROOT, STATIC
from .service import STORING_ERROR, BookingService, Effect, Turn, question, waiting
from .vietmap import BookingPlaces, BookingRoutes, VietMap, spoken_route
from .voice import MIC_RATE, MIC_SAMPLES, VoiceConnection, VoiceModels


LOG = logging.getLogger(__name__)
BROWSER_DIAGNOSTICS = {
    "mic_permission_denied", "mic_unavailable", "mic_start_failed", "map_config_failed",
    "map_tile_failed", "map_init_failed", "websocket_reconnected", "playback_interrupted",
}
PLAYBACK_TIMING_SOURCES = {"audio_output_timestamp", "latency_estimate"}
ZOOM_RESULTS = {
    "limit": "Bản đồ đã tới giới hạn thu phóng.",
    "unavailable": "Chưa điều chỉnh được vì bản đồ chưa sẵn sàng.",
    "timeout": "Chưa nhận được phản hồi từ bản đồ.",
}


def public_place(place):
    return place.model_dump(exclude={"provider_ref", "spoken_label"}) if place else None


def present(draft, receipt, effect=None, *, route=None):
    state = draft.model_dump(exclude=set(ROLES))
    state["pickup_time_label"] = "Đang làm rõ giờ đón" if draft.pending_time_hint else pickup_label(draft)
    state["estimated_fare_vnd"] = (estimate(draft.vehicle_seats, route["distance_m"])
                                   if route and route["status"] == "ready" and draft.vehicle_seats else None)
    for role in ROLES:
        slot = getattr(draft, role)
        proposing = (role == draft.focus and slot.status == "choosing" and draft.pending_question
                     and draft.pending_question.kind == "location")
        state[role] = slot.model_dump(include={"raw_text", "status", "generation"})
        state[role].update(
            candidates=[item.model_dump(include={"candidate_id", "display_label", "kind", "approximate"})
                        for item in slot.candidates[:1]] if proposing else [],
            area_hint=public_place(slot.area_hint), resolved=public_place(slot.resolved),
            proposal=public_place(slot.proposal) if proposing else None,
            reference=public_place(slot.reference),
            choice_purpose=slot.choice_purpose,
            quality=slot.location_quality, location_label=slot.location_label,
        )
    state["receipt"] = receipt.model_dump() if receipt else None
    state["route"] = route
    if effect and effect.prompt:
        state["question"] = effect.prompt
        state["summary_revision"] = None
    else:
        state["question"] = question(draft, receipt)
    state["message"] = effect.text if effect else None
    state["show_vehicles"] = (draft.focus == "vehicle" and draft.status == "collecting"
                              and not draft.pending_time_hint) or bool(
        effect and effect.show_vehicles
    )
    state["waiting"] = waiting(draft)
    return state


def draft_id_from(value):
    try:
        return str(UUID(value))
    except (ValueError, TypeError, AttributeError):
        raise web.HTTPBadRequest(text="Mã bản nháp không hợp lệ.") from None


class Peer:
    def __init__(self, backend, ws, draft, receipt):
        self.backend = backend
        self.ws = ws
        self.draft = draft
        self.receipt = receipt
        self.connection_id = uuid4().hex
        self.outbox = asyncio.Queue(maxsize=1200)
        self.actions = set()
        self.map_commands = {}
        self.voice = None
        self.closing = False
        self.recording = None
        self.playback_sequence = 0
        self.sent_playback = None
        self.last_action = None
        self.pcm_stats = {}

    def record(self, event, **fields):
        if event in {"speech_started", "asr_transcript", "action_received"}:
            self.last_action = fields.get("action_id")
        if self.backend.events:
            self.backend.events.record(event, draft_id=self.draft.draft_id,
                                       connection_id=self.connection_id, **fields)

    def send(self, message):
        if isinstance(message, dict):
            logged = message
            if (state := message.get("state")) and (route := state.get("route")):
                logged = {**message, "state": {**state, "route": {
                    key: value for key, value in route.items() if key != "coordinates"
                }}}
            self.record("server_message", message=logged, action_id=logged.get("action_id"))
        if self.ws.closed:
            return
        if self.recording and self.recording.both:
            if isinstance(message, bytes):
                key = int.from_bytes(message[:4], "little")
                self.recording.write(f"turn_{self.recording.voice_id}_{key}_output", 24000, message[4:])
            elif message.get("type") in {"playback_end", "playback_stop"}:
                key = message["playback_id"]
                self.recording.write(f"turn_{self.recording.voice_id}_{key}_output", 24000, b"", True)
        if self.outbox.full():
            self.record('websocket_backlog', queue_size=self.outbox.qsize())
            self.outbox.get_nowait()
            self.outbox.put_nowait(None)
        else:
            self.outbox.put_nowait((time.perf_counter(), message))

    async def send_messages(self):
        try:
            while True:
                item = await self.outbox.get()
                if item is None:
                    await self.ws.close(code=1013, message=b"Output backlog")
                    return
                queued, message = item
                wait_ms = ms(queued)
                sending = time.perf_counter()
                if isinstance(message, bytes):
                    await self.ws.send_bytes(message)
                    playback_id = int.from_bytes(message[:4], "little")
                    stats = self.pcm_stats.setdefault(playback_id, dict(frames=0, work_ms=0, queue_ms=0))
                    stats["frames"] += 1
                    stats["work_ms"] += ms(sending)
                    stats["queue_ms"] += wait_ms
                    if playback_id != self.sent_playback:
                        self.sent_playback = playback_id
                        self.record("first_pcm_sent", playback_id=playback_id, queue_ms=wait_ms, send_ms=ms(sending))
                else:
                    await self.ws.send_json(message)
                    self.record("component_timing", component="websocket", operation=message.get("type"),
                                action_id=message.get("action_id"), playback_id=message.get("playback_id"),
                                status="ok", queue_ms=wait_ms, work_ms=ms(sending), elapsed_ms=ms(queued))
                    if message.get("type") in {"playback_end", "playback_stop"}:
                        key = message.get("playback_id")
                        if stats := self.pcm_stats.pop(key, None):
                            n = stats["frames"]
                            self.record("component_timing", component="websocket", operation="pcm_frame_mean",
                                        status="ok", playback_id=key, frames=n, work_ms=stats["work_ms"]/n,
                                        queue_ms=stats["queue_ms"]/n, elapsed_ms=(stats["queue_ms"]+stats["work_ms"])/n)
        except (ConnectionError, RuntimeError) as exc:
            self.record("websocket_failed", error_type=type(exc).__name__)
            await self.ws.close()

    def publish(self, draft, receipt, effect=None):
        self.draft, self.receipt = draft, receipt
        state = self.state(draft, receipt, effect)
        self.send({"type": "state", "state": state, "action_id": effect.action_id if effect else None})
        self.update_voice(state["route"], effect)
        if effect and effect.new_draft_id:
            self.send({"type": "new_draft", "draft_id": effect.new_draft_id})

    def state(self, draft, receipt, effect=None):
        routes = getattr(self.backend, "routes", None)
        return present(draft, receipt, effect, route=routes.current(draft, receipt) if routes else None)

    def route_summary(self, receipt):
        routes = getattr(self.backend, "routes", None)
        return routes.current(self.draft, receipt) if routes else None

    def update_voice(self, route, effect=None):
        if self.voice:
            self.voice.route = route
            self.voice.update(self.draft, self.receipt, effect)

    def submit(self, action, turn=None):
        self.record("action_received", action_id=str(action.action_id), action=action.model_dump(mode="json"))
        if self.closing:
            return
        if len(self.actions) >= 8:
            self.send_error("busy", "Đang xử lý các lượt trước. Bạn thử lại nhé.", action.action_id)
            return
        if not self.backend.ready:
            self.send_error("loading", "Ứng dụng đang nạp model. Bạn thử lại sau khi sẵn sàng.", action.action_id)
            return
        if isinstance(action, SubmitText) and turn is None:
            turn = Turn.capture(self.draft, action.summary_revision)
        task = asyncio.create_task(self.run_action(action, turn))
        self.actions.add(task)
        task.add_done_callback(self.actions.discard)

    async def run_action(self, action, turn):
        control = voice_control(action.text) if self.voice and isinstance(action, SubmitText) else None
        if control == "mic_off":
            self.send({"type": "mic_off"})
            return
        try:
            if control in {"zoom_in", "zoom_out"}:
                await self.zoom(control, str(action.action_id))
                return
            if control in {"route_read", "route_retry"}:
                self.handle_route(control, str(action.action_id))
                return
            draft, receipt = await self.backend.service.perform(self.draft.draft_id, action, turn)
        except BookingError as exc:
            self.record("action_rejected", action_id=str(action.action_id), error_code=exc.code)
            if exc.code == "stale_turn":
                return
            if exc.code.startswith("stale_"):
                try:
                    self.draft, self.receipt = self.backend.service.open(self.draft.draft_id)
                except (sqlite3.Error, ValidationError):
                    self.send_error("storage_error", STORING_ERROR, action.action_id)
                    return
            self.send_error(exc.code, str(exc), action.action_id)
            if self.voice:
                self.update_voice(self.route_summary(self.receipt))
        except Exception as exc:
            LOG.exception("booking_request_failed")
            if self.backend.events:
                self.backend.events.record_exception("booking_request_failed", exc, draft_id=self.draft.draft_id,
                                                     connection_id=self.connection_id, action_id=str(action.action_id))
            self.send_error("internal_error", STORING_ERROR, action.action_id)
        else:
            self.send({"type": "action_result", "action_id": str(action.action_id),
                       "state": self.state(draft, receipt)})

    async def zoom(self, command, action_id):
        if action_id in self.map_commands:
            return
        voice = self.voice
        result = asyncio.get_running_loop().create_future()
        self.map_commands[action_id] = result
        self.send({"type": "map_command", "action_id": action_id, "command": command})
        try:
            status = await asyncio.wait_for(result, timeout=2)
        except TimeoutError:
            status = "timeout"
        finally:
            self.map_commands.pop(action_id, None)
        self.record("map_command_result", action_id=action_id, command=command, status=status)
        if self.voice is voice and not self.closing:
            text = ("Đã phóng to bản đồ." if command == "zoom_in" else "Đã thu nhỏ bản đồ.")
            self.answer_control(text if status == "applied" else ZOOM_RESULTS[status], action_id)

    def handle_route(self, control, action_id):
        receipt, routes = self.receipt, self.backend.routes
        if not routes or self.draft.status == "cancelled":
            self.answer_control("Chưa có tuyến cho cuốc này.", action_id)
            return
        if control == "route_retry":
            routes.update(self.draft, receipt, retry=True, action_id=action_id)
            self.backend.publish_route(self.draft.draft_id)
        route = routes.current(self.draft, receipt)
        if route:
            text = spoken_route(route)
        else:
            text = answer("distance", "", self.draft, None, route)
        self.answer_control(text, action_id, follow_up=not receipt)

    def answer_control(self, text, action_id, *, follow_up=True):
        self.publish(self.draft, self.receipt, Effect(text=text, follow_up=follow_up, action_id=action_id))

    def acknowledge_map(self, data):
        action_id, status = data.get("action_id"), data.get("status")
        if isinstance(action_id, str) and isinstance(status, str) and status in {"applied", "limit", "unavailable"}:
            if (result := self.map_commands.get(action_id)) and not result.done():
                result.set_result(status)

    def record_browser(self, kind, data):
        if kind == "browser_diagnostic":
            code = data.get("code")
            if isinstance(code, str) and code in BROWSER_DIAGNOSTICS:
                self.record(kind, code=code)
            return
        playback_id, started_at, source = (data.get(key) for key in ("playback_id", "started_at", "timing_source"))
        now = time.time()
        if (self.voice and type(playback_id) is int and 0 < playback_id <= self.voice.speaker.sequence
                and type(started_at) in (int, float) and now - 300 <= started_at <= now + 5
                and isinstance(source, str) and source in PLAYBACK_TIMING_SOURCES):
            received = data.get("received_at")
            if type(received) not in (float, int) or not now-300 <= received <= now+5:
                received = None
            self.record(kind, playback_id=playback_id, started_at=started_at, timing_source=source,
                        received_at=received, voice_id=self.voice.voice_id)

    def send_error(self, code, message, action_id=None):
        self.send({"type": "error", "code": code, "message": message,
                   "action_id": str(action_id) if action_id else None,
                   "state": self.state(self.draft, self.receipt)})

    async def start_voice(self):
        if not self.backend.voice_models:
            self.send({"type": "voice_warning", "message": "Giọng nói chưa sẵn sàng. Bạn có thể tắt rồi mở lại mic sau khi nạp xong."})
            return
        if not self.voice:
            voice = None
            try:
                voice = VoiceConnection(self.backend.voice_models, self.send, self.submit, self.record)
                voice.draft, voice.receipt = self.draft, self.receipt
                voice.speaker.sequence = self.playback_sequence
                await voice.start()
                if self.backend.record_mic or self.backend.record_audio:
                    self.recording = AudioWriter(self.backend.events.directory, voice.voice_id, voice.record,
                                                 self.backend.record_audio)
                    voice.audio = self.recording
                    voice.record("mic_recording", sample_rate=MIC_RATE, both=self.backend.record_audio)
                self.voice = voice
            except Exception as exc:
                LOG.exception("booking_voice_start_failed")
                if self.backend.events:
                    self.backend.events.record_exception("booking_voice_start_failed", exc, draft_id=self.draft.draft_id,
                                                         connection_id=self.connection_id)
                await self.close_recording()
                if voice:
                    await voice.aclose()
                self.send({"type": "voice_warning", "message": "Chưa mở được phiên giọng nói. Hãy tải lại trang để thử lại."})
                return
        self.send({"type": "voice_ready", "recording": bool(self.recording)})
        greeting = Effect(text="Chào bạn.", follow_up=True) if self.draft.revision == 0 else None
        self.update_voice(self.route_summary(self.receipt), greeting)

    async def close_recording(self):
        recording, self.recording = self.recording, None
        if recording:
            await asyncio.to_thread(recording.close)

    async def stop_voice(self):
        voice, self.voice = self.voice, None
        try:
            if voice:
                self.playback_sequence = voice.speaker.sequence
                await voice.aclose()
        finally:
            await self.close_recording()

    async def receive(self, message):
        if message.type == WSMsgType.BINARY:
            if self.voice and len(message.data) == MIC_SAMPLES * 2:
                if self.recording:
                    self.recording.write(self.recording.mic, MIC_RATE, message.data)
                self.voice.mic.push(message.data)
            return
        if message.type != WSMsgType.TEXT:
            return
        data = None
        try:
            data = json.loads(message.data)
            if not isinstance(data, dict):
                raise ValueError
            kind = data.get("type")
            if kind == "voice_start":
                self.record("client_message", message={"type": kind})
                await self.start_voice()
            elif kind == "voice_stop":
                self.record("client_message", message={"type": kind})
                await self.stop_voice()
            elif kind == "playback_done":
                if self.voice and type(data.get("playback_id")) is int:
                    self.record("client_message", message={"type": kind, "playback_id": data["playback_id"]})
                    self.voice.speaker.acknowledge(data["playback_id"])
            elif kind == "mic_stats":
                frames, dropped, stamp = (data.get(key) for key in ("frames","dropped","sent_at"))
                now = time.time()
                if (self.voice and type(frames) is int and type(dropped) is int and 0 <= dropped <= frames <= 10**9
                        and type(stamp) in (int,float) and now-300 <= stamp <= now+1):
                    self.voice.record("component_timing", component="mic", operation="browser_marker", status="ok",
                                      frames=frames, dropped=dropped, elapsed_ms=round(max(0,now-stamp)*1000,2))
            elif kind == "mark_issue":
                if self.backend.events and not self.backend.events.write_failed:
                    self.record("user_mark", action_id=self.last_action, revision=self.draft.revision)
                    self.send({"type": "issue_marked", "ok": True})
                else:
                    self.send({"type": "issue_marked", "ok": False})
            elif kind == "map_command_result":
                self.acknowledge_map(data)
            elif kind in ("browser_diagnostic", "browser_playback_started"):
                self.record_browser(kind, data)
            else:
                self.submit(ACTION.validate_json(message.data))
        except (ValueError, ValidationError):
            action_id = data.get("action_id") if isinstance(data, dict) else None
            try:
                action_id = str(UUID(str(action_id)))
            except ValueError:
                action_id = None
            self.send_error("invalid_action", "Thao tác không hợp lệ.", action_id)

    async def aclose(self):
        self.closing = True
        for task in list(self.actions):
            task.cancel()
        await asyncio.gather(*self.actions, return_exceptions=True)
        await self.stop_voice()


class BookingWeb:
    def __init__(self, port, tilemap_key, events=None):
        self.host = f"127.0.0.1:{port}"
        self.tilemap_key = tilemap_key
        self.events = events
        self.states = dict(backend="ready", sqlite="loading", qwen="loading", voice="loading")
        self.service = None
        self.routes = None
        self.voice_models = None
        self.peers = {}
        self.record_mic = False
        self.record_audio = False

    @property
    def ready(self):
        return self.service is not None and self.states["qwen"] == "ready"

    def publish(self, draft, receipt, effect):
        if self.routes:
            action_id = effect.action_id if effect else None
            self.routes.update(draft, receipt, action_id=str(action_id) if action_id else None)
        for peer in tuple(self.peers.get(draft.draft_id, ())):
            peer.publish(draft, receipt, effect)

    def publish_route(self, draft_id):
        for peer in tuple(self.peers.get(draft_id, ())):
            route = self.routes.current(peer.draft, peer.receipt)
            previous = peer.voice.route if peer.voice else None
            if (peer.receipt and peer.voice and previous and previous["status"] == "pending" and route
                    and route["status"] == "ready" and not peer.voice.still_listening):
                peer.send({"type": "state", "state": peer.state(peer.draft, peer.receipt)})
                peer.voice.route = route
                peer.voice.after_current_line(spoken_route(route))
            else:
                peer.publish(peer.draft, peer.receipt, Effect(announce=False))

    async def health(self, _request):
        values = set(self.states.values())
        overall = "loading" if "loading" in values else "error" if "error" in values else "ready"
        status = {"loading": 503, "error": 500, "ready": 200}[overall]
        return web.json_response({"status": overall, "components": self.states, "text_ready": self.ready}, status=status)

    async def config(self, _request):
        return web.json_response({"tilemap_key": self.tilemap_key})

    async def index(self, _request):
        return web.FileResponse(STATIC / "index.html")

    async def draft(self, request):
        if not self.service:
            return web.json_response({"code": "loading", "message": "Ứng dụng đang khởi động."}, status=503)
        draft_id = draft_id_from(request.match_info["draft_id"])
        try:
            draft, receipt = self.service.open(draft_id, create=request.method == "PUT")
        except BookingError as exc:
            return web.json_response({"code": exc.code, "message": str(exc)}, status=404)
        except (sqlite3.Error, ValidationError):
            LOG.exception("booking_draft_read_error")
            return web.json_response({"code": "storage_error", "message": STORING_ERROR}, status=503)
        if self.routes:
            self.routes.update(draft, receipt)
        route = self.routes.current(draft, receipt) if self.routes else None
        return web.json_response(present(draft, receipt, route=route))

    async def websocket(self, request):
        if request.headers.get("Origin") != f"http://{self.host}":
            raise web.HTTPForbidden()
        if not self.service:
            raise web.HTTPServiceUnavailable()
        draft_id = draft_id_from(request.query.get("draft_id"))
        try:
            draft, receipt = self.service.open(draft_id)
        except BookingError as exc:
            raise web.HTTPNotFound(text=str(exc)) from None
        except (sqlite3.Error, ValidationError):
            if self.events:
                self.events.record("storage_failed", draft_id=draft_id, operation="websocket_open")
            LOG.exception("booking_draft_websocket_error")
            raise web.HTTPServiceUnavailable(text=STORING_ERROR) from None
        if self.routes:
            self.routes.update(draft, receipt)
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8192)
        await ws.prepare(request)
        peer = Peer(self, ws, draft, receipt)
        peer.record("connection_opened")
        readers = self.peers.setdefault(draft_id, set())
        readers.add(peer)
        try:
            peer.publish(*self.service.open(draft_id))
            sender = asyncio.create_task(peer.send_messages())
            try:
                async for message in ws:
                    await peer.receive(message)
            finally:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
        finally:
            readers.discard(peer)
            if not readers:
                self.peers.pop(draft_id)
                if self.routes:
                    self.routes.discard_preview(draft_id)
            await peer.aclose()
            peer.record("connection_closed", close_code=ws.close_code)
        return ws

    def make_app(self):
        @web.middleware
        async def local_only(request, handler):
            origin = request.headers.get("Origin")
            if request.host != self.host or (origin is not None and origin != f"http://{self.host}"):
                raise web.HTTPForbidden()
            response = await handler(request)
            if not response.prepared:
                response.headers["X-Content-Type-Options"] = "nosniff"
                response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
                if request.path.startswith("/api/") or request.path in {"/", "/health"}:
                    response.headers["Cache-Control"] = "no-store"
            return response

        async def shutdown(_app):
            await asyncio.gather(*(peer.ws.close(code=1001) for peers in tuple(self.peers.values())
                                   for peer in tuple(peers)))

        app = web.Application(middlewares=[local_only])
        app.router.add_get("/", self.index)
        app.router.add_get("/health", self.health)
        app.router.add_get("/api/config", self.config)
        app.router.add_get("/api/drafts/{draft_id}", self.draft)
        app.router.add_put("/api/drafts/{draft_id}", self.draft)
        app.router.add_get("/ws", self.websocket)
        app.router.add_static("/static/", STATIC)
        app.on_shutdown.append(shutdown)
        return app

    async def heartbeat(self):
        while True:
            before = time.monotonic()
            await asyncio.sleep(1)
            peers = [p for group in self.peers.values() for p in group]
            self.events.record("app_health", connections=len(peers), pending_actions=sum(len(p.actions) for p in peers),
                               outbox=sum(p.outbox.qsize() for p in peers), queue_size=self.events.queue.qsize(),
                               loop_lag_ms=round(max(0, time.monotonic()-before-1)*1000, 2), states=self.states.copy())

    async def resources(self, _app, db_path, qwen_url):
        local = httpx.AsyncClient(trust_env=False)
        maps = httpx.AsyncClient(timeout=httpx.Timeout(6, connect=2.5))
        pulse = asyncio.create_task(self.heartbeat()) if self.events else None
        task = asyncio.create_task(self.boot(db_path, qwen_url, local, maps))
        try:
            yield
        finally:
            if pulse:
                pulse.cancel()
                await asyncio.gather(pulse, return_exceptions=True)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if self.service:
                await self.service.aclose()
            if self.routes:
                await self.routes.aclose()
            if self.voice_models:
                await self.voice_models.aclose()
            await local.aclose()
            await maps.aclose()

    async def boot(self, db_path, qwen_url, local, maps):
        try:
            if self.events:
                self.events.record("backend_components", states=self.states.copy())
            started = time.perf_counter()
            store = BookingStore(db_path)
            if self.events:
                self.events.record("component_timing", component="sqlite", operation="load", elapsed_ms=ms(started), status="ok")
            vietmap = VietMap(maps, os.getenv("VIETMAP_API_KEY", "").strip())
            self.routes = BookingRoutes(store, vietmap, self.publish_route, self.events)
            self.states["sqlite"] = "ready"
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            self.states.update(sqlite="error", qwen="error", voice="error")
            LOG.exception("booking_sqlite_start_failed")
            if self.events:
                self.events.record_exception("booking_sqlite_start_failed", exc)
            return

        async def qwen():
            started = time.perf_counter()
            last_failure = {}
            try:
                async with asyncio.timeout(90):
                    while True:
                        try:
                            health = await local.get(f"{qwen_url.removesuffix('/v1')}/health", timeout=1)
                            health.raise_for_status()
                            response = await local.get(f"{qwen_url}/models", timeout=3)
                            model = response.raise_for_status().json()["data"][0]["id"]
                            break
                        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                            last_failure = {"error_type":type(exc).__name__,
                                            "http_status":getattr(getattr(exc,"response",None),"status_code",None)}
                            await asyncio.sleep(0.4)
                language = BookingLanguage(local, qwen_url, model)
                places = BookingPlaces(vietmap)
                self.service = BookingService(store, places, language, self.publish, events=self.events,
                                              route_view=self.routes.current)
                self.states["qwen"] = "ready"
            except TimeoutError:
                self.states["qwen"] = "error"
                LOG.error("booking_qwen_not_ready")
                if self.events:
                    self.events.record("booking_qwen_not_ready", **last_failure)
            finally:
                if self.events:
                    self.events.record("component_timing", component="qwen", operation="wait_ready",
                                       status="ok" if self.states["qwen"]=="ready" else "incomplete", elapsed_ms=ms(started))

        async def voice():
            try:
                self.voice_models = await VoiceModels.load(ROOT / "models" / "speech", self.events)
                self.states["voice"] = "ready"
            except Exception as exc:
                self.states["voice"] = "error"
                LOG.exception("booking_voice_boot_failed")
                if self.events:
                    self.events.record_exception("booking_voice_boot_failed", exc)

        async with asyncio.TaskGroup() as group:
            group.create_task(qwen())
            group.create_task(voice())
        LOG.info("booking_components status=%s", self.states)
        if self.events:
            self.events.record("backend_components", states=self.states.copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--qwen-port", type=int, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, help="Thư mục nhật ký của phiên khởi chạy")
    parser.add_argument("--record-mic", action="store_true")
    parser.add_argument("--record-audio", action="store_true")
    parser.add_argument("--debug-trace", action="store_true")
    parser.add_argument("--managed", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for name in ("httpx", "httpcore", "livekit"):
        logging.getLogger(name).setLevel(logging.WARNING)
    secrets = [os.getenv(name, "").strip() for name in ("VIETMAP_API_KEY", "VIETMAP_TILEMAP_KEY")]
    log_dir = args.log_dir
    try:
        if log_dir is None:
            log_dir = open_run_directory(args.db.parent)
            handler = logging.FileHandler(log_dir / "backend.log", encoding="utf-8")
            handler.setFormatter(logging.getLogger().handlers[0].formatter)
            logging.getLogger().addHandler(handler)
        else:
            log_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        LOG.warning("booking_log_directory_failed %s", type(exc).__name__)
        log_dir = None
    formatter = SecretFormatter(secrets, fmt="%(asctime)s %(levelname)s %(name)s %(message)s")
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)
    events = ConversationLog(log_dir, secrets, debug_trace=args.debug_trace) if log_dir else None
    LOG.info("booking_backend_start port=%d qwen_port=%d", args.port, args.qwen_port)
    if events:
        events.record("backend_start", port=args.port, qwen_port=args.qwen_port)
    backend = BookingWeb(args.port, secrets[1], events)
    monitor = None
    if events and not args.managed:
        from .resources import ResourceMonitor
        monitor = ResourceMonitor(log_dir, record_audio=args.record_audio, debug_trace=args.debug_trace).start()
        monitor.pids["backend"] = os.getpid()
    if (args.record_mic or args.record_audio) and not events:
        parser.error("Ghi âm yêu cầu thư mục nhật ký có thể ghi.")
    backend.record_mic = args.record_mic
    backend.record_audio = args.record_audio
    app = backend.make_app()
    app.cleanup_ctx.append(lambda app: backend.resources(
        app, args.db, f"http://127.0.0.1:{args.qwen_port}/v1",
    ))
    if os.name == "nt":
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        web.run_app(app, host="127.0.0.1", port=args.port, access_log=None, print=None, shutdown_timeout=3)
    finally:
        LOG.info("booking_backend_stop")
        if events:
            events.record("backend_stop")
            events.close()
            if monitor:
                monitor.close()
                from .report import finalize
                finalize(log_dir)


if __name__ == "__main__":
    main()
