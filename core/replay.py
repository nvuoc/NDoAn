"""Tái hiện tuần tự vào SQLite tạm. Không sử dụng khóa hoặc dịch vụ thật."""
import asyncio
import json
import tempfile
import wave
from collections import defaultdict, deque
from pathlib import Path

import httpx

from .language import BookingLanguage
from .models import ACTION, BookingError, BookingStore
from .paths import ROOT
from .report import output_json, read_run
from .service import BookingService, Turn
from .vietmap import BookingPlaces, VietMap


class RecordedAPI:
    def __init__(self, events, warnings):
        self.warnings = warnings
        self.requests = defaultdict(deque)
        self.maps = defaultdict(deque)
        outcomes = {e.get("request_id"): e for e in events if e["event"]=="qwen_finished"}
        self.key = None
        for e in events:
            key = e.get("draft_id"), e.get("action_id")
            if e["event"]=="debug_qwen":
                self.requests[key].append((e, outcomes.get(e.get("request_id"), {})))
            if e["event"]=="debug_http":
                params = tuple((k,str(v)) for k,v in e["params"])
                self.maps[(key,e["operation"],params)].append(e)

    def respond(self, request):
        if request.method == "POST":
            if self.requests[self.key]:
                e, finish = self.requests[self.key].popleft()
                if finish.get("error_type") in {"TimeoutError","ReadTimeout","ConnectTimeout"}:
                    raise httpx.ReadTimeout("Recorded timeout", request=request)
                status = finish.get("http_status") or 200
                chunk = {"choices":[{"delta":{"content":e.get("raw_response","")}}]}
                return httpx.Response(status,text="data: "+json.dumps(chunk)+"\n\ndata: [DONE]\n\n")
            name = "qwen"
        else:
            name = request.url.path.split("/")[-2]
            params = tuple((k,v) for k,v in request.url.params.multi_items() if k!="apikey")
            if records := self.maps[(self.key,name,params)]:
                row = records.popleft()
                return httpx.Response(row["http_status"], json=row["response"])
        self.warnings.append(f"{self.key[1]} • thiếu phản hồi {name}, không gọi mạng")
        return httpx.Response(503)


def recognize(engine, folder, filename):
    import numpy as np
    audio = (folder / "audio").resolve()
    path = (audio / filename).resolve()
    if path.parent != audio or not path.name.endswith("_input.wav"):
        raise ValueError("Tệp âm thanh không hợp lệ")
    with wave.open(str(path),"rb") as src:
        if src.getsampwidth()!=2 or src.getnchannels()!=1 or src.getnframes()>16000*120:
            raise ValueError("WAV đầu vào không hợp lệ")
        pcm = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
        return engine.decode(pcm.astype(np.float32)/32768,src.getframerate())


async def replay(folder, audio=False, draft_id=None):
    warnings, rows = [], []
    events = [e for e in read_run(folder,warnings) if not draft_id or e.get("draft_id")==draft_id]
    api = RecordedAPI(events, warnings)
    inputs, starts, states, before = {}, {}, {}, {}
    for e in events:
        key = (e.get("draft_id"),e.get("action_id"))
        if e.get("component")=="asr" and e.get("audio_file"):
            inputs[key] = e["audio_file"]
        if e["event"]=="speech_started":
            starts[key] = e["started_at"]
        if e["event"]=="graph_started":
            before[key] = e.get("state") or {}
        if e["event"] in {"state_touched","lookup_finished"} and e.get("state"):
            states[key] = e["state"]
    if audio and not inputs:
        raise ValueError("Không có đoạn WAV đầu vào. Cần chạy trước với --record-audio.")
    engine = None
    if audio:
        from .voice import ZipformerSTT
        engine = await asyncio.to_thread(ZipformerSTT, ROOT/"models"/"speech")
    try:
        with tempfile.TemporaryDirectory(prefix="booking-replay-") as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(api.respond), trust_env=False) as client:
                store = BookingStore(Path(tmp)/"booking.sqlite3")
                maps = BookingPlaces(VietMap(client,"offline"))
                language = BookingLanguage(client,"http://offline/v1","replay")
                service = BookingService(store,maps,language,lambda *args:None)
                try:
                    for e in events:
                        if e["event"]!="action_received":
                            continue
                        did, aid = api.key = e["draft_id"], e["action_id"]
                        row = dict(draft_id=did, action_id=aid)
                        rows.append(row)
                        draft,_ = service.open(did,create=True)
                        action = e["action"].copy()
                        question = before.get(api.key,{}).get("pending_question") or {}
                        if draft.pending_question and action.get("question_id") and action["question_id"]==question.get("question_id"):
                            action["question_id"] = draft.pending_question.question_id
                        if action["type"]=="select_candidate":
                            role = action["role"]
                            old = before.get(api.key,{}).get(role,{}).get("candidates",[])
                            current = getattr(draft,role).candidates
                            for idx, candidate in enumerate(old):
                                if idx<len(current) and candidate["candidate_id"]==action["candidate_id"]:
                                    action["candidate_id"] = current[idx].candidate_id
                        turn = None
                        if action["type"]=="submit_text":
                            if engine and api.key in inputs:
                                row["decoded"] = await asyncio.to_thread(recognize,engine,folder,inputs[api.key])
                                row["same_text"] = row["decoded"]==action["text"]
                                if not row["decoded"]:
                                    row["error"] = "empty_asr"
                                    continue
                                action["text"] = row["decoded"][:350]
                            turn = Turn.capture(draft,action.get("summary_revision"),starts.get(api.key))
                        previous = len(warnings)
                        try:
                            await service.perform(did,ACTION.validate_json(json.dumps(action)),turn)
                            while service.lookups:
                                await asyncio.gather(*list(service.lookups.values()))
                                await asyncio.sleep(0)
                        except BookingError as exc:
                            row["error"] = exc.code
                        current,_ = store.get(did)
                        row.update(status=current.status, revision=current.revision, vehicle_seats=current.vehicle_seats,
                                   missing_responses=len(warnings)-previous)
                        if expected := states.get(api.key):
                            row["matches"] = all(row[k]==expected.get(k) for k in ("status","revision","vehicle_seats"))
                finally:
                    await service.aclose()
    finally:
        if engine:
            await engine.aclose()
    path = folder/"reports"/("replay_audio.json" if audio else "replay.json")
    path.parent.mkdir(exist_ok=True)
    output_json(path,dict(mode="offline",warnings=warnings,actions=rows))
    return path
