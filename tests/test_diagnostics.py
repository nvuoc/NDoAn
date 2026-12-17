"""Kiểm thử không cần API, mic hoặc GPU."""
import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx

from core.diagnostics import ConversationLog, conversation_files, open_run_directory, public_event
from core.language import BookingLanguage
from core.models import BookingStore, SelectVehicle
from core.replay import replay
from core.report import analyze, build, compare, read_run, summarize
from core.service import BookingService
from core.soundlog import SignalStats
from core.telemetry import scope
from core.vietmap import MapError, VietMap


class TestLog(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = open_run_directory(self.root)
        self.did, self.aid = str(uuid4()), str(uuid4())
        self.journal = ConversationLog(self.folder, ["K/secret"], segment_bytes=1900)
        self.addCleanup(self.journal.close)

    def record(self, name, **fields):
        self.journal.record(name, draft_id=self.did, action_id=self.aid, **fields)

    def events(self):
        self.journal.flush()
        return read_run(self.folder, [])

    def test_privacy_and_reports(self):
        self.record("action_received",action=dict(type="submit_text", text="=SECRET<script>K%2Fsecret"))
        self.record("debug_qwen",body="DEBUG_DATA")
        self.record("language_result",raw_response="RAW_DATA")
        self.record("state_touched",previous_status="collecting",previous_revision=2,revision=3)
        self.record("backend_stop")
        events = self.events()
        text = json.dumps(events)
        for secret in ("K/secret","K%2Fsecret","DEBUG_DATA","RAW_DATA"):
            self.assertNotIn(secret,text)
        self.assertEqual(public_event(events[2])["previous_revision"],2)
        self.assertNotIn("SECRET",json.dumps([public_event(e) for e in events]))
        path = build(self.folder)
        self.assertIn("&lt;script&gt;",path.read_text(encoding="utf8"))
        self.assertIn("'=SECRET",(path.parent/"turns.csv").read_text(encoding="utf-8-sig"))
        public = build(self.folder,include_content=False)
        for f in public.parent.iterdir():
            self.assertNotIn("SECRET", f.read_text(encoding="utf-8-sig"))

    def test_rotation_gap_compare(self):
        for i in range(50):
            self.record("component_timing", component="asr", operation="test", elapsed_ms=i, status="ok")
        self.journal.close()
        segments = conversation_files(self.folder)
        self.assertGreater(len(segments),1)
        with segments[-1][1].open("ab") as f:
            f.write(b'{"event":')
        self.assertTrue(build(self.folder).exists())
        info = json.loads((self.folder/"session_summary.json").read_text(encoding="utf8"))
        self.assertTrue(info["warnings"])
        self.assertEqual(info["statistics"][0]["p95"],47)
        other = open_run_directory(self.root)
        self.assertTrue(compare(self.folder,other).exists())

    def test_disk_full(self):
        with patch.object(self.journal,"append",side_effect=OSError("disk full")):
            self.record("user_mark")
            self.journal.flush()
            self.assertTrue(self.journal.write_failed)
        self.record("backend_stop")
        self.assertTrue(any(r["event"]=="journal_gap" for r in self.events()))

    def test_voice_link(self):
        common = dict(connection_id="c", playback_id=4)
        self.record("speech_stopped",stopped_at=10)
        self.record("assistant_transcript",text="hello",**common)
        self.journal.record("first_pcm_sent",draft_id=self.did,**common)
        self.journal.record("browser_playback_started",draft_id=self.did,started_at=10.8,received_at=10.6,**common)
        self.record("playback_interrupted",**common)
        self.record("mic_health",voice_id="v",dropped=2)
        self.record("connection_closed",close_code=1006)
        self.record("user_mark")
        turns,_,issues,_=analyze(self.events(),[],[])
        self.assertEqual(turns[0]["end_to_audio_ms"],800)
        self.assertEqual(turns[0]["browser_buffer_ms"],200)
        self.assertTrue(turns[0]["marked"])
        self.assertEqual([r["level"] for r in issues],["INFO","WARNING","WARNING","MARK"])

    def test_signal(self):
        x=SignalStats()
        x.add(bytes(640))
        x.add(b"\x00\x80"*320)
        self.assertEqual(x.values()["clipped_pct"],50)
        self.assertEqual(x.values()["silent_pct"],50)

    async def test_qwen(self):
        for kind in ("503","timeout","bad_json","empty","ok"):
            def fake(request):
                if kind=="timeout":
                    raise httpx.ReadTimeout("timeout",request=request)
                if kind=="503":
                    return httpx.Response(503)
                if kind=="bad_json":
                    return httpx.Response(200,text="data: [\n")
                if kind=="empty":
                    return httpx.Response(200,text="data: [DONE]\n")
                event = dict(choices=[dict(delta=dict(content="test"))], timings=dict(prompt_ms=20,predicted_ms=8))
                return httpx.Response(200,text="data: "+json.dumps(event)+"\ndata: [DONE]\n")
            async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as c:
                qwen = BookingLanguage(c,"http://offline","test")
                try:
                    await qwen.complete("",{},self.record)
                except (ValueError,httpx.HTTPError):
                    pass
        finishes = [e for e in self.events() if e["event"]=="qwen_finished"]
        self.assertEqual([e.get("error_type") for e in finishes],
                         ["HTTPStatusError","ReadTimeout","JSONDecodeError","EmptyResponse",None])
        self.assertEqual(finishes[0]["http_status"],503)
        self.assertEqual(finishes[-1]["inference_ms"],28)
        self.assertEqual(len(analyze(self.events(),[],[])[2]),4)

    async def test_map_failures(self):
        for code in (401,429,503,0):
            def fake(request):
                if not code:
                    raise httpx.ConnectError("no network")
                return httpx.Response(code)
            async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as c:
                with scope(self.journal,self.did,self.aid), self.assertRaises(MapError):
                    await VietMap(c,"K/secret").autocomplete("Hà Nội")
        rows = self.events()
        self.assertEqual([e["http_status"] for e in rows],[401,429,503,None])
        self.assertEqual(rows[-1]["network_error"],"ConnectError")

    async def test_concurrent_duplicate_replay(self):
        store = BookingStore(self.root/"booking.sqlite3")
        svc = BookingService(store,None,None,lambda *args:None,events=self.journal)
        async def run(n):
            did = str(uuid4())
            svc.open(did,create=True)
            act = SelectVehicle(type="select_vehicle",action_id=uuid4(),vehicle_seats=n)
            for _ in range(2):
                self.journal.record("action_received",draft_id=did, action_id=str(act.action_id),action=act.model_dump(mode="json"))
                await svc.perform(did,act)
            self.assertEqual(store.get(did)[0].vehicle_seats,n)
            return did, str(act.action_id)
        keys = await asyncio.gather(run(4),run(7))
        await svc.aclose()
        events=self.events()
        self.assertEqual(sum(e["event"]=="duplicate_action" for e in events),2)
        self.assertTrue(all((e["draft_id"],e["action_id"]) in keys for e in events if e.get("action_id")))
        path = await replay(self.folder)
        output = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(len(output["actions"]),4)
        self.assertTrue(all(r["matches"] for r in output["actions"]))

    async def test_db_busy(self):
        store = BookingStore(self.root/"booking.sqlite3")
        db = store.connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            with scope(self.journal,self.did,self.aid), self.assertRaises(sqlite3.OperationalError):
                store.apply(self.did, lambda d:None)
        finally:
            db.close()
        self.assertTrue(any(r.get("error_code")=="SQLITE_BUSY" for r in self.events()))

    def test_missing_gpu(self):
        self.record("backend_stop")
        self.journal.close()
        (self.folder/"resources.jsonl").write_text(json.dumps(dict(timestamp="2026-01-01T00:00:00+00:00",
                                                                  cpu_pct=0, gpu_pct=None, vram_used_mib=120)))
        self.assertIn("Thiếu mức sử dụng GPU",build(self.folder).read_text(encoding="utf8"))
        self.assertEqual(summarize([dict(status="error",elapsed_ms=1)]),[])
