"""Ghi và xuất nhật ký chẩn đoán cục bộ của ứng dụng đặt xe."""

import argparse
import json
import logging
import re
import sqlite3
import sys
import traceback
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import quote, quote_plus
from uuid import UUID, uuid4


from .paths import DATA


LOG = logging.getLogger(__name__)
SEGMENT_BYTES = 10 * 1024 * 1024
SEGMENT_NAME = re.compile(r"conversation(?:\.(\d{4,}))?\.jsonl")
URL_QUERY = re.compile(r"(https?://[^\s'\"?]+)\?[^\s'\"]+")
JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
STOP = object()


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def open_run_directory(data: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = data / "logs" / f"{stamp}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    return directory


def conversation_files(directory):
    files = []
    for path in directory.glob("conversation*.jsonl"):
        match = SEGMENT_NAME.fullmatch(path.name)
        if match and path.is_file():
            files.append((int(match[1] or 1), path))
    return sorted(files)


def secret_values(secrets):
    variants = {variant for secret in secrets if secret
                for variant in (secret, quote(secret, safe=""), quote_plus(secret))}
    return tuple(sorted(variants, key=len, reverse=True))


def redact(text, secrets):
    for secret in secrets:
        text = text.replace(secret, "[redacted]")
    return text


class ConversationLog:
    def __init__(self, directory: Path, secrets=(), *, debug_trace=False, queue_size=1024, segment_bytes=SEGMENT_BYTES):
        self.directory = directory
        self.debug_trace = debug_trace
        self.path = directory / "conversation.jsonl"
        self.secrets = secret_values(secrets)
        self.encoded_secrets = tuple(json.dumps(secret, ensure_ascii=False)[1:-1] for secret in self.secrets)
        self.segment_bytes = segment_bytes
        self.segment, self.output_path = max(conversation_files(directory), default=(1, self.path))
        self.queue = Queue(maxsize=queue_size)
        self.state_lock = Lock()
        self.control_lock = Lock()
        self.closed = False
        self.dropped = 0
        self.lost = 0
        self.write_failed = False
        self.writer = Thread(target=self.write_loop, name="booking-conversation-log", daemon=True)
        self.writer.start()

    def entry(self, event, fields):
        return {**fields, "schema_version": 4, "monotonic_s": monotonic(), "run_id": self.directory.name,
                "timestamp": utc_timestamp(), "event": event}

    def record(self, event, **fields):
        if not self.debug_trace:
            if event in {"debug_http", "debug_qwen", "vad_window"}:
                return
            fields.pop("raw_response", None)
            fields.pop("candidates", None)
        entry = self.entry(event, fields)
        with self.state_lock:
            if not self.closed:
                try:
                    self.queue.put_nowait(entry)
                except Full:
                    self.dropped += 1

    def record_exception(self, event, exc, **fields):
        trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        if not self.debug_trace:
            trace = "".join(traceback.format_tb(exc.__traceback__)) + type(exc).__name__
        self.record(event, **fields, exception_type=type(exc).__name__,
                    traceback=URL_QUERY.sub(r"\1?[redacted]", trace))

    def flush(self):
        with self.control_lock:
            if not self.closed:
                written = Event()
                self.queue.put(written)
                written.wait()

    def close(self):
        with self.control_lock:
            with self.state_lock:
                if self.closed:
                    return
                self.closed = True
            self.queue.put(STOP)
            self.writer.join()

    def write_loop(self):
        while True:
            item = self.queue.get()
            deadline = monotonic() + 0.25
            batch = []
            while isinstance(item, dict):
                batch.append(item)
                if len(batch) == 64 or monotonic() >= deadline:
                    item = None
                    break
                try:
                    item = self.queue.get(timeout=max(0, deadline - monotonic()))
                except Empty:
                    item = None
                    break
            self.write_batch(batch)
            if item is STOP:
                if self.lost:
                    LOG.warning("booking_conversation_log_lost events=%d", self.lost)
                return
            if isinstance(item, Event):
                item.set()

    def encode(self, entry):
        line = json.dumps(entry, ensure_ascii=False, default=str, allow_nan=False)
        if any(secret in line for secret in self.encoded_secrets):
            # Redact only JSON strings so short secrets cannot break literals such as false.
            def redact_token(token):
                value = json.loads(token[0])
                clean = redact(value, self.secrets)
                return token[0] if clean == value else json.dumps(clean, ensure_ascii=False)

            line = JSON_STRING.sub(redact_token, line)
        return line.encode("utf-8") + b"\n"

    def write_batch(self, batch):
        with self.state_lock:
            self.lost += self.dropped
            self.dropped = 0
        lines = []
        for entry in batch:
            try:
                lines.append(self.encode(entry))
            except Exception:
                self.lost += 1
        lost = self.lost
        if lost:
            lines.append(self.encode(self.entry("journal_gap", {"missing_events": lost})))
        if not lines:
            return
        try:
            self.append(lines)
        except OSError as exc:
            self.lost += len(lines) - bool(lost)
            if not self.write_failed:
                LOG.warning("booking_conversation_log_failed %s", type(exc).__name__)
            self.write_failed = True
        else:
            self.lost = 0
            self.write_failed = False

    def append(self, lines):
        try:
            size = self.output_path.stat().st_size
        except FileNotFoundError:
            size = 0
        block = []
        for line in lines:
            if size and size + len(line) > self.segment_bytes:
                if block:
                    self.write_lines(block)
                self.segment += 1
                self.output_path = self.directory / f"conversation.{self.segment:04d}.jsonl"
                size = 0
                block = []
            block.append(line)
            size += len(line)
        self.write_lines(block)

    def write_lines(self, lines):
        with self.output_path.open("ab") as output:
            output.writelines(lines)


class SecretFormatter(logging.Formatter):
    def __init__(self, secrets, **kwargs):
        super().__init__(**kwargs)
        self.secrets = secret_values(secrets)

    def format(self, record):
        return redact(super().format(record), self.secrets)


SAFE_FIELDS = frozenset("""
    received_at send_ms rms_dbfs previous_revision previous_status span_id request_id component queue_ms inference_ms preprocess_ms
    postprocess_ms prompt_ms predicted_ms prompt_n predicted_n cache_n predicted_per_second request_ms
    audio_ms rtf work_ms reason_code source stage frame_count mic_lost_pct clipped_pct silent_pct rms_dbfs
    monotonic_s graph_version branch next_step corpus_version playback_kind voice_id sample_offset
    schema_version run_id timestamp event draft_id connection_id action_id lookup_id playback_id
    before_revision after_revision revision summary_revision confirmed_revision focus map_focus status
    from_status to_status before_status after_status slot_status role kind generation issue
    elapsed_ms ttft_ms first_token_ms qwen_ms lookup_ms tts_ms duration_ms distance_m http_status
    started_at stopped_at asr_at timing_source disposition applied interrupted speaking close_code progress
    error_code error_type code exception_type missing_events phase provider attempts count
    port qwen_port pid type intent candidate_id choice seats vehicle_seats operation field area
    created_at_utc updated_at_utc sample_rate route_status map_command command state_revision
    output_latency_ms audio_started_at speech_ended_at end_to_audio_ms
    quality pickup_quality dropoff_quality relation purpose choice_purpose area_requested refreshed
    clarification_count vehicle_clarifications question_id question_kind failure_count
    cancelled_at_utc frames dropped queue_size peak last_frame_age_ms
""".split())
ID_FIELDS = frozenset({"draft_id", "connection_id", "action_id", "candidate_id"})
RUN_EVENTS = frozenset({"journal_gap", "backend_start", "backend_stop", "backend_components",
                        "backend_ready", "component_status", "backend_start_failed",
                        "booking_sqlite_start_failed", "booking_qwen_not_ready", "booking_voice_boot_failed"})


def public_fields(value):
    result = {}
    for key, field in value.items():
        if key not in SAFE_FIELDS or not isinstance(field, (int, float, str, bool, type(None))):
            continue
        if key in ID_FIELDS and field is not None:
            try:
                UUID(str(field))
            except ValueError:
                continue
        result[key] = field
    return result


def public_state(state):
    result = public_fields(state)
    for slot in ("pickup", "dropoff", "receipt", "route", "pending_lookup", "landmark", "candidate", "pending_question", "proposal"):
        detail = state.get(slot)
        if isinstance(detail, dict):
            result[slot] = public_state(detail)
        elif detail is None and slot in state:
            result[slot] = None
    return result


def public_event(entry):
    result = public_fields(entry)
    for name in ("message", "action", "interpretation", "state", "route"):
        detail = entry.get(name)
        if isinstance(detail, dict):
            result[name] = public_state(detail)
            if isinstance(detail.get("state"), dict):
                result[name]["state"] = public_state(detail["state"])
            if name == "interpretation" and isinstance(detail.get("changes"), list):
                result[name]["changes"] = [public_fields(change) for change in detail["changes"]
                                           if isinstance(change, dict)]
    if isinstance(entry.get("rejected_fields"), list):
        result["rejected_fields"] = [field for field in entry["rejected_fields"]
                                     if field in ("pickup", "dropoff", "vehicle")]
    return result


def read_snapshot(data, draft_id, include_content, warnings):
    path = data / "booking.sqlite3"
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM drafts WHERE draft_id = ?", (draft_id,)).fetchone()
            booking = db.execute("SELECT * FROM bookings WHERE draft_id = ?", (draft_id,)).fetchone()
            count = db.execute("SELECT COUNT(*) FROM processed_actions WHERE draft_id = ?", (draft_id,)).fetchone()[0]
            has_routes = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'booking_routes'").fetchone()
            route = db.execute("SELECT status, action_id, result_json FROM booking_routes WHERE draft_id = ?",
                               (draft_id,)).fetchone() if has_routes else None
    except sqlite3.Error as exc:
        warnings.append({"code": "database_unavailable", "exception_type": type(exc).__name__})
        return None
    if row is None:
        return None
    draft = dict(row)
    try:
        state = json.loads(draft.pop("state_json"))
    except (ValueError, RecursionError):
        warnings.append({"code": "draft_state_unreadable"})
        state = None
    if state is not None and not isinstance(state, dict):
        warnings.append({"code": "draft_state_unreadable"})
        state = None
    if not include_content:
        draft = public_fields(draft)
    draft["state"] = state if include_content or state is None else public_state(state)
    receipt = dict(booking) if booking else None
    if not include_content and receipt:
        receipt = public_state(receipt)
    saved_route = None
    if route:
        saved_route = {"status": route["status"], "action_id": route["action_id"]}
        if route["result_json"]:
            try:
                result = json.loads(route["result_json"])
                if isinstance(result, dict):
                    saved_route = {**result, **saved_route}
                else:
                    warnings.append({"code": "route_state_unreadable"})
            except (ValueError, RecursionError):
                warnings.append({"code": "route_state_unreadable"})
        if not include_content:
            saved_route = public_state(saved_route)
    return {"draft": draft, "receipt": receipt, "route": saved_route, "processed_action_count": count}


def read_conversation(path, run_id, draft_id):
    entries = []
    issues = 0
    try:
        with path.open("rb") as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                    if not isinstance(entry, dict):
                        raise ValueError
                except (ValueError, UnicodeError, RecursionError):
                    issues += 1
                    continue
                event = entry.get("event")
                if entry.get("draft_id") == draft_id or isinstance(event, str) and event in RUN_EVENTS:
                    entries.append({"schema_version": 1, **entry, "run_id": run_id})
    except OSError:
        issues += 1
    return entries, issues


def event_timestamp(entry):
    try:
        return datetime.fromisoformat(entry.get("timestamp")).timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return float("inf")


def export_draft(data: Path, draft_id: str, *, include_content=False):
    warnings = []
    snapshot = read_snapshot(data, draft_id, include_content, warnings)
    timeline = []
    runs = []
    logs = data / "logs"
    for directory in sorted(path for path in logs.glob("*") if path.is_dir()):
        files = conversation_files(directory)
        events = []
        for _, path in files:
            entries, issues = read_conversation(path, directory.name, draft_id)
            events.extend(entries)
            if issues:
                warnings.append({"code": "journal_entries_unreadable", "path": path.relative_to(data).as_posix(),
                                 "count": issues})
        if not any(entry.get("draft_id") == draft_id for entry in events):
            continue
        artifacts = [path.relative_to(data).as_posix() for _, path in files]
        artifacts.extend((directory / name).relative_to(data).as_posix()
                         for name in ("launcher.log", "backend.log", "qwen.log", "resources.jsonl", "system_info.json",
                                      "performance.jsonl", "errors.jsonl", "session_summary.json", "reports/report.html") if (directory / name).is_file())
        runs.append({"run_id": directory.name, "files": artifacts})
        timeline.extend(events if include_content else map(public_event, events))
    timeline.sort(key=event_timestamp)
    if not timeline:
        warnings.append({"code": "no_conversation_for_draft"})
    if not snapshot:
        warnings.append({"code": "draft_snapshot_unavailable"})
    return {"export_version": 1, "draft_id": draft_id, "content_included": include_content,
            "snapshot": snapshot, "runs": runs, "timeline": timeline, "warnings": warnings}


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Xuất trạng thái và nhật ký của một bản nháp")
    export.add_argument("--draft-id", required=True, type=UUID)
    export.add_argument("--data-dir", type=Path, default=DATA)
    export.add_argument("--output", type=Path, help="Tệp JSON mới để lưu gói chẩn đoán")
    export.add_argument("--include-content", action="store_true", help="Thêm transcript và dữ liệu địa điểm")
    for name, help_text in (("report", "Tạo lại báo cáo"), ("replay", "Chạy lại trong SQLite tạm, không gọi mạng")):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--data-dir", type=Path, default=DATA)
        target = cmd.add_mutually_exclusive_group(required=True)
        target.add_argument("--latest", action="store_true")
        target.add_argument("--run-dir", type=Path)
        if name == "report":
            cmd.add_argument("--public", action="store_true", help="Tạo bản riêng ẩn hội thoại")
        else:
            cmd.add_argument("--audio", action="store_true", help="Giải mã lại WAV đầu vào bằng Zipformer")
            cmd.add_argument("--draft-id", type=UUID)
    diff = commands.add_parser("compare", help="So sánh hai thư mục phiên")
    diff.add_argument("first", type=Path)
    diff.add_argument("second", type=Path)
    args = parser.parse_args()
    try:
        if args.command != "export":
            from .report import build, compare
            if args.command == "compare":
                if not all(p.is_dir() for p in (args.first, args.second)):
                    raise ValueError("Không tìm thấy thư mục phiên")
                print(compare(args.first, args.second))
                return
            folder = args.run_dir
            if args.latest:
                folder = max((p for p in (args.data_dir/"logs").glob("*") if p.is_dir()), default=None)
            if not folder or not folder.is_dir():
                raise ValueError("Không tìm thấy phiên")
            if args.command == "report":
                print(build(folder, include_content=not args.public))
            else:
                import asyncio
                from .replay import replay
                print(asyncio.run(replay(folder, args.audio, str(args.draft_id) if args.draft_id else None)))
            return
        bundle = export_draft(args.data_dir, str(args.draft_id), include_content=args.include_content)
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as output:
                json.dump(bundle, output, ensure_ascii=False, indent=2)
                output.write("\n")
        else:
            json.dump(bundle, sys.stdout, indent=2)
            sys.stdout.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Không xuất được gói chẩn đoán: {exc}\n")


if __name__ == "__main__":
    main()
