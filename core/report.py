"""Tổng hợp cục bộ từ nhật ký gốc, có thể chạy lại sau khi ứng dụng bị ngắt."""
import csv
import json
import logging
import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime
from html import escape
from statistics import mean
from pathlib import Path

from .diagnostics import conversation_files, event_timestamp

LOG = logging.getLogger(__name__)
NAMES = {"qwen": "Qwen", "asr": "Zipformer", "vad": "Silero VAD", "tts": "Kokoro",
         "graph": "LangGraph", "sqlite": "SQLite", "vietmap": "VietMap", "rag": "RAG",
         "rules": "Luật", "booking": "Đặt xe", "websocket": "WebSocket", "browser": "Trình duyệt",
         "voice": "Hội thoại", "mic": "Micro", "backend": "Backend", "journal": "Nhật ký"}
GUIDE = {
    "qwen": "Kiểm tra qwen.log, thời gian chờ, số token và bộ nhớ GPU ở cùng thời điểm.",
    "asr": "Đối chiếu tín hiệu mic, đoạn ASR đầu vào và bản chép lời gốc.",
    "tts": "Kiểm tra số âm vị, thời gian ONNX và mốc PCM đầu tiên.",
    "mic": "Kiểm tra quyền mic, mức tín hiệu và số khung bị mất.",
    "sqlite": "Kiểm tra khóa ghi, mã SQLite và dung lượng đĩa.",
    "vietmap": "Kiểm tra loại yêu cầu, kết nối, mã HTTP và hạn mức dịch vụ.",
    "rag": "Đối chiếu điểm BM25, mã bằng chứng và câu trả lời đã kiểm chứng.",
    "websocket": "Kiểm tra kết nối, hàng đợi và thời điểm trình duyệt xác nhận.",
    "journal": "Dữ liệu có thể thiếu. Kiểm tra dung lượng đĩa và backend.log.",
    "rules": "Đối chiếu thông tin đã nhận với phiên bản và câu hỏi hiện tại.",
    "launcher": "Kiểm tra launcher.log, backend.log và qwen.log.",
}
CAUSES = {
    "ReadTimeout":"Hết thời gian chờ dữ liệu trả về.",
    "ConnectTimeout":"Hết thời gian thiết lập kết nối.",
    "ConnectError":"Không kết nối được với dịch vụ.",
    "EmptyResponse":"Máy chủ kết thúc luồng mà chưa trả nội dung.",
    "SQLITE_BUSY":"SQLite không lấy được khóa trong thời hạn cho phép.",
    "stale_summary":"Bản tóm tắt đã thay đổi hoặc chưa sẵn sàng để xác nhận.",
    "stale_turn":"Lượt nói mới đã thay thế lượt cũ.",
    "stale_question":"Câu hỏi hoặc địa điểm đã thay đổi.",
    "duplicate_action":"Hệ thống đã xử lý mã thao tác này.",
    "browser_dropped":"Trình duyệt đã bỏ khung do hàng đợi gửi quá lớn.",
    "dropped_frames":"Hàng đợi micro đầy, một số khung đã bị bỏ.",
    "journal_gap":"Một số bản ghi bị mất khi ghi nhật ký.",
    "loop_lag":"Vòng lặp backend trễ hơn 150 ms.",
    "missing_key":"Thiếu khóa VietMap.",
    "clipping":"Trên 1% mẫu âm thanh chạm ngưỡng biên độ.",
    "user_mark":"Người dùng yêu cầu xem lại lượt này.",
    "invalid_response":"Phản hồi không đúng cấu trúc yêu cầu.",
    "invalid_evidence":"Bằng chứng hoặc nội dung trả lời không hợp lệ.",
    "playback_interrupted":"Lời đáp bị ngắt trước khi phát xong.",
    "mic_permission_denied":"Trình duyệt từ chối quyền dùng mic.",
    "queue_over_500ms":"Thời gian chờ vượt 500 ms.",
    "asr_timeout":"Hết thời gian đợi bản chép lời.",
}
HTTP_CAUSES = {401:"Dịch vụ từ chối xác thực.", 403:"Dịch vụ từ chối quyền truy cập.",
               429:"Dịch vụ giới hạn số yêu cầu.", 503:"Dịch vụ tạm thời chưa sẵn sàng."}
ERROR_EVENTS = {
    "booking_voice_boot_failed":"voice", "booking_voice_start_failed":"voice", "booking_sqlite_start_failed":"sqlite",
    "booking_qwen_not_ready":"qwen", "booking_request_failed":"backend", "storage_failed":"sqlite",
    "lookup_exception":"vietmap", "asr_timeout":"asr", "recording_failed":"journal", "journal_gap":"journal",
    "websocket_failed":"websocket", "websocket_backlog":"websocket", "voice_session_error":"voice",
    "playback_timeout":"browser", "launcher_failed":"launcher", "backend_start_failed":"backend",
}
NUMBERS = ("elapsed_ms", "queue_ms", "inference_ms", "preprocess_ms", "postprocess_ms", "request_ms",
           "prompt_ms", "predicted_ms", "ttft_ms", "work_ms", "rtf", "audio_ms", "g2p_ms",
           "normalize_ms", "predicted_per_second")
IDS = ("timestamp", "run_id", "draft_id", "connection_id", "voice_id", "action_id", "playback_id",
       "span_id", "request_id", "lookup_id", "component", "operation", "status")


def numeric(n):
    return type(n) in (float, int) and math.isfinite(n)


def lines(path, warnings):
    try:
        with path.open("rb") as src:
            for i, line in enumerate(src, 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not isinstance(row.get("timestamp"), str):
                        raise ValueError
                    yield row
                except (ValueError, RecursionError):
                    warnings.append(f"{path.name} • dòng {i} không đọc được")
    except OSError:
        warnings.append(f"Thiếu hoặc không mở được {path.name}")


def read_run(folder, warnings):
    result = []
    previous = 0
    for n, path in conversation_files(folder):
        if n != previous+1:
            warnings.append(f"Thiếu đoạn nhật ký trước {path.name}")
        previous = n
        result.extend(e for e in lines(path, warnings) if isinstance(e.get("event"), str))
    if not previous:
        warnings.append("Thiếu conversation.jsonl")
    meta = folder / "launcher_events.jsonl"
    if meta.exists():
        result.extend(lines(meta, warnings))
    result.sort(key=event_timestamp)
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        for field in NUMBERS:
            if numeric(value := row.get(field)):
                groups[(row["component"], row["operation"], field)].append(value)
    result = []
    for (component, operation, field), values in sorted(groups.items()):
        values.sort()
        n = len(values)
        result.append(dict(component=component, operation=operation, field=field, count=n,
                           mean=round(mean(values), 5), min=values[0], max=values[-1],
                           **{f"p{p}": values[math.ceil(n*p/100)-1] for p in (50, 95, 99)}))
    return result


def analyze(events, resources, warnings):
    issues, metrics, turns, plays, starts = [], [], {}, {}, {}
    times = [event_timestamp(r) for r in resources]
    lost = Counter()
    seen = set()
    pending = {}
    spoken = set()
    last_action = {}
    last_states = {}
    recovered = {(e.get("draft_id"),e.get("action_id")) for e in events
                 if e["event"]=="parser_retry" and e.get("status")=="recovered"}
    for e in events:
        event = e["event"]
        msg = e.get("message") if isinstance(e.get("message"), dict) else {}
        play = (e.get("connection_id"), e.get("playback_id"))
        aid = e.get("action_id") or msg.get("action_id")
        if event == "assistant_transcript":
            plays[play] = aid, e.get("progress"), e.get("monotonic_s")
        if event == "action_received":
            last_action[e.get("connection_id")] = aid
        if event == "server_message" and msg.get("type") == "state" and not aid and (msg.get("state") or {}).get("message"):
            aid = last_action.get(e.get("connection_id"))
        if not aid and play[1] is not None and play in plays:
            aid = plays[play][0]
        key = (e.get("draft_id"), aid)
        turn = None
        if aid:
            turn = turns.setdefault(key, dict(turn=len(turns)+1, timestamp=e["timestamp"], draft_id=key[0],
                                              action_id=aid, marked=False, user="", assistant=""))
            if event == "action_received":
                action = e.get("action", {})
                turn.update(kind=action.get("type"), user=action.get("text") or turn["user"])
            elif event == "asr_transcript":
                turn.update(transcript=e.get("text"), disposition=e.get("disposition"),
                            user=e.get("submitted_text") or e.get("text"))
            elif event == "assistant_transcript":
                if key not in spoken:
                    turn["assistant"] = ""
                    spoken.add(key)
                turn["assistant"] += (" " if turn["assistant"] else "") + str(e.get("text") or "")
            elif event == "server_message" and not turn["assistant"]:
                state = msg.get("state") or {}
                if msg.get("type") == "error":
                    turn["assistant"] = str(msg.get("message") or "")
                turn["assistant"] = turn["assistant"] or " ".join(str(state[f]) for f in ("message","question") if state.get(f))
            elif event == "user_mark":
                turn["marked"] = True
            elif event == "lookup_finished":
                turn["lookup_" + str(e.get("role"))] = e.get("slot_status")
                turn["lookup_decisions"] = ", ".join(e.get("decisions") or [])
            elif event == "rag_result":
                turn["rag_status"] = e.get("status")
                turn["evidence_ids"] = ", ".join(e.get("evidence_ids") or [])
            elif event == "graph_branch":
                turn["branch"] = e.get("branch")
            elif event == "language_result":
                turn["intent"] = (e.get("interpretation") or {}).get("intent")
            elif event == "graph_finished":
                turn.update(next_step=e.get("next_step"), status=e.get("status"))
            elif event == "state_touched":
                turn.update(before=e.get("previous_status"), after=e.get("status"),
                            revision=e.get("revision"), previous_revision=e.get("previous_revision"))
            if event == "speech_stopped":
                starts[key] = e
            if event in ("first_pcm_sent", "browser_playback_started", "tts_first_pcm") and play in plays:
                _, progress, tts_start = plays[play]
                start = starts.get(key, {})
                stop, stamp = start.get("monotonic_s"), e.get("monotonic_s")
                if event == "tts_first_pcm" and numeric(tts_start) and numeric(stamp):
                    turn.setdefault("tts_first_ms", round((stamp-tts_start)*1000, 2))
                if event == "first_pcm_sent" and numeric(stop) and numeric(stamp):
                    turn.setdefault("progress_ms" if progress else "end_to_pcm_ms", round((stamp-stop)*1000, 2))
                if event == "browser_playback_started" and not progress:
                    end, output = start.get("stopped_at"), e.get("started_at")
                    if numeric(output) and numeric(end) and output >= end:
                        turn.setdefault("end_to_audio_ms", round((output-end)*1000, 2))
                        turn.setdefault("timing_source", e.get("timing_source"))
                    if numeric(output) and numeric(e.get("received_at")) and output >= e["received_at"]:
                        turn.setdefault("browser_buffer_ms", round((output-e["received_at"])*1000, 2))
        if event == "rag_result" and turn and e.get("answer"):
            turn["assistant"] = e["answer"]
        if event == "backend_components":
            last_states.update(e.get("states") or {})
        if event in ("qwen_started", "lookup_started", "graph_started", "route_started"):
            pending[(key, event.split("_")[0], e.get("request_id") or e.get("lookup_id"))] = e
        if event.endswith("_finished"):
            pending.pop((key, event.split("_")[0], e.get("request_id") or e.get("lookup_id")), None)
        if event in ("action_rejected", "booking_request_failed"):
            pending.pop((key, "graph", None), None)
        status = e.get("status")
        component = e.get("component") or ERROR_EVENTS.get(event)
        if event in {"component_timing","qwen_finished"}:
            row = {k:v for k,v in e.items() if k in IDS + NUMBERS + ("http_status","error_type","error_code",
                        "frames","dropped","prompt_n","predicted_n","cache_n","frame_count","phonemes","max_ms","prompt_per_second")}
            row.update(component=component or "qwen", action_id=aid, operation=e.get("operation") or "unknown",
                       status=status or "unknown", turn=turn["turn"] if turn else None)
            metrics.append(row)
            if turn and numeric(e.get("inference_ms")) and status == "ok":
                name = component+"_ms"
                turn[name] = round(turn.get(name, 0)+e["inference_ms"], 4)
        elif event == "app_health":
            metrics.append(dict(timestamp=e["timestamp"], component="backend", operation="loop_lag",
                                status="ok", elapsed_ms=e.get("loop_lag_ms"), connections=e.get("connections"),
                                outbox=e.get("outbox"), pending_actions=e.get("pending_actions"), queue_size=e.get("queue_size")))
        level = None
        code = e.get("network_error") or e.get("error_code") or e.get("reason_code") or e.get("error_type") or e.get("exception_type") or event
        if event in ERROR_EVENTS or (event in ("qwen_finished", "component_timing") and status == "error"):
            level = "ERROR"
        elif event == "user_mark":
            level, component = "MARK", "voice"
        elif event == "action_rejected" or (event == "server_message" and msg.get("type")=="error"):
            code = msg.get("code") or code
            component, level = "rules", "INFO"
            if code in ("storage_error", "internal_error", "busy", "loading"):
                component, level = "backend", "WARNING"
        elif event == "parser_retry":
            component, level, code = "rules", "RECOVERED" if status=="recovered" else "WARNING", e.get("issue")
        elif event == "rag_result" and status in ("invalid_evidence","invalid_response"):
            component, level, code = "rag", "WARNING", status
        elif event == "browser_diagnostic":
            code = e.get("code", event)
            component = "mic" if code.startswith("mic") else "browser"
            level = "INFO" if code in {"playback_interrupted","websocket_reconnected"} else "WARNING"
        elif event in ("playback_interrupted","duplicate_action","probe_unavailable"):
            component, level = component or "voice", "WARNING" if event=="probe_unavailable" else "INFO"
        elif event == "asr_transcript" and e.get("disposition") != "submitted":
            component, level, code = "asr", "INFO", e.get("disposition")
        elif event == "component_timing" and component == "mic" and e.get("dropped",0):
            component, level, code = "mic", "WARNING", "browser_dropped"
        elif event == "mic_health":
            voice = e.get("voice_id")
            if e.get("dropped",0) > lost[voice]:
                component, level, code = "mic", "WARNING", "dropped_frames"
                lost[voice] = e["dropped"]
            elif e.get("clipped_pct",0)>1:
                component, level, code = "mic", "WARNING", "clipping"
        elif event == "app_health" and e.get("loop_lag_ms",0)>150:
            component, level, code = "backend", "WARNING", "loop_lag"
        elif event == "connection_closed" and e.get("close_code") not in (1000, 1001, None):
            component, level, code = "websocket", "WARNING", str(e["close_code"])
        elif event in ("lookup_finished", "route_finished") and (e.get("error") or status=="error"):
            component, level = "vietmap", "WARNING"
        elif event == "component_timing" and e.get("queue_ms",0)>500:
            level, code = "WARNING", "queue_over_500ms"
        if not level:
            continue
        if level=="ERROR" and component=="rules" and key in recovered:
            continue
        http = e.get("http_status")
        signature = (key, component, code, http, e.get("voice_id"), e.get("request_id"))
        if signature in seen and event not in ("user_mark","app_health"):
            continue
        seen.add(signature)
        if level=="ERROR" and event=="component_timing" and component in ("booking","graph","sqlite","vietmap"):
            if any(item.get("action_id")==aid and item["level"]=="ERROR" and
                   item["component"] in {component, "sqlite", "vietmap", "rules"} for item in issues[-5:]):
                continue
        item = dict(timestamp=e["timestamp"], level=level, component=component or "backend", code=code,
                    operation=e.get("operation"), draft_id=key[0], action_id=aid, request_id=e.get("request_id"),
                    turn=turn["turn"] if turn else None, http_status=http, elapsed_ms=e.get("elapsed_ms"),
                    evidence=event, hint=GUIDE.get(component,"Đối chiếu các sự kiện cùng lượt trong nhật ký."))
        item["cause"] = CAUSES.get(code) or HTTP_CAUSES.get(http) or str(code)
        if level=="INFO":
            item["hint"] = "Sự kiện nghiệp vụ hoặc thay đổi lượt. Kiểm tra nếu ngoài dự kiến."
        if times:
            stamp = event_timestamp(e)
            idx = bisect_left(times, stamp)
            j = min((max(0,idx-1), min(len(times)-1,idx)), key=lambda k:abs(times[k]-stamp))
            if abs(times[j]-stamp)<=1.5:
                item.update({f:resources[j].get(f) for f in ("cpu_pct","ram_pct","gpu_pct","vram_used_mib")})
                item["sample_offset_ms"] = round((times[j]-stamp)*1000)
        issues.append(item)
    for (_, component, _), start in pending.items():
        warnings.append(f"Thiếu mốc kết thúc {component} • {start.get('action_id') or '—'}")
    for turn in turns.values():
        for name in ("end_to_pcm_ms","end_to_audio_ms","tts_first_ms","browser_buffer_ms"):
            if name in turn:
                metrics.append(dict(component="voice", operation=name[:-3], status="ok", elapsed_ms=turn[name],
                                    action_id=turn["action_id"], turn=turn["turn"], timestamp=turn["timestamp"]))
    return list(turns.values()), metrics, issues, last_states


def output_json(path, data, *, stream=False):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf8") as f:
        if stream:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
        else:
            json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def output_csv(path, rows, columns):
    fields = list(dict.fromkeys([*columns, *(k for r in rows for k in r)]))
    def clean(value):
        if isinstance(value, (dict,list)):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value,str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        for row in rows:
            out.writerow({k: clean(v) for k,v in row.items()})


def h(value):
    if value is None or value=="":
        return "—"
    return escape(str(round(value, 3) if isinstance(value, float) else value))


def stamp(row):
    try:
        return datetime.fromisoformat(row["timestamp"]).astimezone().strftime("%H:%M:%S.%f")[:-3]
    except (TypeError, ValueError, KeyError):
        return "—"


def table(titles, rows):
    parts = ["<div class=scroll><table><thead><tr>"+"".join(f"<th>{h(k)}</th>" for k in titles.split("|"))+
             "</tr></thead><tbody>"]
    for row in rows:
        parts.append("<tr>"+"".join(f"<td>{h(v)}</td>" for v in row)+"</tr>")
    if len(parts)==1:
        parts.append('<tr><td colspan="20">Không có dữ liệu.</td></tr>')
    return "".join(parts)+"</tbody></table></div>"


def chart(resources, field, title, unit, limit):
    values = [r[field] for r in resources if numeric(r.get(field))]
    if not values:
        return f"<div><b>{title}</b><p>Thiếu dữ liệu</p></div>"
    high = max(1, limit or max(values))
    begin = event_timestamp(resources[0])
    length = max(1, event_timestamp(resources[-1])-begin)
    points = []
    last = None
    for r in resources:
        t = event_timestamp(r)-begin
        if not numeric(value := r.get(field)) or not numeric(t):
            last = None
            continue
        x = round(4+472*t/length, 2)
        y = round(115-108*value/high, 2)
        if last and t-last[0] <= 2.2:
            points.append(f'<path d="M{last[1]} {last[2]}L{x} {y}" stroke="#097d72" stroke-width="2"/>')
        points.append(f'<circle cx="{x}" cy="{y}" r="2" fill="#097d72"><title>{stamp(r)} • {h(value)} {unit}</title></circle>')
        last = (t,x,y)
    return (f"<div><b>{title}</b> · cao nhất {h(max(values))} {unit} · TB {mean(values):.1f} {unit}"
            '<svg viewBox="0 0 480 120" width="100%"><path d="M0 7H480 M0 61H480 M0 115H480" stroke="#d4e3e8"/>'
            + "".join(points)+f"</svg><small>{stamp(resources[0])} — {stamp(resources[-1])} · thang 0–{h(high)} {unit}</small></div>")


PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';media-src 'self' file:">
<title>Chẩn đoán trợ lý đặt xe</title><style>
body{font:15px/1.55 'Segoe UI',sans-serif;color:#19344b;background:#f4f7f9;margin:0}
main{max-width:1250px;margin:auto;padding:24px 4% 72px}h1{font-size:32px;margin:4px 0}
h2{margin:30px 0 12px;font-size:22px}header{border-top:5px solid #0a8077;background:#133450;color:white;padding:24px}
p{color:#435c70}small{color:#587184}a,summary{color:#076862;cursor:pointer;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,435px),1fr));gap:15px}
.grid>div,article,details,.scroll{background:white;border:1px solid #dfe7ec;border-radius:9px;padding:15px}
article,details{margin:10px 0}.scroll{overflow:auto;max-height:570px;padding:0}
table{width:100%;border-collapse:collapse;text-align:left;font-size:14px}th,td{padding:9px 12px;vertical-align:top;border-bottom:1px solid #eef2f6}
th{background:#e5eef4;position:sticky;top:0;white-space:nowrap}td{overflow-wrap:anywhere;min-width:39px}
td:first-child{white-space:nowrap}tr:hover{background:#f4faf9}.warn{background:#fff4da;padding:12px;color:#854914}
meter{width:55%;accent-color:#07877a}audio{max-width:100%;height:34px}summary{margin:4px}
@media print{.scroll{max-height:none;overflow:visible}article{break-inside:avoid}body{font-size:10pt}}
</style><main>"""


def render(folder, summary, turns, metrics, issues, resources, events, include_content):
    levels = summary["levels"]
    parts = [PAGE, f'<header>TRỢ LÝ ĐẶT XE　 /　 {h(folder.name)}<h1>Chẩn đoán phiên hội thoại</h1>'
             f'{len(turns)} lượt　 ·　 {levels.get("ERROR",0)} lỗi　 ·　 {levels.get("WARNING",0)} cảnh báo　 ·　 '
             f'{levels.get("MARK",0)} đánh dấu　 ·　 {len(resources)} mẫu tài nguyên</header>']
    if include_content and (folder/"sample.txt").is_file():
        parts.append('<p class=warn>'+h((folder/"sample.txt").read_text(encoding="utf8"))+'</p>')
    parts.append("<p>"+("Bản cục bộ có nội dung hội thoại. " if include_content else "Bản đã ẩn nội dung hội thoại. ")+
                 "Giờ hiển thị theo máy tạo báo cáo. Mốc thời gian trong CSV dùng UTC.</p>")
    if summary["warnings"]:
        parts.append('<p class=warn>'+"<br>".join(h(v) for v in summary["warnings"][:30])+"</p>")
    parts.append("<p>Trạng thái khởi động · "+"　".join(f"{h(name)} {h(value)}" for name,value in summary["states"].items())+"</p>")
    parts.append("<h2>Sự cố và dấu mốc cần kiểm tra</h2><p>Số liệu máy gần nhất trong ±1,5 giây chỉ cung cấp bối cảnh. "
                 "INFO là sự kiện nghiệp vụ. RECOVERED là lần thử lại thành công.</p>")
    parts.append(table("Giờ|Lượt|Mức|Thành phần|Bằng chứng|Diễn giải|CPU %|GPU %|VRAM MiB|Gợi ý kiểm tra",
                       ((stamp(i), i["turn"], i["level"], NAMES.get(i["component"],i["component"]),
                         " · ".join(str(v) for v in (i["operation"], i["code"], i.get("http_status")) if v),
                         i.get("cause"),i.get("cpu_pct"),i.get("gpu_pct"),i.get("vram_used_mib"),i["hint"]) for i in issues)))
    parts.append("<h2>Tài nguyên theo thời gian</h2><p>CPU và RAM toàn máy. GPU và VRAM toàn card. "
                 "Khoảng trống trên đường đo biểu thị thiếu mẫu.</p><section class=grid>")
    for field, title, unit, limit in [("cpu_pct","CPU","%",100),("ram_pct","RAM","%",100),
                                      ("gpu_pct","GPU","%",100),("vram_used_mib","VRAM","MiB",
                                      max((r.get("vram_total_mib") or 0 for r in resources),default=0))]:
        parts.append(chart(resources,field,title,unit,limit))
    parts.append("</section><h2>Thời gian theo lượt</h2><p>Các cột ASR, Qwen và TTS cộng thời gian suy luận của "
                 "các lần gọi thành công cùng lượt. PCM tính từ mốc dừng nói ở backend đến lần gửi âm thanh phản hồi "
                 "đầu tiên, bỏ qua câu báo chờ. Mốc phát do trình duyệt ước lượng.</p>")
    parts.append(table("Lượt|Giờ|Nhánh|ASR ms|Qwen ms|TTS ms|PCM ms|Phát ms|Trạng thái",
                ((t["turn"],stamp(t),t.get("branch"),t.get("asr_ms"),t.get("qwen_ms"),t.get("tts_ms"),
                  t.get("end_to_pcm_ms"),t.get("end_to_audio_ms"), t.get("after") or t.get("disposition")) for t in turns)))
    high = max((t.get(key,0) for t in turns for key in ("asr_ms","qwen_ms","tts_ms")),default=0) or 1
    related = defaultdict(list)
    audio = defaultdict(list)
    if include_content:
        for e in events:
            if e.get("component")=="asr" and e.get("audio_file"):
                filename = e["audio_file"]
                label = "ASR"
            elif e.get("event")=="assistant_transcript":
                filename = f"turn_{e.get('voice_id')}_{e.get('playback_id')}_output.wav"
                label = "TTS"
            else:
                continue
            if re.fullmatch(r"turn_[a-zA-Z0-9_-]+[.]wav",filename) and (folder/"audio"/filename).is_file():
                audio[e.get("action_id")].append((label,filename))
    for row in metrics:
        related[row.get("turn")].append(row)
    parts.append("<h2>Hội thoại và diễn biến trạng thái</h2>")
    for t in turns:
        parts.append(f'<article><b>Lượt {t["turn"]}　{stamp(t)} {"　★ Đánh dấu" if t["marked"] else ""}</b>'
                     f'　<small>{h(t["action_id"])}</small>')
        if include_content:
            parts.append(f'<p>Khách　{h(t.get("transcript") or t["user"])}<br>Trợ lý　{h(t["assistant"])}</p>')
            if t.get("transcript") and t["transcript"] != t["user"]:
                parts.append(f'<p>Sau chuẩn hóa　{h(t["user"])}</p>')
        parts.append(f'<p>{h(t.get("before"))} (v{h(t.get("previous_revision"))}) → {h(t.get("after"))} '
                     f'(v{h(t.get("revision"))})　·　{h(t.get("intent"))}　·　{h(t.get("next_step"))}</p>')
        for k,label in (("asr_ms","ASR"),("qwen_ms","Qwen"),("tts_ms","TTS")):
            if k in t:
                parts.append(f'<div>{label}　<meter min="0" max="{high}" value="{t[k]}"></meter>　{h(t[k])} ms</div>')
        if t.get("rag_status"):
            parts.append(f'<p>RAG　{h(t["rag_status"])}　·　Bằng chứng　{h(t.get("evidence_ids"))}</p>')
        if t.get("lookup_pickup") or t.get("lookup_dropoff"):
            parts.append(f'<p>Điểm đón　{h(t.get("lookup_pickup"))}　·　Điểm đến　{h(t.get("lookup_dropoff"))}'
                         f'　·　{h(t.get("lookup_decisions"))}</p>')
        for label, filename in audio[t["action_id"]]:
            parts.append(f'<p>{label}　<audio controls preload="none" src="../audio/{filename}"></audio></p>')
        parts.append("<details><summary>Chi tiết từng phép đo</summary>"+table(
            "Thành phần|Thao tác|Kết quả|Chờ ms|Tiền xử lý|Suy luận|Hậu xử lý|Tổng ms|RTF",
            ((NAMES.get(r["component"],r["component"]),r["operation"],r["status"],r.get("queue_ms"),
              r.get("preprocess_ms"),r.get("inference_ms"),r.get("postprocess_ms"),r.get("elapsed_ms"),r.get("rtf"))
             for r in related[t["turn"]]))+"</details></article>")
    parts.append("<h2>Thống kê hiệu năng</h2><p>Chỉ tính mẫu thành công. Phân vị lấy theo hạng gần nhất. "
                 "VAD dùng thời gian trung bình mỗi cửa sổ trong từng đợt. Các thao tác lồng nhau có thời gian trùng nhau. "
                 "RTF bằng thời gian xử lý chia thời lượng âm thanh. Dấu — biểu thị chưa đo được.</p>")
    parts.append(table("Thành phần|Thao tác|Đại lượng|N|TB|Min|Max|P50|P95|P99",
                       ((NAMES.get(r["component"],r["component"]), *(r[k] for k in
                         ("operation","field","count","mean","min","max","p50","p95","p99"))) for r in summary["statistics"])))
    parts.append("<p>Xuất dữ liệu　"+"　 ·　 ".join(f'<a href="{name}.csv">{label}</a>' for name,label in
                 (("metrics","Phép đo"),("turns","Hội thoại"),("resources","Tài nguyên"),("errors","Sự cố")))+"</p></main></html>")
    return "".join(parts)


def build(folder, *, include_content=True):
    folder = Path(folder)
    warnings = []
    events = read_run(folder, warnings)
    resources = sorted(lines(folder/"resources.jsonl",warnings), key=event_timestamp)
    if not resources:
        warnings.append("Chưa có mẫu tài nguyên.")
    if missing := sum(r.get("gpu_pct") is None for r in resources):
        warnings.append(f"Thiếu mức sử dụng GPU ở {missing}/{len(resources)} mẫu.")
    if not any(e.get("event")=="backend_stop" for e in events):
        warnings.append("Chưa thấy mốc dừng backend. Phiên có thể đang chạy hoặc đã bị ngắt.")
    turns, metrics, issues, states = analyze(events,resources,warnings)
    summary = dict(run_id=folder.name, turns=len(turns), samples=len(resources), states=states,
                   levels=dict(Counter(r["level"] for r in issues)), warnings=warnings,
                   statistics=summarize(metrics), peaks={k:max((r[k] for r in resources if numeric(r.get(k))),default=None)
                   for k in ("cpu_pct","ram_pct","gpu_pct","vram_used_mib","gpu_c","gpu_w")})
    dest = folder/("reports" if include_content else "reports_public")
    dest.mkdir(exist_ok=True)
    if include_content:
        output_json(folder/"performance.jsonl",metrics,stream=True)
        output_json(folder/"errors.jsonl",issues,stream=True)
        output_json(folder/"session_summary.json",summary)
    else:
        turns = [{k:v for k,v in t.items() if k not in {"user","assistant","transcript"}} for t in turns]
        output_json(dest/"session_summary.json",summary)
    output_csv(dest/"turns.csv",turns,["turn","timestamp","action_id"])
    output_csv(dest/"metrics.csv",metrics,["turn",*IDS,*NUMBERS])
    output_csv(dest/"errors.csv",issues,["turn","timestamp","level","component","code","hint"])
    output_csv(dest/"resources.csv",resources,["timestamp","cpu_pct","ram_pct","gpu_pct","vram_used_mib"])
    path = dest/"report.html"
    path.write_text(render(folder,summary,turns,metrics,issues,resources,events,include_content),encoding="utf8")
    return path


def finalize(folder):
    try:
        return build(folder)
    except Exception:
        LOG.exception("diagnostics_report_failed")
        return None


def compare(first,second):
    results = []
    for directory in (first,second):
        source = directory/"session_summary.json"
        if not source.exists():
            build(directory)
        rows = json.loads(source.read_text(encoding="utf8"))["statistics"]
        results.append({(r["component"],r["operation"],r["field"]):r for r in rows})
    old,new = results
    output = second/"reports"/"comparison.csv"
    output.parent.mkdir(exist_ok=True)
    records = []
    for key in sorted(old.keys() | new.keys()):
        a,b = old.get(key,{}), new.get(key,{})
        change = (round(100*(b["mean"]/a["mean"]-1),2) if a.get("mean") and b else None)
        records.append(dict(component=key[0],operation=key[1],field=key[2],first=first.name,second=second.name,
                            n_before=a.get("count"),n_after=b.get("count"),before=a.get("mean"),after=b.get("mean"),
                            change_pct=change,p95_before=a.get("p95"),p95_after=b.get("p95")))
    output_csv(output,records,["component","operation","field","change_pct"])
    return output
