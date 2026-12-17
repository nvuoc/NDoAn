"""Mở ứng dụng đặt xe trong cửa sổ Microsoft Edge trên Windows."""

import argparse
import json
import os
import signal
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener

from .diagnostics import open_run_directory
from .paths import DATA, ROOT


# Tham số Qwen dành cho RTX 3050 Laptop 4 GB.
def qwen_command(port):
    server = ROOT / "runtime" / "llamacpp" / "llama-server.exe"
    model = ROOT / "models" / "Qwen3.5-4B-Q4_K_M.gguf"
    for path in (server, model):
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy {path}")
    return [
        str(server), "--model", str(model),
        "--device", "CUDA0", "--split-mode", "none",
        "--gpu-layers", "all", "--fit", "off",
        "--override-tensor", "^token_embd[.]weight$=CUDA0",
        "--load-mode", "none", "--lazy-mode", "off",
        "--no-mmproj",
        "--ctx-size", "2048", "--parallel", "1",
        "--batch-size", "128", "--ubatch-size", "128",
        "--flash-attn", "on", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--cache-ram", "0",
        "--jinja", "--reasoning", "off", "--reasoning-budget", "0",
        "--warmup", "--sleep-idle-seconds", "-1",
        "--host", "127.0.0.1", "--port", str(port),
    ]


def find_edge():
    candidates = [shutil.which("msedge.exe")]
    for variable in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if base := os.environ.get(variable):
            candidates.append(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise RuntimeError("Không tìm thấy Microsoft Edge để mở cửa sổ đặt xe.")


def check_port(port, flag):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Không mở được cổng {port}. Bạn có thể đổi cổng bằng {flag}.") from exc


def wait_for_app(url, processes):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if any(process.poll() is not None for process in processes):
            raise RuntimeError("Qwen hoặc backend đã thoát khi khởi động.")
        try:
            try:
                response = opener.open(f"{url}/health", timeout=1)
            except HTTPError as exc:
                response = exc
            with response:
                health = json.load(response)
            if health["status"] == "ready":
                return True
            if health["status"] == "error":
                if health["text_ready"]:
                    return False
                failed = [component for component, status in health["components"].items() if status == "error"]
                raise RuntimeError("Khởi động lỗi ở " + ", ".join(failed) + ".")
        except (URLError, TimeoutError, ValueError, KeyError):
            pass
        time.sleep(0.3)
    raise RuntimeError("Ứng dụng chưa sẵn sàng sau 120 giây.")


def launch(command, log_dir, filename, *, cwd, env=None):
    options = dict(cwd=cwd, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    if log_dir is not None:
        try:
            output = (log_dir / filename).open("ab")
        except OSError as exc:
            print(f"Không mở được {filename}: {type(exc).__name__}.", file=sys.stderr, flush=True)
        else:
            with output:
                return subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, **options)
    return subprocess.Popen(command, **options)


def stop_child(process: subprocess.Popen):
    if process.poll() is not None:
        return
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT)
        process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        if process.poll() is None:
            process.terminate()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-port", type=int, default=8765, help="Cổng giao diện đặt xe")
    parser.add_argument("--qwen-port", type=int, default=8080, help="Cổng llama-server")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Thư mục riêng cho SQLite, log và Edge")
    parser.add_argument("--record-mic", action="store_true", help="Ghi WAV khi mở mic cho đợt thử đã được đồng ý")
    parser.add_argument("--record-audio", action="store_true", help="Ghi WAV mic, đoạn ASR và phản hồi khi đã có đồng ý")
    parser.add_argument("--debug-trace", action="store_true", help="Lưu nội dung mô hình và phản hồi API cục bộ")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    if any(not 1 <= port <= 65535 for port in (args.web_port, args.qwen_port)) or args.web_port == args.qwen_port:
        parser.error("Hai cổng phải khác nhau và nằm trong khoảng 1–65535.")
    if os.name != "nt":
        parser.exit(1, "Launcher đặt xe dùng Microsoft Edge trên Windows.\n")
    children = []
    try:
        log_dir = open_run_directory(data)
    except OSError as exc:
        print(f"Không tạo được thư mục log: {type(exc).__name__}.", file=sys.stderr, flush=True)
        log_dir = None

    def report(message, *, error=False):
        print(message, file=sys.stderr if error else sys.stdout, flush=True)
        if log_dir is not None:
            try:
                with (log_dir / "launcher.log").open("a", encoding="utf-8") as output:
                    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                    output.write(f"{timestamp} {message}\n")
            except OSError:
                pass

    monitor = None
    try:
        if log_dir is not None:
            from .resources import ResourceMonitor
            monitor = ResourceMonitor(log_dir, record_audio=args.record_audio, record_mic=args.record_mic,
                                      debug_trace=args.debug_trace, qwen_args=qwen_command(args.qwen_port)[3:],
                                      asr_threads=4, tts_threads=4, vad_silence_ms=350, temperature=0, max_tokens=330).start()
            report(f"Nhật ký phiên: {log_dir}")
        edge = find_edge()
        check_port(args.web_port, "--web-port")
        check_port(args.qwen_port, "--qwen-port")
        url = f"http://127.0.0.1:{args.web_port}"
        command = qwen_command(args.qwen_port)
        env = {key: value for key, value in os.environ.items() if not key.upper().startswith("LLAMA_ARG_")}
        qwen = launch(command, log_dir, "qwen.log", cwd=Path(command[0]).parent, env=env)
        children.append(qwen)
        if monitor:
            monitor.pids["qwen"] = qwen.pid
        report(f"Đang nạp Qwen (PID {qwen.pid}, cổng {args.qwen_port})…")
        backend_command = [sys.executable, "-E", "-s", "-B", "-X", "utf8", "-m", f"{__package__}.web",
                           "--port", str(args.web_port), "--qwen-port", str(args.qwen_port),
                           "--db", str(data / "booking.sqlite3")]
        if log_dir is not None:
            backend_command.extend(("--log-dir", str(log_dir), "--managed"))
        if args.record_audio:
            backend_command.append("--record-audio")
        if args.debug_trace:
            backend_command.append("--debug-trace")
        if args.record_mic:
            backend_command.append("--record-mic")
        backend = launch(backend_command, log_dir, "backend.log", cwd=ROOT)
        children.append(backend)
        if monitor:
            monitor.pids["backend"] = backend.pid
        report(f"Đang khởi động đặt xe (PID {backend.pid}, cổng {args.web_port})…")
        voice_ready = wait_for_app(url, children)
        if not voice_ready:
            report("Giọng nói khởi động lỗi. Xem chi tiết trong backend.log.", error=True)
        subprocess.Popen([
            edge, f"--user-data-dir={data / 'edge-profile'}", "--no-first-run", f"--app={url}",
        ], cwd=ROOT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        report(f"Đặt xe đã sẵn sàng tại {url}. Nhấn Ctrl+C để dừng.")
        while all(process.poll() is None for process in children):
            time.sleep(0.4)
        raise RuntimeError("Qwen hoặc backend đã dừng.")
    except KeyboardInterrupt:
        report("Đang dừng phiên đặt xe.")
        return 130
    except (OSError, RuntimeError) as exc:
        if log_dir:
            try:
                with (log_dir / "launcher_events.jsonl").open("a", encoding="utf8") as output:
                    row = dict(timestamp=datetime.now(timezone.utc).isoformat(), event="launcher_failed",
                               error_type=type(exc).__name__, exit_codes=[p.poll() for p in children])
                    output.write(json.dumps(row) + "\n")
            except OSError:
                pass
        report(f"Lỗi đặt xe: {exc}", error=True)
        return 1
    finally:
        for process in reversed(children):
            try:
                stop_child(process)
            except (OSError, KeyboardInterrupt):
                if process.poll() is None:
                    process.kill()
                    process.wait()
            report(f"PID {process.pid} đã thoát với mã {process.returncode}.")
        if monitor:
            monitor.close()
        if log_dir:
            from .report import finalize
            path = finalize(log_dir)
            if path:
                report(f"Báo cáo chẩn đoán: {path}")


if __name__ == "__main__":
    raise SystemExit(main())
