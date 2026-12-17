"""Lấy mẫu độc lập với vòng lặp nhận âm thanh."""
import ctypes as ct
import hashlib
import json
import logging
import os
import platform
import threading
import time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

from .diagnostics import utc_timestamp
from .paths import CORE, ROOT

LOG = logging.getLogger(__name__)
MIB = 1024 ** 2


class Nvidia:
    def __init__(self):
        self.lib = lib = ct.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvml.dll"))
        self.device = ct.c_void_p()
        if lib.nvmlInit_v2():
            raise OSError("nvmlInit")
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.device)):
            lib.nvmlShutdown()
            raise OSError("nvmlDeviceGetHandle")
        name, driver = ct.create_string_buffer(128), ct.create_string_buffer(128)
        lib.nvmlDeviceGetName(self.device, name, len(name))
        lib.nvmlSystemGetDriverVersion(driver, len(driver))
        self.info = dict(gpu=name.value.decode(errors="replace"), driver=driver.value.decode(errors="replace"),
                         gpu_scope="device_0")

    def sample(self):
        row, errors = {}, {}
        for name, fn, args, buf, fields in [
            ("utilization", "GetUtilizationRates", (), (ct.c_uint * 2)(), [("gpu_pct", 1)]),
            ("memory", "GetMemoryInfo", (), (ct.c_ulonglong * 3)(),
             [("vram_total_mib", MIB), ("vram_free_mib", MIB), ("vram_used_mib", MIB)]),
            ("temperature", "GetTemperature", (0,), (ct.c_uint * 1)(), [("gpu_c", 1)]),
            ("power", "GetPowerUsage", (), (ct.c_uint * 1)(), [("gpu_w", 1000)]),
            ("clock", "GetClockInfo", (0,), (ct.c_uint * 1)(), [("gpu_mhz", 1)]),
        ]:
            method = getattr(self.lib, "nvmlDevice" + fn, None)
            rc = method(self.device, *args, ct.byref(buf)) if method else -1
            if rc:
                errors[name] = rc
            for value, (field, scale) in zip(buf, fields):
                row[field] = None if rc else round(value / scale, 2)
        if errors:
            row["nvml_errors"] = errors
        return row

    def close(self):
        self.lib.nvmlShutdown()


def environment(settings):
    digest = hashlib.sha256()
    for path in sorted([*CORE.glob("*.py"), *CORE.glob("*.json"), *CORE.glob("static/*")]):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    packages = {}
    for package in ("psutil", "onnxruntime", "sherpa-onnx", "livekit-agents", "livekit-plugins-silero",
                    "langgraph", "numpy", "httpx", "aiohttp"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    models = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
              for p in (ROOT / "models").rglob("*") if p.suffix in {".onnx", ".gguf"}}
    return dict(os=platform.platform(), python=platform.python_version(), packages=packages,
                source_sha256=digest.hexdigest(), models=models, settings=settings,
                cpu=platform.processor(), logical_cores=os.cpu_count(), sample_interval_s=1)


class ResourceMonitor:
    def __init__(self, directory, **settings):
        self.directory = directory
        self.settings = settings
        self.stop = threading.Event()
        self.pids = {}
        self.thread = threading.Thread(target=self.run, daemon=True, name="booking-resources")

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)

    def run(self):
        gpu = None
        try:
            import psutil
            info = environment(self.settings)
            try:
                gpu = Nvidia()
                info.update(gpu.info)
            except (OSError, AttributeError, KeyError) as exc:
                info["nvml_error"] = type(exc).__name__
            (self.directory / "system_info.json").write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
            psutil.cpu_percent(percpu=True)
            psutil.cpu_percent()
            previous = psutil.disk_io_counters()
            processes = {}
            last = time.monotonic()
            with (self.directory / "resources.jsonl").open("a", encoding="utf8", buffering=1) as stream:
                while not self.stop.wait(max(0, last + 1 - time.monotonic())):
                    now = time.monotonic()
                    mem = psutil.virtual_memory()
                    row = dict(timestamp=utc_timestamp(), monotonic_s=now, run_id=self.directory.name,
                               interval_s=round(now - last, 4), cpu_pct=psutil.cpu_percent(),
                               cores_pct=psutil.cpu_percent(percpu=True), ram_pct=mem.percent,
                               ram_total_mib=round(mem.total/MIB), ram_available_mib=round(mem.available/MIB),
                               ram_used_mib=round((mem.total-mem.available)/MIB),
                               disk_free_mib=round(psutil.disk_usage(str(self.directory)).free/MIB))
                    io = psutil.disk_io_counters()
                    if io and previous:
                        for key in ("read", "write"):
                            delta = getattr(io, key + "_bytes") - getattr(previous, key + "_bytes")
                            row["disk_" + key + "_mib_s"] = round(delta / MIB / (now-last), 3)
                    last, previous = now, io
                    for name, pid in self.pids.copy().items():
                        try:
                            first = pid not in processes
                            if first:
                                processes[pid] = psutil.Process(pid)
                            proc = processes[pid]
                            if not proc.is_running():
                                continue
                            cpu = proc.cpu_percent()
                            row[name + "_cpu_pct"] = None if first else round(cpu/(os.cpu_count() or 1), 2)
                            row[name + "_rss_mib"] = round(proc.memory_info().rss / MIB, 1)
                            row[name + "_pid"] = pid
                        except psutil.Error as exc:
                            row[name + "_error"] = type(exc).__name__
                    if gpu:
                        row.update(gpu.sample())
                    stream.write(json.dumps(row) + "\n")
        except Exception:
            LOG.exception("resource_monitor_failed")
        finally:
            if gpu:
                gpu.close()
