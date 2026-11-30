"""Resource telemetry (host RAM, GPU VRAM, page faults, disk reads) and secret redaction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import resource
import subprocess
import threading
import time
from typing import Any


_SECRET_KEY_RE = re.compile(
    r"(?:^|[_-])(?:hf[_-]?token|auth[_-]?token|access[_-]?token|refresh[_-]?token|"
    r"api[_-]?token|bearer[_-]?token|gh[_-]?token|github[_-]?token|oauth[_-]?token|"
    r"session[_-]?token|id[_-]?token|token|secret|password|passwd|api[_-]?key|"
    r"authorization|credential|cookie|private[_-]?key)$",
    re.IGNORECASE,
)

_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bablit://[A-Za-z0-9_\-=]{16,}\b"),
    re.compile(r"(--api-key(?:\s+|=))[^\s\"'`,;]+", re.IGNORECASE),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE),
    re.compile(
        r"((?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN|GH_TOKEN|GITHUB_TOKEN|API_KEY)\s*[=:]\s*)[^\s\"'`,;]+",
        re.IGNORECASE,
    ),
)


def redact_text(text: str) -> str:
    """Scrub known credential/token formats from text before logging or saving transcripts."""
    out = text
    for pat in _SECRET_VALUE_PATTERNS:
        if pat.groups >= 1:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def redact_secrets(value: Any) -> Any:
    """Recursively redact secrets from dicts, lists, tuples, and strings."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str) and isinstance(v, str) and _SECRET_KEY_RE.search(k):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = redact_secrets(v)
        return cleaned
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item) for item in value)
    return value


@dataclass(frozen=True)
class GpuSnapshot:
    name: str
    driver_version: str
    vram_total_mib: float
    vram_used_mib: float
    vram_free_mib: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResourceSnapshot:
    timestamp_monotonic: float
    host_ram_total_mib: float | None
    host_ram_available_mib: float | None
    host_ram_used_mib: float | None
    gpu: GpuSnapshot | None
    server_pid: int | None
    server_rss_mib: float | None
    server_vmhwm_mib: float | None
    server_majflt: int | None
    server_read_bytes: int | None
    self_majflt: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_ram_total_mib": (
                round(self.host_ram_total_mib, 2)
                if self.host_ram_total_mib is not None
                else "unavailable"
            ),
            "host_ram_available_mib": (
                round(self.host_ram_available_mib, 2)
                if self.host_ram_available_mib is not None
                else "unavailable"
            ),
            "host_ram_used_mib": (
                round(self.host_ram_used_mib, 2)
                if self.host_ram_used_mib is not None
                else "unavailable"
            ),
            "gpu": self.gpu.to_dict() if self.gpu is not None else "unavailable",
            "server_pid": self.server_pid,
            "server_rss_mib": (
                round(self.server_rss_mib, 2) if self.server_rss_mib is not None else "unavailable"
            ),
            "server_vmhwm_mib": (
                round(self.server_vmhwm_mib, 2)
                if self.server_vmhwm_mib is not None
                else "unavailable"
            ),
            "server_majflt": (
                self.server_majflt if self.server_majflt is not None else "unavailable"
            ),
            "server_read_bytes": (
                self.server_read_bytes if self.server_read_bytes is not None else "unavailable"
            ),
            "self_majflt": self.self_majflt if self.self_majflt is not None else "unavailable",
        }


def read_host_meminfo_mib() -> tuple[float | None, float | None, float | None]:
    """Read (total_mib, available_mib, used_mib) from /proc/meminfo."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None, None, None
    values_kib: dict[str, int] = {}
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                if key in ("MemTotal", "MemAvailable"):
                    values_kib[key] = int(parts[1])
    except OSError:
        return None, None, None
    if "MemTotal" not in values_kib:
        return None, None, None
    total_mib = values_kib["MemTotal"] / 1024.0
    avail_mib = values_kib.get("MemAvailable")
    if avail_mib is None:
        return total_mib, None, None
    avail_mib_f = avail_mib / 1024.0
    return total_mib, avail_mib_f, max(0.0, total_mib - avail_mib_f)


def query_nvidia_smi() -> GpuSnapshot | None:
    """Query first NVIDIA GPU telemetry via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 5:
        return None
    try:
        return GpuSnapshot(
            name=parts[0],
            driver_version=parts[1],
            vram_total_mib=float(parts[2]),
            vram_used_mib=float(parts[3]),
            vram_free_mib=float(parts[4]),
        )
    except ValueError:
        return None


def read_proc_memory_mib(pid: int) -> tuple[float | None, float | None]:
    """Read (VmRSS MiB, VmHWM MiB) from /proc/<pid>/status."""
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return None, None
    rss_kib: int | None = None
    hwm_kib: int | None = None
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                rss_kib = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kib = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None, None
    return (
        rss_kib / 1024.0 if rss_kib is not None else None,
        hwm_kib / 1024.0 if hwm_kib is not None else None,
    )


def read_proc_majflt(pid: int) -> int | None:
    """Read major page faults (field 12, 1-indexed) from /proc/<pid>/stat."""
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return None
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="ignore")
        # comm field (2) may contain spaces/parens; split after last ')'
        rparen = raw.rfind(")")
        if rparen == -1:
            return None
        rest = raw[rparen + 2 :].split()
        # rest[0] is field 3 (state); field 12 (majflt) is rest[9]
        return int(rest[9])
    except (OSError, ValueError, IndexError):
        return None


def read_proc_read_bytes(pid: int) -> int | None:
    """Read storage read_bytes from /proc/<pid>/io if permitted."""
    io_path = Path(f"/proc/{pid}/io")
    if not io_path.exists():
        return None
    try:
        for line in io_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return None
    return None


def sample_system_resources(server_pid: int | None = None) -> ResourceSnapshot:
    total_mib, avail_mib, used_mib = read_host_meminfo_mib()
    gpu = query_nvidia_smi()
    rss_mib: float | None = None
    hwm_mib: float | None = None
    majflt: int | None = None
    read_bytes: int | None = None
    if server_pid is not None and server_pid > 0:
        rss_mib, hwm_mib = read_proc_memory_mib(server_pid)
        majflt = read_proc_majflt(server_pid)
        read_bytes = read_proc_read_bytes(server_pid)
    try:
        self_majflt: int | None = int(resource.getrusage(resource.RUSAGE_SELF).ru_majflt)
    except Exception:
        self_majflt = None
    return ResourceSnapshot(
        timestamp_monotonic=time.monotonic(),
        host_ram_total_mib=total_mib,
        host_ram_available_mib=avail_mib,
        host_ram_used_mib=used_mib,
        gpu=gpu,
        server_pid=server_pid,
        server_rss_mib=rss_mib,
        server_vmhwm_mib=hwm_mib,
        server_majflt=majflt,
        server_read_bytes=read_bytes,
        self_majflt=self_majflt,
    )


def compute_io_delta(
    before: ResourceSnapshot, after: ResourceSnapshot
) -> dict[str, int | str]:
    """Compute major page fault and disk read byte deltas between two snapshots."""
    if before.server_majflt is not None and after.server_majflt is not None:
        majflt_delta: int | str = max(0, after.server_majflt - before.server_majflt)
    else:
        majflt_delta = "unavailable"
    if before.server_read_bytes is not None and after.server_read_bytes is not None:
        read_bytes_delta: int | str = max(0, after.server_read_bytes - before.server_read_bytes)
    else:
        read_bytes_delta = "unavailable"
    return {
        "server_major_page_faults_delta": majflt_delta,
        "server_disk_read_bytes_delta": read_bytes_delta,
    }


class ResourceMonitor:
    """Periodic background sampler capturing host RAM and VRAM high-water marks."""

    def __init__(self, *, interval_seconds: float = 1.0) -> None:
        self._interval = max(0.1, interval_seconds)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._server_pid: int | None = None

        self.sample_count: int = 0
        self.peak_host_ram_used_mib: float | None = None
        self.min_host_ram_available_mib: float | None = None
        self.peak_vram_used_mib: float | None = None
        self.min_vram_free_mib: float | None = None
        self.peak_server_rss_mib: float | None = None
        self.peak_server_vmhwm_mib: float | None = None
        self.last_snapshot: ResourceSnapshot | None = None

    def set_server_pid(self, pid: int | None) -> None:
        with self._lock:
            self._server_pid = pid

    def record_once(self) -> ResourceSnapshot:
        with self._lock:
            pid = self._server_pid
        snap = sample_system_resources(server_pid=pid)
        with self._lock:
            self.sample_count += 1
            self.last_snapshot = snap
            if snap.host_ram_used_mib is not None:
                self.peak_host_ram_used_mib = (
                    snap.host_ram_used_mib
                    if self.peak_host_ram_used_mib is None
                    else max(self.peak_host_ram_used_mib, snap.host_ram_used_mib)
                )
            if snap.host_ram_available_mib is not None:
                self.min_host_ram_available_mib = (
                    snap.host_ram_available_mib
                    if self.min_host_ram_available_mib is None
                    else min(self.min_host_ram_available_mib, snap.host_ram_available_mib)
                )
            if snap.gpu is not None:
                self.peak_vram_used_mib = (
                    snap.gpu.vram_used_mib
                    if self.peak_vram_used_mib is None
                    else max(self.peak_vram_used_mib, snap.gpu.vram_used_mib)
                )
                self.min_vram_free_mib = (
                    snap.gpu.vram_free_mib
                    if self.min_vram_free_mib is None
                    else min(self.min_vram_free_mib, snap.gpu.vram_free_mib)
                )
            if snap.server_rss_mib is not None:
                self.peak_server_rss_mib = (
                    snap.server_rss_mib
                    if self.peak_server_rss_mib is None
                    else max(self.peak_server_rss_mib, snap.server_rss_mib)
                )
            if snap.server_vmhwm_mib is not None:
                self.peak_server_vmhwm_mib = (
                    snap.server_vmhwm_mib
                    if self.peak_server_vmhwm_mib is None
                    else max(self.peak_server_vmhwm_mib, snap.server_vmhwm_mib)
                )
        return snap

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.record_once()
        self._thread = threading.Thread(target=self._run, name="ablitcolab-resmon", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                self.record_once()
            except Exception:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "samples": self.sample_count,
                "peak_host_ram_used_mib": (
                    round(self.peak_host_ram_used_mib, 2)
                    if self.peak_host_ram_used_mib is not None
                    else "unavailable"
                ),
                "min_host_ram_available_mib": (
                    round(self.min_host_ram_available_mib, 2)
                    if self.min_host_ram_available_mib is not None
                    else "unavailable"
                ),
                "peak_vram_used_mib": (
                    round(self.peak_vram_used_mib, 2)
                    if self.peak_vram_used_mib is not None
                    else "unavailable"
                ),
                "min_vram_free_mib": (
                    round(self.min_vram_free_mib, 2)
                    if self.min_vram_free_mib is not None
                    else "unavailable"
                ),
                "peak_server_rss_mib": (
                    round(self.peak_server_rss_mib, 2)
                    if self.peak_server_rss_mib is not None
                    else "unavailable"
                ),
                "peak_server_vmhwm_mib": (
                    round(self.peak_server_vmhwm_mib, 2)
                    if self.peak_server_vmhwm_mib is not None
                    else "unavailable"
                ),
            }
