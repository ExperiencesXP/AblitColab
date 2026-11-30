"""Live set-and-forget serving: CloudflaredTunnel, traffic-based idle watchdog, and LiveServeSupervisor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import threading
import time
from typing import Any, Callable
import urllib.request

from ablitcolab.client import LlamaServerClient
from ablitcolab.deadline import RuntimeBudget, utc_now_iso
from ablitcolab.presets import (
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_PORT,
    build_pi_models_config,
    build_pi_powershell_oneliner,
    encode_connect_token,
)
from ablitcolab.storage import DurableWriter


CLOUDFLARED_LINUX_AMD64_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
_TRYCLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


class TunnelError(RuntimeError):
    """Raised when cloudflared fails to install, start, or yield a public tunnel URL."""


def ensure_cloudflared_binary(
    binary_path: str | Path = "/content/bin/cloudflared",
    *,
    drive_cache_dir: str | Path | None = None,
    downloader: Callable[[str, str], Any] | None = None,
) -> Path:
    """Locate, restore from Drive cache, or download the cloudflared binary."""
    local_bin = Path(binary_path)
    if local_bin.exists() and os.access(local_bin, os.X_OK):
        return local_bin

    # Check PATH first (e.g., preinstalled cloudflared)
    which = shutil.which("cloudflared")
    if which:
        return Path(which)

    local_bin.parent.mkdir(parents=True, exist_ok=True)
    cached_bin = Path(drive_cache_dir) / "cloudflared" if drive_cache_dir is not None else None
    if cached_bin is not None and cached_bin.exists():
        shutil.copy2(cached_bin, local_bin)
        os.chmod(local_bin, 0o755)
        return local_bin

    tmp_path = local_bin.with_suffix(".download.tmp")
    dl = downloader or urllib.request.urlretrieve
    dl(CLOUDFLARED_LINUX_AMD64_URL, str(tmp_path))
    os.chmod(tmp_path, 0o755)
    os.replace(tmp_path, local_bin)

    if cached_bin is not None:
        try:
            cached_bin.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_bin, cached_bin)
        except OSError:
            pass
    return local_bin


class CloudflaredTunnel:
    """Manages an ephemeral `cloudflared tunnel --url` subprocess with non-blocking log drain."""

    def __init__(
        self,
        *,
        target_url: str,
        binary_path: str | Path = "/content/bin/cloudflared",
        drive_cache_dir: str | Path | None = None,
        downloader: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.target_url = target_url.rstrip("/")
        self.binary_path = Path(binary_path)
        self.drive_cache_dir = Path(drive_cache_dir) if drive_cache_dir is not None else None
        self._downloader = downloader
        self._proc: subprocess.Popen[str] | None = None
        self._drain_thread: threading.Thread | None = None
        self._log_tail: list[str] = []
        self._log_lock = threading.Lock()
        self.public_url: str | None = None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, *, timeout_seconds: float = 45.0) -> str:
        if self.is_running() and self.public_url:
            return self.public_url

        bin_path = ensure_cloudflared_binary(
            self.binary_path,
            drive_cache_dir=self.drive_cache_dir,
            downloader=self._downloader,
        )
        cmd = [str(bin_path), "tunnel", "--no-autoupdate", "--url", self.target_url]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        assert self._proc.stdout is not None

        found_event = threading.Event()
        found_url: list[str] = []

        def _reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            try:
                for raw in iter(self._proc.stdout.readline, ""):
                    line = raw.rstrip("\r\n")
                    with self._log_lock:
                        self._log_tail.append(line[:400])
                        if len(self._log_tail) > 40:
                            self._log_tail = self._log_tail[-40:]
                    if not found_event.is_set():
                        m = _TRYCLOUDFLARE_RE.search(line)
                        if m:
                            found_url.append(m.group(0))
                            found_event.set()
            finally:
                found_event.set()
                try:
                    self._proc.stdout.close()
                except Exception:
                    pass

        self._drain_thread = threading.Thread(target=_reader, name="cloudflared-drain", daemon=True)
        self._drain_thread.start()

        found_event.wait(timeout=max(1.0, timeout_seconds))
        if not found_url:
            tail = self.get_log_tail()
            self.stop()
            raise TunnelError(
                f"cloudflared did not publish a trycloudflare.com URL within {timeout_seconds:.1f}s. "
                f"Tail: {tail[-6:]}"
            )
        self.public_url = found_url[0]
        return self.public_url

    def get_log_tail(self) -> list[str]:
        with self._log_lock:
            return list(self._log_tail)

    def stop(self, *, timeout_seconds: float = 5.0) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=3.0)
        finally:
            self._proc = None
            self.public_url = None


class LiveServerActivityTracker:
    """Detects real inference traffic via /slots and /metrics so idle auto-shutdown is accurate."""

    def __init__(
        self,
        client: LlamaServerClient,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self._clock = clock
        now = self._clock()
        self.started_monotonic = now
        self.last_activity_monotonic = now
        self._last_signature: tuple[float, float, float] | None = None
        self.active_slots: int = 0
        self.observed_requests: int = 0

    def poll(self) -> dict[str, Any]:
        """Sample /slots and /metrics and advance last_activity_monotonic when work is running or completed."""
        now = self._clock()
        processing = 0
        try:
            slots = self.client.slots(timeout=3.0)
            processing = sum(1 for s in slots if bool(s.get("is_processing", False)))
        except Exception:
            processing = 0

        prompt_tot = 0.0
        pred_tot = 0.0
        router_tot = 0.0
        try:
            m = self.client.metrics(timeout=3.0)
            prompt_tot = float(m.get("llamacpp:prompt_tokens_total", 0.0))
            pred_tot = float(m.get("llamacpp:tokens_predicted_total", 0.0))
            router_tot = float(m.get("ablitcolab:router_requests_total", 0.0))
            if int(m.get("llamacpp:requests_processing", 0.0)) > processing:
                processing = int(m.get("llamacpp:requests_processing", 0.0))
        except Exception:
            pass

        sig = (prompt_tot, pred_tot, router_tot)
        if self._last_signature is None:
            self._last_signature = sig
        elif sig != self._last_signature:
            self._last_signature = sig
            self.last_activity_monotonic = now
            self.observed_requests += 1

        if processing > 0:
            self.last_activity_monotonic = now

        self.active_slots = processing
        idle_s = max(0.0, now - self.last_activity_monotonic)
        return {
            "active_slots": processing,
            "idle_seconds": round(idle_s, 2),
            "prompt_tokens_total": prompt_tot,
            "tokens_predicted_total": pred_tot,
            "observed_activity_ticks": self.observed_requests,
        }

    def idle_seconds(self) -> float:
        return max(0.0, self._clock() - self.last_activity_monotonic)


@dataclass
class LiveEndpointRecord:
    """Published live endpoint descriptor for zero-copy-paste Gateway auto-watch or Pi setup."""

    status: str  # "ready" | "stopped"
    run_id: str
    preset: str
    exposure: str
    local_base_url: str
    public_base_url: str | None
    effective_base_url: str
    model_id: str
    context_window: int
    n_slots: int
    replica_count: int
    enable_mtp: bool
    updated_at_utc: str
    # NOTE: api_key is written ONLY to the private live_endpoint.json file (never run_summary/logs)
    # and wiped to None upon shutdown so stale session keys never persist.
    api_key: str | None = None

    def to_safe_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get("api_key"):
            d["api_key"] = "[REDACTED]"
        return d

    def to_endpoint_file_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_session_api_key() -> str:
    """Generate a high-entropy per-session Bearer API key for live tunneled serving."""
    return secrets.token_urlsafe(24)


def publish_live_endpoint_file(
    path: Path,
    record: LiveEndpointRecord,
    *,
    writer: DurableWriter | None = None,
) -> None:
    """Write live_endpoint.json atomically (without redacting the active ephemeral key)."""
    w = writer or DurableWriter(verify_retries=2, verify_backoff_seconds=0.1)
    w.write_json_verified(path, record.to_endpoint_file_dict(), redact=False)


def clear_live_endpoint_file(
    path: Path,
    *,
    run_id: str,
    reason: str,
    writer: DurableWriter | None = None,
) -> None:
    """Mark live_endpoint.json as stopped and wipe any active session key during shutdown."""
    w = writer or DurableWriter(verify_retries=1, verify_backoff_seconds=0.05)
    w.write_json_verified(
        path,
        {
            "status": "stopped",
            "run_id": run_id,
            "reason": reason,
            "api_key": None,
            "effective_base_url": None,
            "updated_at_utc": utc_now_iso(),
        },
        redact=False,
    )


def format_live_connection_banner(
    *,
    record: LiveEndpointRecord,
    api_key: str,
    gateway_host: str = DEFAULT_GATEWAY_HOST,
    gateway_port: int = DEFAULT_GATEWAY_PORT,
    endpoint_file_path: Path | None = None,
    idle_timeout_minutes: float = 30.0,
    budget_remaining_minutes: float = 115.0,
) -> str:
    """Format a concise, copy-paste-ready connection card for Pi and the local AblitColab Gateway."""
    base_v1 = f"{record.effective_base_url.rstrip('/')}/v1"
    connect_tok = encode_connect_token(
        base_url=base_v1,
        api_key=api_key,
        model_id=record.model_id,
        context_window=record.context_window,
        preset=record.preset,
        mtp=record.enable_mtp,
        display_name=f"{record.model_id} ({record.preset})",
    )
    ps_cmd = build_pi_powershell_oneliner(
        base_url=base_v1,
        api_key=api_key,
        provider_id="ablit-colab",
        model_id=record.model_id,
        model_name=f"{record.model_id} (Colab A100{' MTP' if record.enable_mtp else ''})",
        context_window=record.context_window,
    )
    pi_json = json.dumps(
        build_pi_models_config(
            base_url=base_v1,
            api_key=api_key,
            provider_id="ablit-colab",
            model_id=record.model_id,
            model_name=f"{record.model_id} (Colab A100{' MTP' if record.enable_mtp else ''})",
            context_window=record.context_window,
        ),
        indent=2,
    )

    lines = [
        "=" * 78,
        f"ABLITCOLAB LIVE READY  |  preset={record.preset}  |  model={record.model_id}",
        f"Context: {record.context_window:,} tok/slot  |  Slots: {record.n_slots}  |  Replicas: {record.replica_count}  |  MTP: {record.enable_mtp}",
        f"Auto-shutdown: {idle_timeout_minutes:.0f}m idle OR {budget_remaining_minutes:.0f}m budget remaining",
        "=" * 78,
        f"BASE_URL : {base_v1}",
        f"API_KEY  : {api_key}",
        "",
        f"Option 1 (Easiest — AblitColab Local Gateway at http://{gateway_host}:{gateway_port}):",
        "  Paste this 1-line Connect Token into the Gateway UI (Pi stays permanently configured!):",
        f"  {connect_tok}",
    ]
    if endpoint_file_path is not None:
        lines.append(
            f"  (If Google Drive for Desktop is synced on your PC, Gateway auto-watches {endpoint_file_path.name}!)"
        )
    lines.extend(
        [
            "",
            "Option 2 (Direct to Pi — 1-line Windows PowerShell updater):",
            f"  {ps_cmd}",
            "",
            "Option 3 (Manual ~/.pi/agent/models.json):",
            pi_json,
            "=" * 78,
        ]
    )
    return "\n".join(lines)


class LiveServeSupervisor:
    """Supervises a live OpenAI server + optional cloudflared tunnel with idle & deadline auto-shutdown."""

    def __init__(
        self,
        *,
        run_id: str,
        preset_name: str,
        local_base_url: str,
        api_key: str,
        model_id: str,
        context_window: int,
        n_slots: int,
        replica_count: int,
        enable_mtp: bool,
        exposure: str,
        budget: RuntimeBudget,
        idle_timeout_seconds: float = 1800.0,
        poll_interval_seconds: float = 2.0,
        endpoint_file_path: Path | None = None,
        cloudflared_bin: str | Path = "/content/bin/cloudflared",
        drive_cache_dir: str | Path | None = None,
        tunnel_factory: Callable[[str], CloudflaredTunnel] | None = None,
        on_shutdown: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.run_id = run_id
        self.preset_name = preset_name
        self.local_base_url = local_base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id
        self.context_window = context_window
        self.n_slots = n_slots
        self.replica_count = replica_count
        self.enable_mtp = enable_mtp
        self.exposure = exposure
        self.budget = budget
        self.idle_timeout_seconds = max(0.0, idle_timeout_seconds)
        self.poll_interval_seconds = max(0.05, poll_interval_seconds)
        self.endpoint_file_path = endpoint_file_path
        self.cloudflared_bin = Path(cloudflared_bin)
        self.drive_cache_dir = Path(drive_cache_dir) if drive_cache_dir is not None else None
        self._tunnel_factory = tunnel_factory
        self._on_shutdown = on_shutdown
        self._clock = clock

        self.client = LlamaServerClient(self.local_base_url, api_key=self.api_key)
        self.tracker = LiveServerActivityTracker(self.client, clock=self._clock)
        self.tunnel: CloudflaredTunnel | None = None
        self.endpoint_record: LiveEndpointRecord | None = None
        self._stop_event = threading.Event()
        self._stop_reason: str | None = None
        self._watchdog_thread: threading.Thread | None = None
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    def start(self) -> LiveEndpointRecord:
        """Start optional tunnel, publish live_endpoint.json, and arm the idle/deadline watchdog."""
        public_url: str | None = None
        if self.exposure == "cloudflared":
            if self._tunnel_factory is not None:
                self.tunnel = self._tunnel_factory(self.local_base_url)
            else:
                self.tunnel = CloudflaredTunnel(
                    target_url=self.local_base_url,
                    binary_path=self.cloudflared_bin,
                    drive_cache_dir=self.drive_cache_dir,
                )
            public_url = self.tunnel.start()

        effective_url = public_url or self.local_base_url
        self.endpoint_record = LiveEndpointRecord(
            status="ready",
            run_id=self.run_id,
            preset=self.preset_name,
            exposure=self.exposure,
            local_base_url=self.local_base_url,
            public_base_url=public_url,
            effective_base_url=effective_url,
            model_id=self.model_id,
            context_window=self.context_window,
            n_slots=self.n_slots,
            replica_count=self.replica_count,
            enable_mtp=self.enable_mtp,
            updated_at_utc=utc_now_iso(),
            api_key=self.api_key,
        )

        if self.endpoint_file_path is not None:
            try:
                publish_live_endpoint_file(self.endpoint_file_path, self.endpoint_record)
            except Exception:
                pass

        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="ablit-live-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()
        return self.endpoint_record

    def _watchdog_loop(self) -> None:
        while not self._stop_event.is_set():
            if self.budget.work_deadline_expired():
                self.request_stop("deadline_exceeded")
                return
            snap = self.tracker.poll()
            if (
                self.idle_timeout_seconds > 0
                and snap["active_slots"] == 0
                and snap["idle_seconds"] >= self.idle_timeout_seconds
            ):
                self.request_stop("idle_timeout")
                return
            self._stop_event.wait(timeout=self.poll_interval_seconds)

    def request_stop(self, reason: str = "user_stop") -> str:
        """Signal the live server to stop, tear down tunnel, wipe live_endpoint.json, and invoke callback."""
        with self._shutdown_lock:
            if self._stop_reason is None:
                self._stop_reason = reason
            self._stop_event.set()
            if self._shutdown_done:
                return self._stop_reason
            self._shutdown_done = True

        if self.tunnel is not None:
            try:
                self.tunnel.stop()
            except Exception:
                pass

        if self.endpoint_file_path is not None:
            try:
                clear_live_endpoint_file(
                    self.endpoint_file_path,
                    run_id=self.run_id,
                    reason=self._stop_reason,
                )
            except Exception:
                pass

        if self._on_shutdown is not None:
            try:
                self._on_shutdown(self._stop_reason)
            except Exception:
                pass
        return self._stop_reason

    def wait(self) -> str:
        """Block cleanly until idle timeout, budget deadline, KeyboardInterrupt, or manual stop."""
        try:
            while not self._stop_event.is_set():
                self._stop_event.wait(timeout=0.5)
        except KeyboardInterrupt:
            self.request_stop("user_interrupt")
        return self._stop_reason or "stopped"

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "preset": self.preset_name,
            "exposure": self.exposure,
            "stopped": self._stop_event.is_set(),
            "stop_reason": self._stop_reason,
            "idle_seconds": round(self.tracker.idle_seconds(), 1),
            "idle_timeout_seconds": self.idle_timeout_seconds,
            "remaining_work_seconds": round(self.budget.remaining_work_seconds(), 1),
            "active_slots": self.tracker.active_slots,
            "observed_activity_ticks": self.tracker.observed_requests,
            "endpoint": self.endpoint_record.to_safe_dict() if self.endpoint_record else None,
        }


__all__ = [
    "CLOUDFLARED_LINUX_AMD64_URL",
    "CloudflaredTunnel",
    "LiveEndpointRecord",
    "LiveServeSupervisor",
    "LiveServerActivityTracker",
    "TunnelError",
    "clear_live_endpoint_file",
    "ensure_cloudflared_binary",
    "format_live_connection_banner",
    "generate_session_api_key",
    "publish_live_endpoint_file",
]
