"""llama-server process lifecycle, allocation log parser, readiness checks, and slot recovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from typing import Any

from ablitcolab.client import LlamaServerClient
from ablitcolab.deadline import RuntimeBudget
from ablitcolab.manifest import (
    QUALIFICATION_REASONING_EFFORT,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import ResourceMonitor, redact_text, sample_system_resources


class ServerStartupError(RuntimeError):
    """Raised when llama-server fails to launch, fails identity/context verification, or OOMs."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        parsed_logs: "ParsedServerLogs | None" = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.parsed_logs = parsed_logs


@dataclass
class ParsedServerLogs:
    n_slots: int | None = None
    n_ctx_slot: int | None = None
    kv_unified: bool | None = None
    offloaded_layers: int | None = None
    total_layers: int | None = None
    indexer_kv_cells: int | None = None
    model_buffers_mib: dict[str, float] = field(default_factory=dict)
    attention_kv_buffers_mib: dict[str, float] = field(default_factory=dict)
    indexer_kv_buffers_mib: dict[str, float] = field(default_factory=dict)
    recurrent_buffers_mib: dict[str, float] = field(default_factory=dict)
    draft_buffers_mib: dict[str, float] = field(default_factory=dict)
    workspace_buffers_mib: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    oom_detected: bool = False
    unsupported_setting_detected: bool = False
    port_in_use_detected: bool = False
    speculative_initialized: bool = False
    lazy_mode_detected: bool = False
    log_tail: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_RE_INIT_SLOTS = re.compile(
    r"initializing,\s*n_slots\s*=\s*(\d+),\s*n_ctx_slot\s*=\s*(\d+)(?:,\s*kv_unified\s*=\s*'(true|false)')?"
)
_RE_OFFLOAD = re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU")
_RE_INDEXER_CREATE = re.compile(r"creating indexer KV cache,\s*size\s*=\s*(\d+)\s*cells")
_RE_MODEL_BUF = re.compile(r"(?:^|:\s+)([A-Za-z0-9_\-\s]+?)\s+model buffer size\s*=\s*([0-9.]+)\s*MiB")
_RE_KV_BUF = re.compile(r"(?:^|:\s+)([A-Za-z0-9_\-\s]+?)\s+KV buffer size\s*=\s*([0-9.]+)\s*MiB")
_RE_RS_BUF = re.compile(r"(?:^|:\s+)([A-Za-z0-9_\-\s]+?)\s+RS buffer size\s*=\s*([0-9.]+)\s*MiB")
_RE_WORK_BUF = re.compile(
    r"(?:^|:\s+)([A-Za-z0-9_\-\s]+?)\s+(compute|output|h_nextn|layer input|rotation)\s+buffer size\s*=\s*([0-9.]+)\s*MiB"
)
_RE_OOM = re.compile(
    r"(out of memory|cudaMalloc failed|failed to allocate|GGML_ASSERT|bad_alloc)",
    re.IGNORECASE,
)
_RE_UNSUPPORTED = re.compile(
    r"(unknown argument|invalid argument|unsupported|not supported by this context|speculative decoding not supported)",
    re.IGNORECASE,
)
_RE_PORT_IN_USE = re.compile(r"couldn't bind HTTP server socket|address already in use", re.IGNORECASE)


def parse_server_logs(lines: list[str]) -> ParsedServerLogs:
    """Parse llama-server startup logs into separate model/KV/indexer/recurrent/draft/workspace buckets."""
    parsed = ParsedServerLogs()
    in_draft_section = False
    expect_indexer_kv_next = False

    def _add_mib(bucket: dict[str, float], key: str, value: float) -> None:
        clean_key = " ".join(key.split())
        bucket[clean_key] = round(bucket.get(clean_key, 0.0) + value, 2)

    non_empty = [raw.strip() for raw in lines if raw.strip()]
    parsed.log_tail = [ln[:400] for ln in non_empty[-20:]]

    for line in non_empty:
        low = line.lower()

        if (
            "draft model" in low
            or "creating mtp draft" in low
            or "common_speculative_init" in low
            or "adding speculative implementation 'draft-mtp'" in low
        ):
            in_draft_section = True
        if "adding speculative implementation 'draft-mtp'" in low or "speculative decoding" in low:
            if "not supported" not in low and "failed" not in low:
                parsed.speculative_initialized = True
        if "lazy" in low and ("mmap" in low or "ple" in low or "on-demand" in low):
            parsed.lazy_mode_detected = True

        m_slots = _RE_INIT_SLOTS.search(line)
        if m_slots:
            parsed.n_slots = int(m_slots.group(1))
            parsed.n_ctx_slot = int(m_slots.group(2))
            if m_slots.group(3) is not None:
                parsed.kv_unified = m_slots.group(3) == "true"

        m_off = _RE_OFFLOAD.search(line)
        if m_off and not in_draft_section:
            parsed.offloaded_layers = int(m_off.group(1))
            parsed.total_layers = int(m_off.group(2))

        m_idx = _RE_INDEXER_CREATE.search(line)
        if m_idx:
            parsed.indexer_kv_cells = int(m_idx.group(1))
            expect_indexer_kv_next = True

        m_mod = _RE_MODEL_BUF.search(line)
        if m_mod:
            buf_name, val = m_mod.group(1), float(m_mod.group(2))
            if in_draft_section:
                _add_mib(parsed.draft_buffers_mib, f"model:{buf_name}", val)
            else:
                _add_mib(parsed.model_buffers_mib, buf_name, val)

        m_kv = _RE_KV_BUF.search(line)
        if m_kv:
            buf_name, val = m_kv.group(1), float(m_kv.group(2))
            if in_draft_section:
                _add_mib(parsed.draft_buffers_mib, f"kv:{buf_name}", val)
            elif expect_indexer_kv_next:
                _add_mib(parsed.indexer_kv_buffers_mib, buf_name, val)
                expect_indexer_kv_next = False
            else:
                _add_mib(parsed.attention_kv_buffers_mib, buf_name, val)

        m_rs = _RE_RS_BUF.search(line)
        if m_rs:
            buf_name, val = m_rs.group(1), float(m_rs.group(2))
            if in_draft_section:
                _add_mib(parsed.draft_buffers_mib, f"rs:{buf_name}", val)
            else:
                _add_mib(parsed.recurrent_buffers_mib, buf_name, val)

        m_work = _RE_WORK_BUF.search(line)
        if m_work:
            buf_name, kind, val = m_work.group(1), m_work.group(2), float(m_work.group(3))
            if in_draft_section:
                _add_mib(parsed.draft_buffers_mib, f"{kind}:{buf_name}", val)
            else:
                _add_mib(parsed.workspace_buffers_mib, f"{kind}:{buf_name}", val)

        if "wrn" in low or "warning:" in low:
            parsed.warnings.append(line[:400])
        if _RE_OOM.search(line):
            parsed.oom_detected = True
            parsed.errors.append(line[:400])
        if _RE_UNSUPPORTED.search(line):
            parsed.unsupported_setting_detected = True
            parsed.errors.append(line[:400])
        if _RE_PORT_IN_USE.search(line):
            parsed.port_in_use_detected = True
            parsed.errors.append(line[:400])

    return parsed


def redact_server_command(cmd: list[str]) -> list[str]:
    """Return a copy of a llama-server argv list with any --api-key value scrubbed."""
    out: list[str] = []
    scrub_next = False
    for token in cmd:
        if scrub_next:
            out.append("[REDACTED]")
            scrub_next = False
            continue
        if token == "--api-key":
            out.append(token)
            scrub_next = True
            continue
        if token.startswith("--api-key="):
            out.append("--api-key=[REDACTED]")
            continue
        out.append(redact_text(token))
    return out


def build_server_command(
    binary_path: str | Path,
    target_shard1_path: str | Path,
    profile: ServingProfile,
    *,
    draft_path: str | Path | None = None,
) -> list[str]:
    """Build explicit llama-server CLI command matching V1/V2/V3 serving profile decisions."""
    cmd = [
        str(binary_path),
        "-m",
        str(target_shard1_path),
        "--host",
        profile.host,
        "--port",
        str(profile.port),
        "-c",
        str(profile.total_ctx_size),
        "-np",
        str(profile.n_slots),
        "-ngl",
        profile.gpu_layers,
        "-fa",
        profile.flash_attn,
        "-ctk",
        profile.cache_type_k,
        "-ctv",
        profile.cache_type_v,
        "--load-mode",
        profile.load_mode,
        "--lazy-mode",
        profile.lazy_mode,
        "--slots",
        "--metrics",
    ]
    if profile.model_alias:
        cmd.extend(["--alias", profile.model_alias])
    if profile.api_key:
        cmd.extend(["--api-key", profile.api_key])
    if profile.jinja:
        cmd.append("--jinja")
    if profile.default_reasoning_effort is not None:
        import json as _json

        kwargs_json = _json.dumps(
            {
                "reasoning_effort": profile.default_reasoning_effort,
                "preserve_thinking": bool(profile.preserve_thinking),
            },
            separators=(",", ":"),
        )
        cmd.extend(["--chat-template-kwargs", kwargs_json])
    if profile.cache_reuse is not None:
        cmd.extend(["--cache-reuse", str(profile.cache_reuse)])
    if profile.slot_prompt_similarity is not None:
        cmd.extend(["--slot-prompt-similarity", str(profile.slot_prompt_similarity)])
    if profile.cache_ram_mib is not None:
        cmd.extend(["--cache-ram", str(profile.cache_ram_mib)])
    if profile.enable_mtp:
        if draft_path is None:
            raise ValueError("profile.enable_mtp=True requires draft_path to the MTP sidecar GGUF")
        cmd.extend(
            [
                "-md",
                str(draft_path),
                "--spec-type",
                profile.spec_type,
                "--spec-draft-n-max",
                str(profile.spec_draft_n_max),
            ]
        )
    if profile.extra_args:
        cmd.extend(profile.extra_args)
    return cmd


@dataclass(frozen=True)
class ServerReadinessReport:
    ready: bool
    profile: dict[str, Any]
    command: list[str]
    model_load_time_seconds: float
    effective_n_ctx_slot: int
    total_slots: int
    model_path: str | None
    model_alias: str | None
    build_info: str | None
    speculative_enabled: bool
    reasoning_effort_levels: list[str]
    parsed_logs: dict[str, Any]
    post_warmup_resources: dict[str, Any]
    readiness_completion: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlotRecoveryResult:
    slot_idle: bool
    restarted_server: bool
    wait_seconds: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LlamaServerManager:
    """Owns the local llama-server child process, log capture, readiness verification, and recovery."""

    def __init__(
        self,
        *,
        binary_path: str | Path,
        target_shard1_path: str | Path,
        profile: ServingProfile,
        draft_path: str | Path | None = None,
        log_file: str | Path | None = None,
        resource_monitor: ResourceMonitor | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.target_shard1_path = Path(target_shard1_path)
        self.profile = profile
        self.draft_path = Path(draft_path) if draft_path is not None else None
        self.log_file = Path(log_file) if log_file is not None else None
        self.resource_monitor = resource_monitor
        self.extra_env = dict(extra_env or {})

        self.client = LlamaServerClient(profile.base_url, api_key=profile.api_key)
        self._proc: subprocess.Popen[str] | None = None
        self._log_thread: threading.Thread | None = None
        self._log_lock = threading.Lock()
        self._log_lines: list[str] = []
        self._log_fh: Any | None = None
        self.last_command: list[str] = []
        self.readiness_report: ServerReadinessReport | None = None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def get_log_lines(self) -> list[str]:
        with self._log_lock:
            return list(self._log_lines)

    def _drain_logs(self, pipe: Any) -> None:
        try:
            for line in iter(pipe.readline, ""):
                cleaned = redact_text(line.rstrip("\r\n"))
                with self._log_lock:
                    self._log_lines.append(cleaned)
                    if self._log_fh is not None:
                        try:
                            self._log_fh.write(cleaned + "\n")
                            self._log_fh.flush()
                        except OSError:
                            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def start(
        self,
        *,
        budget: RuntimeBudget | None = None,
        startup_timeout_seconds: float = 600.0,
        readiness_max_tokens: int = 32,
    ) -> ServerReadinessReport:
        """Start llama-server, verify health + identity + exact slot size + short completion."""
        if self.is_running():
            self.stop()

        timeout = (
            budget.bound_work_timeout(startup_timeout_seconds)
            if budget is not None
            else startup_timeout_seconds
        )
        if timeout <= 0:
            raise ServerStartupError("deadline_exceeded", "Runtime work deadline expired before server start")

        raw_cmd = build_server_command(
            self.binary_path,
            self.target_shard1_path,
            self.profile,
            draft_path=self.draft_path,
        )
        self.last_command = redact_server_command(raw_cmd)

        with self._log_lock:
            self._log_lines.clear()
            if self.log_file is not None:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                self._log_fh = self.log_file.open("a", encoding="utf-8")
                self._log_fh.write(
                    f"\n=== llama-server start: {' '.join(self.last_command)} ===\n"
                )
                self._log_fh.flush()

        env = os.environ.copy()
        env.update(self.extra_env)

        t0 = time.monotonic()
        deadline = t0 + timeout
        self._proc = subprocess.Popen(
            raw_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=env,
        )
        if self.resource_monitor is not None:
            self.resource_monitor.set_server_pid(self._proc.pid)

        assert self._proc.stdout is not None
        self._log_thread = threading.Thread(
            target=self._drain_logs,
            args=(self._proc.stdout,),
            name="llama-server-logs",
            daemon=True,
        )
        self._log_thread.start()

        # 1. Wait for /health == 200 {"status": "ok"}
        health_ok = False
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                # Give log reader a brief moment to flush final lines
                time.sleep(0.15)
                parsed = parse_server_logs(self.get_log_lines())
                if parsed.port_in_use_detected:
                    code = "port_in_use"
                elif parsed.oom_detected:
                    code = "oom"
                else:
                    code = "server_exited"
                raise ServerStartupError(
                    code,
                    f"llama-server exited prematurely during startup (rc={self._proc.returncode})",
                    parsed_logs=parsed,
                )
            try:
                status, body = self.client.health(timeout=min(2.0, max(0.5, deadline - time.monotonic())))
                if status == 200 and body.get("status") == "ok":
                    health_ok = True
                    break
            except Exception:
                pass
            time.sleep(0.25)

        if not health_ok:
            parsed = parse_server_logs(self.get_log_lines())
            self.stop(drain_seconds=5.0)
            raise ServerStartupError(
                "startup_timeout",
                f"llama-server did not become healthy within {timeout:.1f}s",
                parsed_logs=parsed,
            )

        model_load_time = time.monotonic() - t0

        # 2. Verify /props, /v1/models, /slots, and startup logs
        try:
            props = self.client.props(timeout=min(10.0, max(1.0, deadline - time.monotonic())))
            models_resp = self.client.models(timeout=min(10.0, max(1.0, deadline - time.monotonic())))
            slots = self.client.slots(timeout=min(10.0, max(1.0, deadline - time.monotonic())))
        except Exception as exc:
            parsed = parse_server_logs(self.get_log_lines())
            self.stop(drain_seconds=5.0)
            raise ServerStartupError(
                "introspection_failed",
                f"Failed querying server /props, /v1/models, or /slots: {exc}",
                parsed_logs=parsed,
            ) from exc

        parsed = parse_server_logs(self.get_log_lines())

        # Reject unsupported settings detected in startup logs
        if parsed.unsupported_setting_detected:
            self.stop(drain_seconds=5.0)
            raise ServerStartupError(
                "unsupported_setting",
                f"Unsupported server setting detected in startup logs: {parsed.errors[:3]}",
                parsed_logs=parsed,
            )

        # Verify model identity matches loaded shard 1 (or configured --alias)
        expected_name = self.target_shard1_path.name
        props_model_path = props.get("model_path")
        props_model_alias = props.get("model_alias")
        model_ids = [
            str(m.get("id", ""))
            for m in (models_resp.get("data") or [])
            if isinstance(m, dict)
        ]
        identity_candidates = [
            str(props_model_path or ""),
            str(props_model_alias or ""),
            *model_ids,
        ]
        expected_tokens = [expected_name, self.target_shard1_path.stem]
        if self.profile.model_alias:
            expected_tokens.append(self.profile.model_alias)
        if not any(tok in cand for tok in expected_tokens for cand in identity_candidates):
            self.stop(drain_seconds=5.0)
            raise ServerStartupError(
                "model_identity_mismatch",
                f"Loaded model identity {identity_candidates!r} does not match expected {expected_tokens!r}",
                parsed_logs=parsed,
            )

        # Verify slot count and EXACT per-slot context capacity (reject silent context reduction!)
        total_slots = int(props.get("total_slots") or len(slots) or 0)
        props_n_ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
        slot_ctxs = [int(s.get("n_ctx") or 0) for s in slots if isinstance(s, dict)]
        slot0_n_ctx = slot_ctxs[0] if slot_ctxs else 0
        log_n_ctx = parsed.n_ctx_slot

        if total_slots != self.profile.n_slots:
            self.stop(drain_seconds=5.0)
            raise ServerStartupError(
                "slot_count_mismatch",
                f"Expected {self.profile.n_slots} slot(s), server reported {total_slots}",
                parsed_logs=parsed,
            )

        observed_ctxs = [c for c in (props_n_ctx, *slot_ctxs, log_n_ctx) if c is not None and c > 0]
        if not observed_ctxs or any(c != self.profile.ctx_size for c in observed_ctxs):
            self.stop(drain_seconds=5.0)
            raise ServerStartupError(
                "context_mismatch",
                (
                    f"Silent context reduction or mismatch: requested per-slot ctx_size={self.profile.ctx_size}, "
                    f"observed props={props_n_ctx}, slots={slot_ctxs}, logs={log_n_ctx}"
                ),
                parsed_logs=parsed,
            )

        slot0_spec = bool(slots[0].get("speculative", False)) if slots else False
        if self.profile.enable_mtp and not (slot0_spec or parsed.speculative_initialized):
            self.stop(drain_seconds=5.0)
            raise ServerStartupError(
                "mtp_not_initialized",
                "MTP drafting was requested (-md / draft-mtp) but server slot reports speculative=false",
                parsed_logs=parsed,
            )

        # 3. Verify short readiness completion succeeds before publishing ready status
        rem_for_probe = max(5.0, deadline - time.monotonic())
        probe_sampling = SamplingConfig.thinking_defaults(
            reasoning_effort=QUALIFICATION_REASONING_EFFORT
        )
        probe_result = self.client.stream_chat_completion(
            messages=[{"role": "user", "content": "Reply with exactly: READY"}],
            max_tokens=readiness_max_tokens,
            sampling=probe_sampling,
            timeout_seconds=min(60.0, rem_for_probe),
            slot_n_ctx=self.profile.ctx_size,
            validate_prompt_fit=True,
        )
        if probe_result.status != "completed":
            self.stop(drain_seconds=5.0)
            raise ServerStartupError(
                "readiness_completion_failed",
                f"Short readiness completion failed: status={probe_result.status}, error={probe_result.error}",
                parsed_logs=parsed,
            )

        post_warmup = sample_system_resources(server_pid=self.pid)
        if self.resource_monitor is not None:
            self.resource_monitor.record_once()

        caps = props.get("chat_template_caps") or {}
        effort_levels = list(caps.get("reasoning_effort_levels") or [])

        report = ServerReadinessReport(
            ready=True,
            profile=self.profile.to_dict(),
            command=list(self.last_command),
            model_load_time_seconds=round(model_load_time, 3),
            effective_n_ctx_slot=self.profile.ctx_size,
            total_slots=total_slots,
            model_path=str(props_model_path) if props_model_path is not None else None,
            model_alias=str(props_model_alias) if props_model_alias is not None else None,
            build_info=str(props.get("build_info")) if props.get("build_info") is not None else None,
            speculative_enabled=slot0_spec or parsed.speculative_initialized,
            reasoning_effort_levels=effort_levels,
            parsed_logs=parsed.to_dict(),
            post_warmup_resources=post_warmup.to_dict(),
            readiness_completion={
                "status": probe_result.status,
                "finish_reason": probe_result.finish_reason,
                "wall_time_seconds": round(probe_result.wall_time_seconds, 4),
                "ttft_seconds": probe_result.ttft_seconds,
                "tokens": probe_result.to_tokens_dict(),
            },
        )
        self.readiness_report = report
        return report

    def wait_for_slot_idle(
        self,
        *,
        grace_seconds: float = 10.0,
        poll_interval: float = 0.2,
    ) -> tuple[bool, float]:
        """Poll GET /slots until all slots report is_processing=False within grace_seconds."""
        t0 = time.monotonic()
        deadline = t0 + max(0.1, grace_seconds)
        while True:
            if not self.is_running():
                return False, time.monotonic() - t0
            try:
                slots = self.client.slots(timeout=min(2.0, max(0.3, deadline - time.monotonic())))
                if slots and all(not bool(s.get("is_processing", False)) for s in slots):
                    return True, time.monotonic() - t0
            except Exception:
                pass
            if time.monotonic() >= deadline:
                return False, time.monotonic() - t0
            time.sleep(min(poll_interval, max(0.01, deadline - time.monotonic())))

    def ensure_slot_released_or_restart(
        self,
        *,
        grace_seconds: float = 10.0,
        budget: RuntimeBudget | None = None,
        allow_restart: bool = True,
    ) -> SlotRecoveryResult:
        """Verify server-side slot release after cancel/deadline; restart ONLY if release fails."""
        idle, waited = self.wait_for_slot_idle(grace_seconds=grace_seconds)
        if idle:
            return SlotRecoveryResult(
                slot_idle=True,
                restarted_server=False,
                wait_seconds=round(waited, 3),
            )
        if not allow_restart:
            return SlotRecoveryResult(
                slot_idle=False,
                restarted_server=False,
                wait_seconds=round(waited, 3),
                error="Slot remained busy after grace interval and restart was disabled",
            )
        if budget is not None and budget.work_deadline_expired():
            self.stop(drain_seconds=min(5.0, budget.bound_cleanup_timeout(5.0)))
            return SlotRecoveryResult(
                slot_idle=False,
                restarted_server=False,
                wait_seconds=round(waited, 3),
                error="Slot remained busy after grace interval and runtime work deadline expired",
            )
        try:
            self.stop(drain_seconds=10.0)
            self.start(budget=budget)
            return SlotRecoveryResult(
                slot_idle=True,
                restarted_server=True,
                wait_seconds=round(waited, 3),
            )
        except Exception as exc:
            return SlotRecoveryResult(
                slot_idle=False,
                restarted_server=True,
                wait_seconds=round(waited, 3),
                error=f"Server restart failed after slot failed to release: {exc}",
            )

    def stop(self, *, drain_seconds: float = 15.0) -> None:
        """Terminate the llama-server process group cleanly within a bounded drain period."""
        proc = self._proc
        self._proc = None
        if self.resource_monitor is not None:
            self.resource_monitor.set_server_pid(None)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=max(0.5, drain_seconds))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass

        if self._log_thread is not None:
            self._log_thread.join(timeout=2.0)
            self._log_thread = None

        with self._log_lock:
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                except OSError:
                    pass
                self._log_fh = None
