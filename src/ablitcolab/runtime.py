"""Top-level V1 orchestrator with monotonic deadline enforcement, run summaries, and Colab runtime release."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any, Callable
import uuid

from ablitcolab.acceptance import run_v1_acceptance_suite
from ablitcolab.batch import BatchRunner, snapshot_pending_files
from ablitcolab.client import CancellationToken
from ablitcolab.deadline import ComputeUnitTracker, RuntimeBudget, utc_now_iso
from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    LlamaCppPin,
    ModelManifest,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import ResourceMonitor, redact_secrets
from ablitcolab.preflight import (
    DownloadResult,
    PreflightReport,
    build_pinned_llama_server,
    download_model_shards,
    run_preflight,
    verify_hf_gated_access,
    verify_llama_server_binary,
)
from ablitcolab.qualification import run_v1_qualification
from ablitcolab.server import LlamaServerManager
from ablitcolab.session import DEFAULT_IDLE_TIMEOUT_SECONDS, InteractiveSession
from ablitcolab.storage import DurableWriter, PublishVerification, StorageLayout


VALID_V1_MODES: tuple[str, ...] = ("setup", "batch", "session", "qualify", "accept", "preflight")


def new_run_id(mode: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{mode}_{stamp}_{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class ReleaseOutcome:
    attempted: bool
    status: str  # "released" | "dry_run" | "skipped_non_colab" | "disabled" | "unknown"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def release_colab_runtime(*, enabled: bool = True, dry_run: bool = False) -> ReleaseOutcome:
    """Attempt Colab runtime release via google.colab.runtime.unassign().

    Never raises; records unconfirmed release errors as status='unknown'.
    """
    if not enabled:
        return ReleaseOutcome(attempted=False, status="disabled")
    if dry_run:
        return ReleaseOutcome(attempted=True, status="dry_run")
    try:
        from google.colab import runtime as colab_runtime  # type: ignore[import-not-found]
    except ImportError:
        return ReleaseOutcome(
            attempted=False,
            status="skipped_non_colab",
            error="google.colab.runtime is not available in this environment",
        )
    try:
        colab_runtime.unassign()
        return ReleaseOutcome(attempted=True, status="released")
    except Exception as exc:
        return ReleaseOutcome(
            attempted=True,
            status="unknown",
            error=f"runtime.unassign() raised {type(exc).__name__}: {exc}",
        )


@dataclass
class RunConfig:
    mode: str
    drive_root: Path
    model_dir: Path
    llama_server_path: Path
    manifest: ModelManifest = BASELINE_MODEL_MANIFEST
    pin: LlamaCppPin = LLAMA_CPP_PIN
    profile: ServingProfile = field(default_factory=ServingProfile)
    budget_seconds: float = 7200.0
    cleanup_reserve_seconds: float = 300.0
    drain_seconds: float = 30.0
    include_mtp_download: bool = True
    auto_build_server: bool = False
    cuda_arch: str = "80"
    require_a100_80gb: bool = True
    min_host_ram_gib: float = 48.0
    hf_token: str | None = None
    skip_hub_check: bool = False
    verify_sha256: bool = False
    auto_release_runtime: bool = False
    dry_run_release: bool = False
    initial_compute_units: float | None = None
    displayed_cu_rate_per_hour: float | None = None
    idle_timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_SECONDS
    resume_session_id: str | None = None
    retry_failed_batch: bool = False
    qualification_repeats: int = 3
    qualification_compare_kv: bool = False
    target_fill_fraction: float = 0.96


class V1Runner:
    """Lifecycle supervisor enforcing V1 startup, preflight, execution, summary publication, and cleanup."""

    def __init__(
        self,
        config: RunConfig,
        *,
        budget: RuntimeBudget | None = None,
        writer: DurableWriter | None = None,
        release_hook: Callable[[], ReleaseOutcome] | None = None,
        downloader: Callable[..., str] | None = None,
        hf_api: Any | None = None,
    ) -> None:
        if config.mode not in VALID_V1_MODES:
            raise ValueError(f"Unsupported mode {config.mode!r}; expected one of {VALID_V1_MODES}")
        self.config = config
        self.run_id = new_run_id(config.mode)
        self.budget = budget or RuntimeBudget(
            total_budget_seconds=config.budget_seconds,
            cleanup_reserve_seconds=config.cleanup_reserve_seconds,
            drain_seconds=config.drain_seconds,
        )
        self.layout = StorageLayout(config.drive_root)
        self.writer = writer or DurableWriter()
        self.compute_units = ComputeUnitTracker(
            initial_balance=config.initial_compute_units,
            displayed_rate_per_hour=config.displayed_cu_rate_per_hour,
        )
        self.resource_monitor = ResourceMonitor(interval_seconds=1.0)
        self.cancel_token = CancellationToken()
        self._release_hook = release_hook
        self._downloader = downloader
        self._hf_api = hf_api
        self.server: LlamaServerManager | None = None

    def _publish_status(self, status: str, details: dict[str, Any] | None = None) -> PublishVerification:
        payload = {
            "run_id": self.run_id,
            "mode": self.config.mode,
            "status": status,
            "updated_at_utc": utc_now_iso(),
            "budget": self.budget.to_dict(),
            "details": redact_secrets(details or {}),
        }
        return self.writer.write_json_verified(
            self.layout.run_dir(self.run_id) / "status.json",
            payload,
            deadline_monotonic=self.budget.total_deadline_monotonic,
        )

    def _attempt_release(self) -> ReleaseOutcome:
        if self._release_hook is not None:
            try:
                return self._release_hook()
            except Exception as exc:
                return ReleaseOutcome(attempted=True, status="unknown", error=str(exc))
        return release_colab_runtime(
            enabled=self.config.auto_release_runtime,
            dry_run=self.config.dry_run_release,
        )

    def run(
        self,
        *,
        session_callback: Callable[[InteractiveSession], None] | None = None,
    ) -> dict[str, Any]:
        """Run the configured V1 mode with guaranteed outer cleanup and runtime release attempt."""
        summary: dict[str, Any] = {
            "run_id": self.run_id,
            "mode": self.config.mode,
            "started_at_utc": self.budget.started_at_utc,
            "finished_at_utc": None,
            "exit_reason": "in_progress",
            "effective_config": redact_secrets(
                {
                    "drive_root": str(self.config.drive_root),
                    "model_dir": str(self.config.model_dir),
                    "llama_server_path": str(self.config.llama_server_path),
                    "manifest": self.config.manifest.to_dict(include_mtp=self.config.include_mtp_download),
                    "llama_cpp_pin": self.config.pin.to_dict(),
                    "serving_profile": self.config.profile.to_dict(),
                }
            ),
            "preflight": None,
            "download": None,
            "server_readiness": None,
            "mode_result": None,
            "failures": [],
            "resource_high_water_marks": "unavailable",
            "compute_units": self.compute_units.to_dict(),
            "publication_status": "unknown",
            "release_outcome": None,
        }

        self.resource_monitor.start()
        try:
            self.layout.ensure_dirs()
            self._publish_status("starting")

            # Step 2 (Design Doc): In batch mode, snapshot pending job IDs BEFORE model provisioning.
            batch_snapshot = None
            if self.config.mode == "batch":
                batch_snapshot = snapshot_pending_files(self.layout)
                if batch_snapshot.is_empty:
                    summary["exit_reason"] = "empty_batch"
                    summary["mode_result"] = {
                        "snapshot_file_count": 0,
                        "note": "Exited before binary/model provisioning because pending/ snapshot was empty.",
                    }
                    self._publish_status("empty_batch", summary["mode_result"])
                    return summary

            # Cheap-runtime setup mode (T4/L4): build & cache sm_80 binary to Drive + verify gated HF access,
            # without requiring an A100 or downloading the 101.6 GB model weights.
            if self.config.mode == "setup":
                self._publish_status("building_server_for_setup")
                server_bin = self.config.llama_server_path
                if self.config.auto_build_server:
                    server_bin = build_pinned_llama_server(
                        server_bin.parent,
                        pin=self.config.pin,
                        cuda_arch=self.config.cuda_arch,
                        drive_cache_dir=self.layout.bin_dir,
                        budget=self.budget,
                    )
                bin_check = verify_llama_server_binary(server_bin, pin=self.config.pin)
                hub_check = (
                    None
                    if self.config.skip_hub_check
                    else verify_hf_gated_access(
                        manifest=self.config.manifest,
                        include_mtp=self.config.include_mtp_download,
                        token=self.config.hf_token,
                        hf_api=self._hf_api,
                    )
                )
                summary["mode_result"] = {
                    "drive_root": str(self.layout.root),
                    "drive_bin_cache": str(self.layout.bin_dir / self.config.pin.build_key),
                    "cuda_arch": self.config.cuda_arch,
                    "binary": bin_check.to_dict(),
                    "hub": hub_check.to_dict() if hub_check is not None else "skipped",
                    "weights_downloaded": False,
                }
                if not bin_check.ok:
                    summary["exit_reason"] = "setup_failed:binary_mismatch"
                    summary["failures"].append({"stage": "setup_binary", "message": bin_check.error})
                elif hub_check is not None and not hub_check.ok:
                    summary["exit_reason"] = "setup_failed:hub_access_failed"
                    summary["failures"].append({"stage": "setup_hub", "message": hub_check.error})
                else:
                    summary["exit_reason"] = "setup_passed"
                self._publish_status(summary["exit_reason"], summary["mode_result"])
                return summary

            # Step 3: Optionally build/fetch cached pinned CUDA binary if auto_build_server=True
            server_bin = self.config.llama_server_path
            if self.config.auto_build_server:
                server_bin = build_pinned_llama_server(
                    server_bin.parent,
                    pin=self.config.pin,
                    cuda_arch=self.config.cuda_arch,
                    drive_cache_dir=self.layout.bin_dir,
                    budget=self.budget,
                )

            # Step 3b: Strict preflight BEFORE downloading any weight shard
            pf: PreflightReport = run_preflight(
                model_dir=self.config.model_dir,
                llama_server_path=server_bin,
                manifest=self.config.manifest,
                pin=self.config.pin,
                include_mtp=self.config.include_mtp_download,
                require_a100_80gb=self.config.require_a100_80gb,
                min_host_ram_gib=self.config.min_host_ram_gib,
                hf_token=self.config.hf_token,
                hf_api=self._hf_api,
                skip_hub_check=self.config.skip_hub_check,
            )
            summary["preflight"] = pf.to_dict()
            self.writer.write_json_verified(
                self.layout.run_dir(self.run_id) / "preflight.json",
                pf.to_dict(),
                deadline_monotonic=self.budget.total_deadline_monotonic,
            )
            if not pf.ok:
                summary["exit_reason"] = f"preflight_failed:{pf.failure_code}"
                summary["failures"].append({"stage": "preflight", "code": pf.failure_code, "message": pf.failure_message})
                self._publish_status(summary["exit_reason"], {"failure_message": pf.failure_message})
                return summary

            if self.config.mode == "preflight":
                summary["exit_reason"] = "preflight_passed"
                self._publish_status("preflight_passed")
                return summary

            # Update manifest with authenticated Hub SHA256/Xet hashes when resolved
            effective_manifest = self.config.manifest
            if pf.hub is not None and pf.hub.resolved_files:
                by_name = {f.filename: f for f in pf.hub.resolved_files}
                updated_shards = tuple(by_name.get(s.filename, s) for s in effective_manifest.shards)
                updated_mtp = (
                    by_name.get(effective_manifest.mtp_draft.filename, effective_manifest.mtp_draft)
                    if effective_manifest.mtp_draft is not None
                    else None
                )
                effective_manifest = ModelManifest(
                    repo_id=effective_manifest.repo_id,
                    revision=effective_manifest.revision,
                    quant_name=effective_manifest.quant_name,
                    architecture=effective_manifest.architecture,
                    native_context_length=effective_manifest.native_context_length,
                    gated=effective_manifest.gated,
                    shards=updated_shards,
                    mtp_draft=updated_mtp,
                )
                summary["effective_config"]["manifest"] = effective_manifest.to_dict(
                    include_mtp=self.config.include_mtp_download
                )

            # Step 4: Download shards (bounded by remaining work deadline, Xet enabled)
            self._publish_status("downloading_weights")
            dl: DownloadResult = download_model_shards(
                self.config.model_dir,
                manifest=effective_manifest,
                include_mtp=self.config.include_mtp_download,
                hf_token=self.config.hf_token,
                budget=self.budget,
                verify_sha256=self.config.verify_sha256,
                downloader=self._downloader,
            )
            summary["download"] = dl.to_dict()
            if not dl.ok:
                summary["exit_reason"] = "download_failed"
                summary["failures"].append({"stage": "download", "message": dl.error})
                self._publish_status("download_failed", {"error": dl.error})
                return summary

            build_id = (pf.binary.build_id if pf.binary else None) or self.config.pin.upstream_tag

            # Mode dispatch: Qualify manages its own server launches across the ladder
            if self.config.mode == "qualify":
                self._publish_status("qualifying")
                qual = run_v1_qualification(
                    binary_path=server_bin,
                    target_shard1_path=dl.primary_shard_path,
                    draft_path=dl.mtp_draft_path,
                    base_profile=self.config.profile,
                    budget=self.budget,
                    log_dir=self.layout.run_dir(self.run_id),
                    resource_monitor=self.resource_monitor,
                    paired_repeats=self.config.qualification_repeats,
                    compare_kv_cache_types=self.config.qualification_compare_kv,
                    target_fill_fraction=self.config.target_fill_fraction,
                )
                summary["mode_result"] = qual.to_dict()
                summary["exit_reason"] = "qualified" if qual.qualified else "qualification_failed"
                self.writer.write_json_verified(
                    self.layout.run_dir(self.run_id) / "qualification.json",
                    qual.to_dict(),
                    deadline_monotonic=self.budget.total_deadline_monotonic,
                )
                return summary

            # Launch single-slot server for batch / session / accept modes
            self._publish_status("starting_server")
            self.server = LlamaServerManager(
                binary_path=server_bin,
                target_shard1_path=dl.primary_shard_path,
                profile=self.config.profile,
                draft_path=dl.mtp_draft_path if self.config.profile.enable_mtp else None,
                log_file=self.layout.run_dir(self.run_id) / "server.log",
                resource_monitor=self.resource_monitor,
            )
            readiness = self.server.start(budget=self.budget)
            summary["server_readiness"] = readiness.to_dict()
            self._publish_status(
                "ready",
                {
                    "effective_n_ctx_slot": readiness.effective_n_ctx_slot,
                    "model_load_time_seconds": readiness.model_load_time_seconds,
                    "speculative_enabled": readiness.speculative_enabled,
                },
            )

            if self.config.mode == "batch":
                assert batch_snapshot is not None
                runner = BatchRunner(
                    layout=self.layout,
                    writer=self.writer,
                    server=self.server,
                    manifest=effective_manifest,
                    llama_build_id=build_id,
                    profile=self.config.profile,
                    run_id=self.run_id,
                    budget=self.budget,
                    retry_failed=self.config.retry_failed_batch,
                    cancel_token=self.cancel_token,
                )
                batch_res = runner.run_snapshot(batch_snapshot)
                summary["mode_result"] = batch_res.to_dict()
                summary["exit_reason"] = batch_res.exit_reason
                summary["compute_units"] = self.compute_units.to_dict(
                    accepted_results=len(batch_res.completed_job_ids)
                )

            elif self.config.mode == "session":
                if self.config.resume_session_id:
                    session = InteractiveSession.resume(
                        session_id=self.config.resume_session_id,
                        layout=self.layout,
                        writer=self.writer,
                        server=self.server,
                        manifest=effective_manifest,
                        llama_build_id=build_id,
                        profile=self.config.profile,
                        budget=self.budget,
                        idle_timeout_seconds=self.config.idle_timeout_seconds,
                    )
                else:
                    session = InteractiveSession(
                        layout=self.layout,
                        writer=self.writer,
                        server=self.server,
                        manifest=effective_manifest,
                        llama_build_id=build_id,
                        profile=self.config.profile,
                        budget=self.budget,
                        sampling=SamplingConfig.thinking_defaults(),
                        idle_timeout_seconds=self.config.idle_timeout_seconds,
                    )
                    session.save(export_markdown=True)

                if session_callback is not None:
                    session_callback(session)
                summary["mode_result"] = {
                    "session_id": session.session_id,
                    "turn_count": len(session.turns),
                    "completed_turns": session.metadata.completed_turn_count,
                    "status": session.metadata.status,
                }
                summary["exit_reason"] = session.metadata.status

            elif self.config.mode == "accept":
                os_cache_label = "unknown" if dl.reused_files or dl.downloaded_files else "unknown"
                acc = run_v1_acceptance_suite(
                    run_id=self.run_id,
                    server=self.server,
                    preflight_report=pf.to_dict(),
                    manifest=effective_manifest,
                    llama_build_id=build_id,
                    budget=self.budget,
                    resource_monitor=self.resource_monitor,
                    compute_units=self.compute_units,
                    target_fill_fraction=self.config.target_fill_fraction,
                    os_cache_state_label=os_cache_label,
                )
                summary["mode_result"] = acc.to_dict()
                summary["exit_reason"] = "acceptance_passed" if acc.all_passed else "acceptance_failed"
                summary["compute_units"] = acc.compute_units
                self.writer.write_json_verified(
                    self.layout.run_dir(self.run_id) / "acceptance.json",
                    acc.to_dict(),
                    deadline_monotonic=self.budget.total_deadline_monotonic,
                )

            return summary

        except Exception as exc:
            summary["exit_reason"] = f"error:{type(exc).__name__}"
            summary["failures"].append({"stage": "runtime", "error": f"{type(exc).__name__}: {exc}"})
            return summary

        finally:
            self._finalize_summary_and_release(summary)

    def start_interactive_session(self) -> tuple[InteractiveSession | None, dict[str, Any]]:
        """Start preflight -> download -> server -> InteractiveSession without blocking the notebook kernel.

        If preflight, download, or startup fails, immediately runs full cleanup and release.
        When startup succeeds, call `finish_interactive_session(reason)` (automatically wired to
        the widget console's Exit button, 20-minute idle timer, and 2-hour deadline watchdog).
        """
        summary = self._init_summary()
        self._active_summary = summary
        self._active_session: InteractiveSession | None = None
        self.resource_monitor.start()

        try:
            self.layout.ensure_dirs()
            self._publish_status("starting")

            server_bin = self.config.llama_server_path
            if self.config.auto_build_server:
                server_bin = build_pinned_llama_server(
                    server_bin.parent,
                    pin=self.config.pin,
                    cuda_arch=self.config.cuda_arch,
                    drive_cache_dir=self.layout.bin_dir,
                    budget=self.budget,
                )

            pf: PreflightReport = run_preflight(
                model_dir=self.config.model_dir,
                llama_server_path=server_bin,
                manifest=self.config.manifest,
                pin=self.config.pin,
                include_mtp=self.config.include_mtp_download,
                require_a100_80gb=self.config.require_a100_80gb,
                min_host_ram_gib=self.config.min_host_ram_gib,
                hf_token=self.config.hf_token,
                hf_api=self._hf_api,
                skip_hub_check=self.config.skip_hub_check,
            )
            summary["preflight"] = pf.to_dict()
            self.writer.write_json_verified(
                self.layout.run_dir(self.run_id) / "preflight.json",
                pf.to_dict(),
                deadline_monotonic=self.budget.total_deadline_monotonic,
            )
            if not pf.ok:
                summary["exit_reason"] = f"preflight_failed:{pf.failure_code}"
                summary["failures"].append(
                    {"stage": "preflight", "code": pf.failure_code, "message": pf.failure_message}
                )
                self._publish_status(summary["exit_reason"], {"failure_message": pf.failure_message})
                self._finalize_summary_and_release(summary)
                return None, summary

            effective_manifest = self._merge_hub_hashes(self.config.manifest, pf)
            summary["effective_config"]["manifest"] = effective_manifest.to_dict(
                include_mtp=self.config.include_mtp_download
            )

            self._publish_status("downloading_weights")
            dl: DownloadResult = download_model_shards(
                self.config.model_dir,
                manifest=effective_manifest,
                include_mtp=self.config.include_mtp_download,
                hf_token=self.config.hf_token,
                budget=self.budget,
                verify_sha256=self.config.verify_sha256,
                downloader=self._downloader,
            )
            summary["download"] = dl.to_dict()
            if not dl.ok:
                summary["exit_reason"] = "download_failed"
                summary["failures"].append({"stage": "download", "message": dl.error})
                self._publish_status("download_failed", {"error": dl.error})
                self._finalize_summary_and_release(summary)
                return None, summary

            build_id = (pf.binary.build_id if pf.binary else None) or self.config.pin.upstream_tag
            self._publish_status("starting_server")
            self.server = LlamaServerManager(
                binary_path=server_bin,
                target_shard1_path=dl.primary_shard_path,
                profile=self.config.profile,
                draft_path=dl.mtp_draft_path if self.config.profile.enable_mtp else None,
                log_file=self.layout.run_dir(self.run_id) / "server.log",
                resource_monitor=self.resource_monitor,
            )
            readiness = self.server.start(budget=self.budget)
            summary["server_readiness"] = readiness.to_dict()
            self._publish_status(
                "ready",
                {
                    "effective_n_ctx_slot": readiness.effective_n_ctx_slot,
                    "model_load_time_seconds": readiness.model_load_time_seconds,
                    "speculative_enabled": readiness.speculative_enabled,
                },
            )

            if self.config.resume_session_id:
                session = InteractiveSession.resume(
                    session_id=self.config.resume_session_id,
                    layout=self.layout,
                    writer=self.writer,
                    server=self.server,
                    manifest=effective_manifest,
                    llama_build_id=build_id,
                    profile=self.config.profile,
                    budget=self.budget,
                    idle_timeout_seconds=self.config.idle_timeout_seconds,
                )
            else:
                session = InteractiveSession(
                    layout=self.layout,
                    writer=self.writer,
                    server=self.server,
                    manifest=effective_manifest,
                    llama_build_id=build_id,
                    profile=self.config.profile,
                    budget=self.budget,
                    sampling=SamplingConfig.thinking_defaults(),
                    idle_timeout_seconds=self.config.idle_timeout_seconds,
                )
                session.save(export_markdown=True)

            self._active_session = session
            return session, summary

        except Exception as exc:
            summary["exit_reason"] = f"error:{type(exc).__name__}"
            summary["failures"].append({"stage": "runtime", "error": f"{type(exc).__name__}: {exc}"})
            self._finalize_summary_and_release(summary)
            return None, summary

    def finish_interactive_session(self, reason: str = "user_exit") -> dict[str, Any]:
        """Flush active interactive session, stop server, write run summary, and attempt release."""
        summary = getattr(self, "_active_summary", None) or self._init_summary()
        session = getattr(self, "_active_session", None)
        if session is not None:
            try:
                if not session.is_exited:
                    session.exit(reason=reason)
                summary["mode_result"] = {
                    "session_id": session.session_id,
                    "turn_count": len(session.turns),
                    "completed_turns": session.metadata.completed_turn_count,
                    "status": session.metadata.status,
                }
            except Exception as exc:
                summary["failures"].append({"stage": "session_exit", "error": str(exc)})
            self._active_session = None
        summary["exit_reason"] = reason
        self._finalize_summary_and_release(summary)
        return summary

    def _init_summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": self.config.mode,
            "started_at_utc": self.budget.started_at_utc,
            "finished_at_utc": None,
            "exit_reason": "in_progress",
            "effective_config": redact_secrets(
                {
                    "drive_root": str(self.config.drive_root),
                    "model_dir": str(self.config.model_dir),
                    "llama_server_path": str(self.config.llama_server_path),
                    "manifest": self.config.manifest.to_dict(include_mtp=self.config.include_mtp_download),
                    "llama_cpp_pin": self.config.pin.to_dict(),
                    "serving_profile": self.config.profile.to_dict(),
                }
            ),
            "preflight": None,
            "download": None,
            "server_readiness": None,
            "mode_result": None,
            "failures": [],
            "resource_high_water_marks": "unavailable",
            "compute_units": self.compute_units.to_dict(),
            "publication_status": "unknown",
            "release_outcome": None,
        }

    @staticmethod
    def _merge_hub_hashes(manifest: ModelManifest, pf: PreflightReport) -> ModelManifest:
        if pf.hub is None or not pf.hub.resolved_files:
            return manifest
        by_name = {f.filename: f for f in pf.hub.resolved_files}
        updated_shards = tuple(by_name.get(s.filename, s) for s in manifest.shards)
        updated_mtp = (
            by_name.get(manifest.mtp_draft.filename, manifest.mtp_draft)
            if manifest.mtp_draft is not None
            else None
        )
        return ModelManifest(
            repo_id=manifest.repo_id,
            revision=manifest.revision,
            quant_name=manifest.quant_name,
            architecture=manifest.architecture,
            native_context_length=manifest.native_context_length,
            gated=manifest.gated,
            shards=updated_shards,
            mtp_draft=updated_mtp,
        )

    def _finalize_summary_and_release(self, summary: dict[str, Any]) -> None:
        # Outer cleanup block: ALWAYS stop server, attempt durable summary flush, and attempt runtime release
        # even if logging or Drive cleanup fails!
        try:
            self.cancel_token.cancel("runtime_shutdown")
        except Exception:
            pass

        if self.server is not None:
            try:
                drain = min(
                    self.config.drain_seconds,
                    max(2.0, self.budget.bound_cleanup_timeout(self.config.drain_seconds)),
                )
                self.server.stop(drain_seconds=drain)
            except Exception as exc:
                summary["failures"].append({"stage": "server_stop", "error": str(exc)})
            finally:
                self.server = None

        try:
            self.resource_monitor.record_once()
            self.resource_monitor.stop()
            summary["resource_high_water_marks"] = self.resource_monitor.summary()
        except Exception:
            summary["resource_high_water_marks"] = "unavailable"

        summary["finished_at_utc"] = utc_now_iso()
        summary["budget"] = self.budget.to_dict()

        try:
            pub = self.writer.write_json_verified(
                self.layout.run_dir(self.run_id) / "run_summary.json",
                summary,
                deadline_monotonic=self.budget.total_deadline_monotonic,
            )
            summary["publication_status"] = pub.status
            self._publish_status(
                summary["exit_reason"],
                {"publication_status": pub.status},
            )
        except Exception as exc:
            summary["publication_status"] = "unknown"
            summary["failures"].append({"stage": "summary_publish", "error": str(exc)})

        # Final outer release attempt runs even if every Drive write above failed!
        release_res = self._attempt_release()
        summary["release_outcome"] = release_res.to_dict()
        try:
            self.writer.write_json_verified(
                self.layout.run_dir(self.run_id) / "run_summary.json",
                summary,
                deadline_monotonic=self.budget.total_deadline_monotonic,
            )
        except Exception:
            pass
