"""Top-level V1-V3 runtime supervisor with presets, live serving, monotonic deadlines, and Colab release."""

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
from ablitcolab.experiments import run_v2_experiment_suite
from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    LlamaCppPin,
    ModelManifest,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import ResourceMonitor, redact_secrets
from ablitcolab.orchestrator import (
    OrchestratorBudget,
    ReviewOrchestrator,
    SourceSnapshot,
    make_http_worker,
)
from ablitcolab.preflight import (
    DownloadResult,
    PreflightReport,
    build_pinned_llama_server,
    download_model_shards,
    run_preflight,
    verify_hf_gated_access,
    verify_llama_server_binary,
)
from ablitcolab.presets import WorkflowPreset, get_preset
from ablitcolab.qualification import run_v1_qualification
from ablitcolab.replicas import (
    ReplicaPool,
    ReplicaRouterServer,
    run_v3_27b_topology_acceptance,
)
from ablitcolab.server import LlamaServerManager
from ablitcolab.session import DEFAULT_IDLE_TIMEOUT_SECONDS, InteractiveSession
from ablitcolab.storage import DurableWriter, PublishVerification, StorageLayout
from ablitcolab.subagent import (
    DriveMailboxBackend,
    GoogleDriveRestV3Backend,
    LocalFilesystemMailboxBackend,
    MailboxFolders,
    SubagentWorker,
)
from ablitcolab.tunnel import (
    CloudflaredTunnel,
    LiveServeSupervisor,
    format_live_connection_banner,
    generate_session_api_key,
)


VALID_V1_MODES: tuple[str, ...] = ("setup", "batch", "session", "qualify", "accept", "preflight")
VALID_MODES: tuple[str, ...] = (
    *VALID_V1_MODES,
    "serve",
    "serve_replicas",
    "subagent",
    "orchestrator",
    "v2_experiments",
    "v3_27b_acceptance",
)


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
    # Live set-and-forget / V2 / V3 fields
    preset_name: str | None = None
    exposure: str = "none"  # "cloudflared" | "local_ssh" | "none"
    replica_count: int = 1
    router_port: int = 8089
    print_connection_banner: bool = True
    cloudflared_bin: Path = Path("/content/bin/cloudflared")
    subagent_mailbox_dir: Path | None = None
    subagent_folders: MailboxFolders | None = None
    subagent_drive_id: str | None = None
    subagent_warm_idle_seconds: float = 300.0
    orchestrator_source_paths: tuple[str, ...] = ()
    orchestrator_test_results_path: Path | None = None
    orchestrator_workflow_id: str | None = None
    v3_context_ladder: tuple[int, ...] = (65_536,)

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        *,
        drive_root: str | Path = "/content/drive/MyDrive/colab_llm",
        model_root: str | Path = "/content/models",
        llama_server_path: str | Path = "/content/bin/llama-server",
        port: int = 8081,
        router_port: int = 8089,
        exposure: str | None = None,
        reasoning_effort: str | None = None,
        budget_hours: float | None = None,
        cleanup_reserve_minutes: float = 5.0,
        idle_timeout_minutes: float | None = None,
        auto_build_server: bool = True,
        cuda_arch: str = "80",
        auto_release_runtime: bool | None = None,
        require_a100_80gb: bool | None = None,
        ctx_size: int | None = None,
        enable_mtp: bool | None = None,
        api_key: str | None = None,
        initial_compute_units: float | None = None,
        displayed_cu_rate_per_hour: float | None = None,
        v3_context_ladder: tuple[int, ...] = (65_536,),
        orchestrator_source_paths: tuple[str, ...] = (),
        orchestrator_test_results_path: str | Path | None = None,
        orchestrator_workflow_id: str | None = None,
        subagent_mailbox_dir: str | Path | None = None,
        subagent_folders: MailboxFolders | None = None,
        subagent_drive_id: str | None = None,
        skip_hub_check: bool = False,
        min_host_ram_gib: float = 48.0,
    ) -> "RunConfig":
        preset: WorkflowPreset = get_preset(preset_name)
        eff_exposure = exposure if exposure is not None else preset.exposure
        eff_effort = (
            None
            if not reasoning_effort or reasoning_effort == "preset_default"
            else reasoning_effort
        )
        eff_api_key = api_key
        if eff_api_key is None and preset.mode in ("serve", "serve_replicas") and eff_exposure == "cloudflared":
            eff_api_key = generate_session_api_key()

        profile = preset.build_profile(
            port=port,
            api_key=eff_api_key,
            ctx_size_override=ctx_size,
            reasoning_effort_override=eff_effort,
            enable_mtp_override=enable_mtp,
        )
        eff_include_mtp = preset.include_mtp_download or profile.enable_mtp
        eff_budget_h = budget_hours if budget_hours is not None else preset.budget_hours
        eff_idle_m = idle_timeout_minutes if idle_timeout_minutes is not None else preset.idle_timeout_minutes
        eff_release = auto_release_runtime if auto_release_runtime is not None else preset.auto_release_runtime
        eff_a100 = require_a100_80gb if require_a100_80gb is not None else preset.require_a100_80gb

        return cls(
            mode=preset.mode,
            drive_root=Path(drive_root),
            model_dir=Path(model_root) / preset.model_dir_name,
            llama_server_path=Path(llama_server_path),
            manifest=preset.manifest,
            profile=profile,
            budget_seconds=float(eff_budget_h) * 3600.0,
            cleanup_reserve_seconds=float(cleanup_reserve_minutes) * 60.0,
            include_mtp_download=eff_include_mtp,
            auto_build_server=auto_build_server,
            cuda_arch=cuda_arch,
            require_a100_80gb=eff_a100,
            min_host_ram_gib=min_host_ram_gib,
            skip_hub_check=skip_hub_check,
            auto_release_runtime=eff_release,
            initial_compute_units=initial_compute_units,
            displayed_cu_rate_per_hour=displayed_cu_rate_per_hour,
            idle_timeout_seconds=float(eff_idle_m) * 60.0,
            preset_name=preset.name,
            exposure=eff_exposure,
            replica_count=preset.replica_count,
            router_port=router_port,
            subagent_mailbox_dir=Path(subagent_mailbox_dir) if subagent_mailbox_dir else None,
            subagent_folders=subagent_folders,
            subagent_drive_id=subagent_drive_id,
            subagent_warm_idle_seconds=float(eff_idle_m) * 60.0,
            orchestrator_source_paths=tuple(orchestrator_source_paths),
            orchestrator_test_results_path=(
                Path(orchestrator_test_results_path) if orchestrator_test_results_path else None
            ),
            orchestrator_workflow_id=orchestrator_workflow_id,
            v3_context_ladder=v3_context_ladder,
        )


class V1Runner:
    """Lifecycle supervisor enforcing V1-V3 startup, preflight, execution, summary publication, and release."""

    def __init__(
        self,
        config: RunConfig,
        *,
        budget: RuntimeBudget | None = None,
        writer: DurableWriter | None = None,
        release_hook: Callable[[], ReleaseOutcome] | None = None,
        downloader: Callable[..., str] | None = None,
        hf_api: Any | None = None,
        tunnel_factory: Callable[[str], CloudflaredTunnel] | None = None,
        mailbox_backend: DriveMailboxBackend | None = None,
    ) -> None:
        if config.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {config.mode!r}; expected one of {VALID_MODES}")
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
        self._tunnel_factory = tunnel_factory
        self._mailbox_backend = mailbox_backend
        self.server: LlamaServerManager | None = None
        self.replica_pool: ReplicaPool | None = None
        self.replica_router: ReplicaRouterServer | None = None
        self.live_supervisor: LiveServeSupervisor | None = None
        self._active_summary: dict[str, Any] | None = None
        self._active_session: InteractiveSession | None = None

    def _publish_status(self, status: str, details: dict[str, Any] | None = None) -> PublishVerification:
        payload = {
            "run_id": self.run_id,
            "mode": self.config.mode,
            "preset": self.config.preset_name,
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

    def _provision_preflight_and_download(
        self,
        summary: dict[str, Any],
    ) -> tuple[Path, PreflightReport, ModelManifest, DownloadResult] | None:
        """Shared preflight -> download pipeline. Returns None if failed (updating summary)."""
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
            return None

        if self.config.mode == "preflight":
            summary["exit_reason"] = "preflight_passed"
            self._publish_status("preflight_passed")
            return None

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
            return None

        return server_bin, pf, effective_manifest, dl

    def _start_live_backend_and_supervisor(
        self,
        *,
        server_bin: Path,
        dl: DownloadResult,
        summary: dict[str, Any],
        on_watchdog_stop: Callable[[str], None] | None = None,
    ) -> LiveServeSupervisor:
        """Start single-server or V3 replica-router backend + LiveServeSupervisor."""
        api_key = self.config.profile.api_key
        if not api_key and self.config.exposure == "cloudflared":
            api_key = generate_session_api_key()
        eff_profile = self.config.profile.with_changes(api_key=api_key)
        model_id = eff_profile.model_alias or Path(dl.primary_shard_path).name

        if self.config.mode == "serve_replicas":
            self._publish_status("starting_replica_pool")
            self.replica_pool = ReplicaPool.homogeneous(
                binary_path=server_bin,
                model_path=dl.primary_shard_path,
                base_profile=eff_profile,
                replica_count=max(2, self.config.replica_count),
                log_dir=self.layout.run_dir(self.run_id),
                resource_monitor=self.resource_monitor,
            )
            rep_map = self.replica_pool.start_all(budget=self.budget)
            self.replica_router = ReplicaRouterServer(
                self.replica_pool,
                host=eff_profile.host,
                port=self.config.router_port,
                api_key=api_key,
                model_alias=model_id,
            )
            local_url = self.replica_router.start()
            summary["server_readiness"] = {
                "router_base_url": local_url,
                "replicas": {k: v.to_dict() for k, v in rep_map.items()},
            }
            eff_replicas = len(self.replica_pool.specs)
            eff_slots = sum(s.profile.n_slots for s in self.replica_pool.specs)
        else:
            self._publish_status("starting_server")
            self.server = LlamaServerManager(
                binary_path=server_bin,
                target_shard1_path=dl.primary_shard_path,
                profile=eff_profile,
                draft_path=dl.mtp_draft_path if eff_profile.enable_mtp else None,
                log_file=self.layout.run_dir(self.run_id) / "server.log",
                resource_monitor=self.resource_monitor,
            )
            readiness = self.server.start(budget=self.budget)
            summary["server_readiness"] = readiness.to_dict()
            local_url = eff_profile.base_url
            eff_replicas = 1
            eff_slots = readiness.total_slots

        supervisor = LiveServeSupervisor(
            run_id=self.run_id,
            preset_name=self.config.preset_name or self.config.mode,
            local_base_url=local_url,
            api_key=api_key or "ablit-local",
            model_id=model_id,
            context_window=eff_profile.ctx_size,
            n_slots=eff_slots,
            replica_count=eff_replicas,
            enable_mtp=eff_profile.enable_mtp,
            exposure=self.config.exposure,
            budget=self.budget,
            idle_timeout_seconds=self.config.idle_timeout_seconds,
            endpoint_file_path=self.layout.live_endpoint_path,
            cloudflared_bin=self.config.cloudflared_bin,
            drive_cache_dir=self.layout.bin_dir,
            tunnel_factory=self._tunnel_factory,
            on_shutdown=on_watchdog_stop,
        )
        ep = supervisor.start()
        self.live_supervisor = supervisor
        self._publish_status("live_ready", ep.to_safe_dict())

        if self.config.print_connection_banner:
            print(
                format_live_connection_banner(
                    record=ep,
                    api_key=api_key or "ablit-local",
                    endpoint_file_path=self.layout.live_endpoint_path,
                    idle_timeout_minutes=self.config.idle_timeout_seconds / 60.0,
                    budget_remaining_minutes=self.budget.remaining_work_seconds() / 60.0,
                )
            )
        return supervisor

    def run(
        self,
        *,
        session_callback: Callable[[InteractiveSession], None] | None = None,
    ) -> dict[str, Any]:
        """Run the configured V1/V2/V3 mode with guaranteed outer cleanup and runtime release."""
        summary = self._init_summary()
        self.resource_monitor.start()
        try:
            self.layout.ensure_dirs()
            self._publish_status("starting")

            # Batch mode snapshots pending/ BEFORE any model provisioning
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

            # Cheap-runtime setup mode (T4/L4)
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

            provisioned = self._provision_preflight_and_download(summary)
            if provisioned is None:
                return summary
            server_bin, pf, effective_manifest, dl = provisioned
            build_id = (pf.binary.build_id if pf.binary else None) or self.config.pin.upstream_tag

            # Modes that manage their own server launches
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

            if self.config.mode == "v2_experiments":
                self._publish_status("running_v2_experiments")
                exp_res = run_v2_experiment_suite(
                    binary_path=server_bin,
                    model_path=dl.primary_shard_path,
                    base_profile=self.config.profile,
                    budget=self.budget,
                    cold_transfer_seconds=dl.download_time_seconds or 276.6,
                    cu_rate_per_hour=self.config.displayed_cu_rate_per_hour or 11.77,
                    log_dir=self.layout.run_dir(self.run_id),
                    resource_monitor=self.resource_monitor,
                )
                summary["mode_result"] = exp_res
                summary["exit_reason"] = (
                    "experiments_passed" if exp_res.get("all_passed") else "experiments_failed"
                )
                self.writer.write_json_verified(
                    self.layout.run_dir(self.run_id) / "v2_experiments.json",
                    exp_res,
                    deadline_monotonic=self.budget.total_deadline_monotonic,
                )
                return summary

            if self.config.mode == "v3_27b_acceptance":
                self._publish_status("running_v3_27b_acceptance")
                v3_rep = run_v3_27b_topology_acceptance(
                    binary_path=server_bin,
                    model_path=dl.primary_shard_path,
                    base_profile=self.config.profile,
                    budget=self.budget,
                    context_ladder=self.config.v3_context_ladder,
                    log_dir=self.layout.run_dir(self.run_id),
                    resource_monitor=self.resource_monitor,
                    compute_units=self.compute_units,
                )
                summary["mode_result"] = v3_rep.to_dict()
                summary["exit_reason"] = (
                    "v3_acceptance_passed" if v3_rep.all_passed else "v3_acceptance_failed"
                )
                self.writer.write_json_verified(
                    self.layout.run_dir(self.run_id) / "v3_27b_acceptance.json",
                    v3_rep.to_dict(),
                    deadline_monotonic=self.budget.total_deadline_monotonic,
                )
                return summary

            if self.config.mode in ("serve", "serve_replicas"):
                supervisor = self._start_live_backend_and_supervisor(
                    server_bin=server_bin,
                    dl=dl,
                    summary=summary,
                )
                stop_reason = supervisor.wait()
                summary["mode_result"] = supervisor.status_snapshot()
                summary["exit_reason"] = stop_reason
                return summary

            # Launch single-slot/configured server for batch / session / accept / subagent / orchestrator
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
                    os_cache_state_label="unknown",
                )
                summary["mode_result"] = acc.to_dict()
                summary["exit_reason"] = "acceptance_passed" if acc.all_passed else "acceptance_failed"
                summary["compute_units"] = acc.compute_units
                self.writer.write_json_verified(
                    self.layout.run_dir(self.run_id) / "acceptance.json",
                    acc.to_dict(),
                    deadline_monotonic=self.budget.total_deadline_monotonic,
                )

            elif self.config.mode == "subagent":
                backend: DriveMailboxBackend
                folders: MailboxFolders
                if self._mailbox_backend is not None:
                    backend = self._mailbox_backend
                    if self.config.subagent_folders is None:
                        assert isinstance(backend, LocalFilesystemMailboxBackend)
                        folders = backend.ensure_default_folders()
                    else:
                        folders = self.config.subagent_folders
                elif self.config.subagent_folders is not None and self.config.subagent_mailbox_dir is None:
                    backend = GoogleDriveRestV3Backend.from_secret_or_env(
                        drive_id=self.config.subagent_drive_id
                    )
                    folders = self.config.subagent_folders
                else:
                    local_mb = LocalFilesystemMailboxBackend(
                        self.config.subagent_mailbox_dir or (self.layout.subagent_dir / "mailbox")
                    )
                    backend = local_mb
                    folders = self.config.subagent_folders or local_mb.ensure_default_folders()

                worker = SubagentWorker(
                    backend=backend,
                    folders=folders,
                    server=self.server,
                    manifest=effective_manifest,
                    llama_build_id=build_id,
                    profile=self.config.profile,
                    worker_run_id=self.run_id,
                    cursor_path=self.layout.subagent_dir / "cursor.json",
                    budget=self.budget,
                    warm_idle_seconds=self.config.subagent_warm_idle_seconds,
                    cancel_token=self.cancel_token,
                )
                sub_summary = worker.run()
                summary["mode_result"] = sub_summary.to_dict()
                summary["exit_reason"] = sub_summary.exit_reason
                self.writer.write_json_verified(
                    self.layout.run_dir(self.run_id) / "subagent.json",
                    sub_summary.to_dict(),
                    deadline_monotonic=self.budget.total_deadline_monotonic,
                )

            elif self.config.mode == "orchestrator":
                if not self.config.orchestrator_source_paths:
                    raise ValueError("orchestrator mode requires at least one source path")
                wf_id = self.config.orchestrator_workflow_id or f"review_{self.run_id}"
                snap = SourceSnapshot.from_paths(
                    source_paths=list(self.config.orchestrator_source_paths),
                    test_results_path=self.config.orchestrator_test_results_path,
                )
                orch = ReviewOrchestrator(
                    workflow_id=wf_id,
                    checkpoint_dir=self.layout.orchestrator_run_dir(wf_id),
                    worker=make_http_worker(
                        self.server.client,
                        model=self.config.profile.model_alias or "default",
                        cancel_token=self.cancel_token,
                    ),
                    budget=OrchestratorBudget(
                        max_wall_seconds=max(30.0, self.budget.remaining_work_seconds()),
                    ),
                    cancel_token=self.cancel_token,
                    writer=self.writer,
                )
                orch_state = orch.run(snap)
                summary["mode_result"] = orch_state
                summary["exit_reason"] = str(orch_state.get("status") or "completed")
                self.writer.write_json_verified(
                    self.layout.run_dir(self.run_id) / "orchestrator.json",
                    orch_state,
                    deadline_monotonic=self.budget.total_deadline_monotonic,
                )

            return summary

        except Exception as exc:
            summary["exit_reason"] = f"error:{type(exc).__name__}"
            summary["failures"].append({"stage": "runtime", "error": f"{type(exc).__name__}: {exc}"})
            return summary

        finally:
            self._finalize_summary_and_release(summary)

    def start_live_serve(self) -> tuple[LiveServeSupervisor | None, dict[str, Any]]:
        """Non-blocking live serve launcher for Colab notebooks (paired with finish_live_serve)."""
        summary = self._init_summary()
        self._active_summary = summary
        self.resource_monitor.start()
        try:
            self.layout.ensure_dirs()
            self._publish_status("starting")
            provisioned = self._provision_preflight_and_download(summary)
            if provisioned is None:
                self._finalize_summary_and_release(summary)
                return None, summary
            server_bin, _pf, _eff_manifest, dl = provisioned
            supervisor = self._start_live_backend_and_supervisor(
                server_bin=server_bin,
                dl=dl,
                summary=summary,
                on_watchdog_stop=lambda reason: self.finish_live_serve(reason),
            )
            return supervisor, summary
        except Exception as exc:
            summary["exit_reason"] = f"error:{type(exc).__name__}"
            summary["failures"].append({"stage": "runtime", "error": f"{type(exc).__name__}: {exc}"})
            self._finalize_summary_and_release(summary)
            return None, summary

    def finish_live_serve(self, reason: str = "user_stop") -> dict[str, Any]:
        """Tear down live tunnel + server/replicas, publish summary, and attempt runtime release."""
        summary = self._active_summary or self._init_summary()
        if self.live_supervisor is not None:
            summary["mode_result"] = self.live_supervisor.status_snapshot()
        summary["exit_reason"] = reason
        self._finalize_summary_and_release(summary)
        return summary

    def start_interactive_session(self) -> tuple[InteractiveSession | None, dict[str, Any]]:
        """Start preflight -> download -> server -> InteractiveSession without blocking the notebook kernel."""
        summary = self._init_summary()
        self._active_summary = summary
        self._active_session = None
        self.resource_monitor.start()

        try:
            self.layout.ensure_dirs()
            self._publish_status("starting")

            provisioned = self._provision_preflight_and_download(summary)
            if provisioned is None:
                self._finalize_summary_and_release(summary)
                return None, summary
            server_bin, pf, effective_manifest, dl = provisioned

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
        summary = self._active_summary or self._init_summary()
        session = self._active_session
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
            "preset": self.config.preset_name,
            "started_at_utc": self.budget.started_at_utc,
            "finished_at_utc": None,
            "exit_reason": "in_progress",
            "effective_config": redact_secrets(
                {
                    "drive_root": str(self.config.drive_root),
                    "model_dir": str(self.config.model_dir),
                    "llama_server_path": str(self.config.llama_server_path),
                    "exposure": self.config.exposure,
                    "replica_count": self.config.replica_count,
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
        if getattr(self, "_finalized", False):
            return
        self._finalized = True

        try:
            self.cancel_token.cancel("runtime_shutdown")
        except Exception:
            pass

        if self.live_supervisor is not None:
            try:
                sup = self.live_supervisor
                self.live_supervisor = None
                sup.request_stop(summary.get("exit_reason") or "runtime_shutdown")
            except Exception as exc:
                summary["failures"].append({"stage": "live_supervisor_stop", "error": str(exc)})

        if self.replica_router is not None:
            try:
                self.replica_router.stop()
            except Exception as exc:
                summary["failures"].append({"stage": "replica_router_stop", "error": str(exc)})
            finally:
                self.replica_router = None

        if self.replica_pool is not None:
            try:
                self.replica_pool.stop_all(drain_seconds=5.0)
            except Exception as exc:
                summary["failures"].append({"stage": "replica_pool_stop", "error": str(exc)})
            finally:
                self.replica_pool = None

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


AblitRunner = V1Runner
