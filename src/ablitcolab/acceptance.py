"""V1 Acceptance run harness implementing all 8 required verification tests from the design doc."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import statistics
import tempfile
import threading
import time
from typing import Any, Callable

from ablitcolab.batch import BatchRunner, snapshot_pending_files
from ablitcolab.client import CancellationToken
from ablitcolab.deadline import ComputeUnitTracker, RuntimeBudget, utc_now_iso
from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    QUALIFICATION_REASONING_EFFORT,
    ModelManifest,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import ResourceMonitor, compute_io_delta, sample_system_resources
from ablitcolab.preflight import run_preflight
from ablitcolab.qualification import (
    SMOKE_EXPECTED_TOKEN,
    build_near_limit_needle_messages,
    run_long_context_recall_fixture,
    run_smoke_fixture,
    run_tool_roundtrip_fixture,
)
from ablitcolab.server import LlamaServerManager
from ablitcolab.session import InteractiveSession
from ablitcolab.storage import DurableWriter, StorageLayout


@dataclass
class AcceptanceTestOutcome:
    name: str
    passed: bool
    wall_time_seconds: float
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AcceptanceSuiteReport:
    run_id: str
    started_at_utc: str
    finished_at_utc: str | None = None
    all_passed: bool = False
    accepted_results: int = 0
    tests: list[AcceptanceTestOutcome] = field(default_factory=list)
    metrics_summary: dict[str, Any] = field(default_factory=dict)
    compute_units: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "all_passed": self.all_passed,
            "accepted_results": self.accepted_results,
            "tests": [t.to_dict() for t in self.tests],
            "metrics_summary": self.metrics_summary,
            "compute_units": self.compute_units,
        }


def run_acceptance_empty_batch_and_failed_preflight(
    *,
    release_fn: Callable[[], dict[str, Any]],
) -> AcceptanceTestOutcome:
    """Acceptance Test 1: Empty batch and failed preflight.

    Pass condition: No weight download begins. The exit reason is visible and release
    is attempted even if status publication fails.
    """
    t0 = time.monotonic()
    downloads_attempted = 0
    release_attempts = 0

    def _tracked_release() -> dict[str, Any]:
        nonlocal release_attempts
        release_attempts += 1
        return release_fn()

    with tempfile.TemporaryDirectory(prefix="ablitcolab-acc1-") as tmp:
        root = Path(tmp)
        layout = StorageLayout(root / "colab_llm")
        layout.ensure_dirs()

        # 1a. Empty batch snapshot check exits before provisioning/download
        snap = snapshot_pending_files(layout)
        empty_ok = snap.is_empty

        # 1b. Failed preflight (missing binary) + simulated status-write Drive failure
        def _fail_write(_path: Path) -> None:
            raise OSError("Simulated Drive write failure during status publication")

        failing_writer = DurableWriter(verify_retries=1, verify_backoff_seconds=0.0, fault_injector=_fail_write)
        pf = run_preflight(
            model_dir=root / "models",
            llama_server_path=root / "nonexistent-llama-server",
            manifest=BASELINE_MODEL_MANIFEST,
            pin=LLAMA_CPP_PIN,
            require_a100_80gb=False,
            min_host_ram_gib=0.0,
            disk_runtime_overhead_bytes=0,
            disk_margin_bytes=0,
            disk_staging_bytes=0,
            skip_hub_check=True,
        )
        # Note: disk check may fail first on small test disks or binary check fails — either way preflight fails before download
        exit_reason = f"preflight_failed:{pf.failure_code}" if not pf.ok else "unexpected_pass"
        status_pub = None
        try:
            if not pf.ok:
                status_pub = failing_writer.write_json_verified(
                    layout.run_dir("acc1_test") / "status.json",
                    {"exit_reason": exit_reason},
                )
            else:
                downloads_attempted += 1
        finally:
            release_res = _tracked_release()

        passed = (
            empty_ok
            and (not pf.ok)
            and downloads_attempted == 0
            and bool(pf.failure_code)
            and status_pub is not None
            and status_pub.status == "unknown"
            and release_attempts == 1
        )
        return AcceptanceTestOutcome(
            name="empty_batch_and_failed_preflight",
            passed=passed,
            wall_time_seconds=round(time.monotonic() - t0, 4),
            details={
                "empty_snapshot_ok": empty_ok,
                "preflight_ok": pf.ok,
                "preflight_failure_code": pf.failure_code,
                "downloads_attempted": downloads_attempted,
                "status_publication_status": status_pub.status if status_pub else None,
                "release_attempts": release_attempts,
                "release_result": release_res,
            },
        )


def run_acceptance_cold_startup_and_long_input(
    *,
    server: LlamaServerManager,
    preflight_report: dict[str, Any],
    manifest: ModelManifest,
    target_fill_fraction: float = 0.96,
    timeout_seconds: float = 600.0,
) -> AcceptanceTestOutcome:
    """Acceptance Test 2: Cold startup and long input near slot limit without truncation/OOM/silent fallback."""
    t0 = time.monotonic()
    readiness = server.readiness_report
    shards_ok = len(manifest.shards) == 3
    slot_ok = readiness is not None and readiness.effective_n_ctx_slot == server.profile.ctx_size
    score = run_long_context_recall_fixture(
        server,
        reserved_output_tokens=server.profile.reserved_output_tokens,
        target_fill_fraction=target_fill_fraction,
        timeout_seconds=timeout_seconds,
        prefix_nonce="ACC2-COLD",
    )
    passed = shards_ok and slot_ok and score.passed and (not score.truncated)
    return AcceptanceTestOutcome(
        name="cold_startup_and_long_input",
        passed=passed,
        wall_time_seconds=round(time.monotonic() - t0, 4),
        details={
            "gpu": preflight_report.get("gpu"),
            "shards_count": len(manifest.shards),
            "effective_n_ctx_slot": readiness.effective_n_ctx_slot if readiness else None,
            "requested_ctx_size": server.profile.ctx_size,
            "fixture": score.to_dict(),
        },
    )


def run_acceptance_cold_page_cache_cost(
    *,
    server: LlamaServerManager,
    os_cache_state_label: str = "unknown",
    warmup_prompts: int = 2,
    steady_state_runs: int = 3,
    target_fill_fraction: float = 0.25,
    max_tokens: int = 256,
    timeout_seconds: float = 240.0,
) -> AcceptanceTestOutcome:
    """Acceptance Test 3: Cold page-cache cost vs warm steady-state runs with matched lengths & fresh prefixes."""
    t0 = time.monotonic()
    cfg = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)

    def _run_matched(label: str) -> dict[str, Any]:
        msgs, counted, needles = build_near_limit_needle_messages(
            server.client,
            slot_n_ctx=server.profile.ctx_size,
            reserved_output_tokens=max(server.profile.reserved_output_tokens, server.profile.ctx_size - max(1024, int(server.profile.ctx_size * target_fill_fraction))),
            sampling=cfg,
            tools=None,
            target_fill_fraction=0.95,
            prefix_nonce=label,
        )
        before = sample_system_resources(server_pid=server.pid)
        comp = server.client.stream_chat_completion(
            messages=msgs,
            max_tokens=max_tokens,
            sampling=cfg,
            timeout_seconds=timeout_seconds,
            slot_n_ctx=server.profile.ctx_size,
            validate_prompt_fit=False,
        )
        after = sample_system_resources(server_pid=server.pid)
        recall_ok = comp.status == "completed" and all(v in comp.content for v in needles.values())
        return {
            "label": label,
            "prompt_tokens_counted": counted,
            "status": comp.status,
            "recall_passed": recall_ok,
            "truncated": comp.finish_reason == "length",
            "wall_time_seconds": round(comp.wall_time_seconds, 4),
            "ttft_seconds": round(comp.ttft_seconds, 4) if comp.ttft_seconds is not None else "unavailable",
            "prompt_per_second": comp.prompt_per_second if comp.prompt_per_second is not None else "unavailable",
            "predicted_per_second": comp.predicted_per_second if comp.predicted_per_second is not None else "unavailable",
            **compute_io_delta(before, after),
        }

    # First two representative requests recorded individually
    cold_1 = _run_matched("ACC3-FIRST-1")
    cold_2 = _run_matched("ACC3-FIRST-2")

    # Fixed multi-prompt warm-up (included in total wall time / cost)
    warmup_t0 = time.monotonic()
    warmup_records = [_run_matched(f"ACC3-WARMUP-{i + 1}") for i in range(max(1, warmup_prompts))]
    warmup_total_s = round(time.monotonic() - warmup_t0, 4)

    # Repeated steady-state runs with matched lengths and fresh prefixes
    steady_records = [_run_matched(f"ACC3-STEADY-{i + 1}") for i in range(max(2, steady_state_runs))]
    steady_walls = [r["wall_time_seconds"] for r in steady_records]

    all_completed = all(
        r["status"] == "completed" for r in [cold_1, cold_2, *warmup_records, *steady_records]
    )
    return AcceptanceTestOutcome(
        name="cold_page_cache_cost",
        passed=all_completed,
        wall_time_seconds=round(time.monotonic() - t0, 4),
        details={
            "os_cache_state_initial": os_cache_state_label,
            "first_two_requests": [cold_1, cold_2],
            "warmup_total_seconds": warmup_total_s,
            "warmup_requests": warmup_records,
            "steady_state_requests": steady_records,
            "steady_state_median_wall_seconds": round(statistics.median(steady_walls), 4),
        },
    )


def run_acceptance_cancellation(
    *,
    server: LlamaServerManager,
    budget: RuntimeBudget,
    prefill_cancel_delay_seconds: float = 0.05,
    slot_grace_seconds: float = 10.0,
) -> AcceptanceTestOutcome:
    """Acceptance Test 4: Cancel once during prefill and once during decode.

    Pass condition: Slot returns to idle, accepts the next fixture, and publishes
    neither a partial success nor a partial tool call.
    """
    t0 = time.monotonic()
    cfg = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)

    # 4a. Cancel during prefill (fire cancel token quickly before first token delta arrives)
    prefill_tok = CancellationToken()

    def _fire_prefill_cancel() -> None:
        time.sleep(prefill_cancel_delay_seconds)
        prefill_tok.cancel("acceptance_cancel_during_prefill")

    t_pf = threading.Thread(target=_fire_prefill_cancel, daemon=True)
    t_pf.start()
    prefill_msgs = [
        {"role": "user", "content": "Analyze the following ledger carefully.\n" + ("token_pad " * 4000)}
    ]
    prefill_res = server.client.stream_chat_completion(
        messages=prefill_msgs,
        max_tokens=1024,
        sampling=cfg,
        timeout_seconds=60.0,
        cancel_token=prefill_tok,
    )
    t_pf.join(timeout=2.0)
    prefill_recovery = server.ensure_slot_released_or_restart(
        grace_seconds=slot_grace_seconds,
        budget=budget,
        allow_restart=True,
    )

    # 4b. Cancel during decode (trigger cancel as soon as first delta arrives!)
    decode_tok = CancellationToken()

    def _cancel_on_first_delta(_kind: str, _chunk: str) -> None:
        decode_tok.cancel("acceptance_cancel_during_decode")

    decode_res = server.client.stream_chat_completion(
        messages=[
            {
                "role": "user",
                "content": "Write a detailed 1500-word technical essay on distributed consensus protocols.",
            }
        ],
        max_tokens=2048,
        sampling=cfg,
        timeout_seconds=60.0,
        cancel_token=decode_tok,
        on_delta=_cancel_on_first_delta,
    )
    decode_recovery = server.ensure_slot_released_or_restart(
        grace_seconds=slot_grace_seconds,
        budget=budget,
        allow_restart=True,
    )

    # 4c. Verify slot accepts next fixture cleanly
    next_fixture = run_smoke_fixture(server, timeout_seconds=60.0)

    passed = (
        prefill_res.status == "cancelled"
        and prefill_recovery.slot_idle
        and decode_res.status == "cancelled"
        and decode_recovery.slot_idle
        and next_fixture.passed
    )
    return AcceptanceTestOutcome(
        name="cancellation",
        passed=passed,
        wall_time_seconds=round(time.monotonic() - t0, 4),
        details={
            "prefill_cancel": {
                "status": prefill_res.status,
                "interrupted_phase": prefill_res.interrupted_phase,
                "slot_recovery": prefill_recovery.to_dict(),
            },
            "decode_cancel": {
                "status": decode_res.status,
                "interrupted_phase": decode_res.interrupted_phase,
                "slot_recovery": decode_recovery.to_dict(),
            },
            "follow_up_smoke_fixture": next_fixture.to_dict(),
        },
    )


def run_acceptance_structured_output(
    *,
    server: LlamaServerManager,
    timeout_seconds: float = 180.0,
) -> AcceptanceTestOutcome:
    """Acceptance Test 5: Read-only lookup returns structured tool call; turn 2 uses fixture result."""
    t0 = time.monotonic()
    score = run_tool_roundtrip_fixture(
        server,
        reserved_output_tokens=server.profile.reserved_output_tokens,
        timeout_seconds=timeout_seconds,
    )
    return AcceptanceTestOutcome(
        name="structured_output",
        passed=score.passed,
        wall_time_seconds=round(time.monotonic() - t0, 4),
        details=score.to_dict(),
    )


class _SimulatedBatchCrash(RuntimeError):
    """Controlled crash injected by Acceptance Test 6."""


def run_acceptance_interrupted_batch(
    *,
    server: LlamaServerManager,
    manifest: ModelManifest,
    llama_build_id: str,
    budget: RuntimeBudget,
) -> AcceptanceTestOutcome:
    """Acceptance Test 6: Interrupt once before publication and once after publication before archival.

    Pass condition: Restart from durable inputs. Every valid job ends with one authoritative
    result and no lost input.
    """
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ablitcolab-acc6-") as tmp:
        layout = StorageLayout(Path(tmp) / "colab_llm")
        layout.ensure_dirs()
        writer = DurableWriter()

        jobs_data = [
            {
                "job_id": "acc6_job_a",
                "priority": 10,
                "messages": [{"role": "user", "content": f"Reply with: {SMOKE_EXPECTED_TOKEN}"}],
                "max_tokens": 256,
                "timeout_seconds": 60.0,
                "reasoning_effort": QUALIFICATION_REASONING_EFFORT,
            },
            {
                "job_id": "acc6_job_b",
                "priority": 20,
                "messages": [{"role": "user", "content": f"Reply with: {SMOKE_EXPECTED_TOKEN}"}],
                "max_tokens": 256,
                "timeout_seconds": 60.0,
                "reasoning_effort": QUALIFICATION_REASONING_EFFORT,
            },
        ]
        for item in jobs_data:
            (layout.pending_dir / f"{item['job_id']}.json").write_text(
                json.dumps(item, indent=2), encoding="utf-8"
            )

        # Crash 1: Interrupt BEFORE result publication on job_a
        def _crash_before_pub(stage: str, job: Any) -> None:
            if stage == "before_publish" and job.job_id == "acc6_job_a":
                raise _SimulatedBatchCrash("Simulated crash before publication on acc6_job_a")

        crash1_triggered = False
        try:
            runner1 = BatchRunner(
                layout=layout,
                writer=writer,
                server=server,
                manifest=manifest,
                llama_build_id=llama_build_id,
                profile=server.profile,
                run_id="acc6_run_1",
                budget=budget,
                on_stage=_crash_before_pub,
            )
            runner1.run_snapshot(snapshot_pending_files(layout))
        except _SimulatedBatchCrash:
            crash1_triggered = True

        after_crash1_completed = sorted(p.name for p in layout.completed_dir.glob("*.json"))
        after_crash1_pending = sorted(p.name for p in layout.pending_dir.glob("*.json"))

        # Crash 2: Restart; interrupt AFTER publication but BEFORE archival on job_a
        def _crash_after_pub_before_arch(stage: str, job: Any) -> None:
            if stage == "after_publish_before_archive" and job.job_id == "acc6_job_a":
                raise _SimulatedBatchCrash("Simulated crash after publication before archival on acc6_job_a")

        crash2_triggered = False
        try:
            runner2 = BatchRunner(
                layout=layout,
                writer=writer,
                server=server,
                manifest=manifest,
                llama_build_id=llama_build_id,
                profile=server.profile,
                run_id="acc6_run_2",
                budget=budget,
                on_stage=_crash_after_pub_before_arch,
            )
            runner2.run_snapshot(snapshot_pending_files(layout))
        except _SimulatedBatchCrash:
            crash2_triggered = True

        after_crash2_completed = sorted(p.name for p in layout.completed_dir.glob("*.json"))
        after_crash2_pending = sorted(p.name for p in layout.pending_dir.glob("*.json"))

        # Recovery Run 3: Clean restart from durable inputs; job_a must be skipped & archived, job_b executed
        runner3 = BatchRunner(
            layout=layout,
            writer=writer,
            server=server,
            manifest=manifest,
            llama_build_id=llama_build_id,
            profile=server.profile,
            run_id="acc6_run_3",
            budget=budget,
        )
        run3_summary = runner3.run_snapshot(snapshot_pending_files(layout))

        final_completed = sorted(p.name for p in layout.completed_dir.glob("*.json"))
        final_pending = sorted(p.name for p in layout.pending_dir.glob("*.json"))
        final_archive = sorted(p.name for p in layout.archive_dir.glob("*.json"))
        final_failed = sorted(p.name for p in layout.failed_dir.glob("*.json"))

        # Verify job_a result still belongs to run_2 (not overwritten!) and job_b belongs to run_3
        job_a_res = json.loads((layout.completed_dir / "acc6_job_a.json").read_text(encoding="utf-8"))
        job_b_res = json.loads((layout.completed_dir / "acc6_job_b.json").read_text(encoding="utf-8"))

        passed = (
            crash1_triggered
            and after_crash1_completed == []
            and len(after_crash1_pending) == 2
            and crash2_triggered
            and after_crash2_completed == ["acc6_job_a.json"]
            and len(after_crash2_pending) == 2
            and "acc6_job_a" in run3_summary.skipped_completed_job_ids
            and "acc6_job_b" in run3_summary.completed_job_ids
            and final_completed == ["acc6_job_a.json", "acc6_job_b.json"]
            and final_pending == []
            and final_archive == ["acc6_job_a.json", "acc6_job_b.json"]
            and final_failed == []
            and job_a_res["run_id"] == "acc6_run_2"
            and job_b_res["run_id"] == "acc6_run_3"
        )
        return AcceptanceTestOutcome(
            name="interrupted_batch",
            passed=passed,
            wall_time_seconds=round(time.monotonic() - t0, 4),
            details={
                "crash1_triggered": crash1_triggered,
                "crash2_triggered": crash2_triggered,
                "run3_skipped_completed": run3_summary.skipped_completed_job_ids,
                "run3_completed": run3_summary.completed_job_ids,
                "final_completed": final_completed,
                "final_pending": final_pending,
                "final_archive": final_archive,
                "job_a_authoritative_run_id": job_a_res.get("run_id"),
                "job_b_authoritative_run_id": job_b_res.get("run_id"),
            },
        )


def run_acceptance_interactive_recovery(
    *,
    server: LlamaServerManager,
    manifest: ModelManifest,
    llama_build_id: str,
    budget: RuntimeBudget,
) -> AcceptanceTestOutcome:
    """Acceptance Test 7: Save 2 turns, restart server, recover from transcript, cancel a long reply."""
    t0 = time.monotonic()
    remembered_code = "VIOLET-QUARTZ-4418"
    with tempfile.TemporaryDirectory(prefix="ablitcolab-acc7-") as tmp:
        layout = StorageLayout(Path(tmp) / "colab_llm")
        layout.ensure_dirs()
        writer = DurableWriter()

        sess = InteractiveSession(
            layout=layout,
            writer=writer,
            server=server,
            manifest=manifest,
            llama_build_id=llama_build_id,
            profile=server.profile,
            budget=budget,
            sampling=SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT),
            max_tokens=512,
        )
        turn1 = sess.send(
            f"Remember this nonsensitive session code for later turns: {remembered_code}. Reply with ACK."
        )
        turn2 = sess.send("Confirm you have stored the session code by replying with STORED.")
        saved_id = sess.session_id

        # Restart the single-slot server cleanly
        server.stop(drain_seconds=10.0)
        server.start(budget=budget)

        # Recover conversation from saved transcript
        recovered = InteractiveSession.resume(
            session_id=saved_id,
            layout=layout,
            writer=writer,
            server=server,
            manifest=manifest,
            llama_build_id=llama_build_id,
            profile=server.profile,
            budget=budget,
        )
        turn3 = recovered.send("What was the exact session code I asked you to remember in turn 1?")
        recall_ok = turn3.status == "completed" and (remembered_code in turn3.assistant_content)

        # Cancel a long reply and verify generation stops cleanly and is excluded from replay
        def _cancel_mid_reply(_kind: str, _chunk: str) -> None:
            recovered.cancel("acceptance_cancel_interactive")

        turn4 = recovered.send(
            "Write a comprehensive 2000-word treatise on compiler optimization passes.",
            max_tokens_override=2048,
            on_delta=_cancel_mid_reply,
        )
        replay_after_cancel = recovered.build_replay_messages(include_incomplete=False)
        # 3 completed turns = 6 messages (user+assistant x 3); turn4 must be excluded!
        replay_count_ok = len(replay_after_cancel) == 6

        passed = (
            turn1.status == "completed"
            and turn2.status == "completed"
            and recall_ok
            and turn4.status == "incomplete"
            and turn4.excluded_from_replay
            and replay_count_ok
        )
        return AcceptanceTestOutcome(
            name="interactive_recovery",
            passed=passed,
            wall_time_seconds=round(time.monotonic() - t0, 4),
            details={
                "session_id": saved_id,
                "turn1_status": turn1.status,
                "turn2_status": turn2.status,
                "turn3_status": turn3.status,
                "turn3_recalled_code": recall_ok,
                "turn4_status": turn4.status,
                "turn4_excluded_from_replay": turn4.excluded_from_replay,
                "replay_message_count": len(replay_after_cancel),
            },
        )


def run_acceptance_deadline_under_failure(
    *,
    server: LlamaServerManager,
    release_fn: Callable[[], dict[str, Any]],
) -> AcceptanceTestOutcome:
    """Acceptance Test 8: Stall a request and simulate a Drive write error simultaneously.

    Pass condition: While supervisor is alive, cleanup stays bounded and release attempt still occurs.
    """
    t0 = time.monotonic()
    short_budget = RuntimeBudget(
        total_budget_seconds=5.0,
        cleanup_reserve_seconds=3.0,
        drain_seconds=1.0,
    )
    release_attempts = 0
    release_outcome: dict[str, Any] | None = None
    pub_status: str | None = None

    with tempfile.TemporaryDirectory(prefix="ablitcolab-acc8-") as tmp:
        layout = StorageLayout(Path(tmp) / "colab_llm")
        layout.ensure_dirs()

        def _drive_write_error(_path: Path) -> None:
            raise OSError("Simulated Drive I/O error during deadline cleanup")

        faulty_writer = DurableWriter(
            verify_retries=1,
            verify_backoff_seconds=0.0,
            fault_injector=_drive_write_error,
        )

        # Issue a long generation bounded by our short 2s work window so it hits deadline_exceeded
        cfg = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
        cleanup_start = 0.0
        try:
            comp = server.client.stream_chat_completion(
                messages=[{"role": "user", "content": "Write a 5000-word history of computing."}],
                max_tokens=4096,
                sampling=cfg,
                timeout_seconds=max(0.2, short_budget.remaining_work_seconds()),
            )
        finally:
            cleanup_start = time.monotonic()
            # Bounded cleanup: verify slot release (don't hang), try Drive write (fails gracefully), then release runtime
            recovery = server.ensure_slot_released_or_restart(
                grace_seconds=min(2.0, short_budget.bound_cleanup_timeout(2.0)),
                budget=short_budget,
                allow_restart=False,
            )
            pub = faulty_writer.write_json_verified(
                layout.run_dir("acc8_test") / "run_summary.json",
                {"status": "deadline_exceeded", "slot_recovery": recovery.to_dict()},
                deadline_monotonic=short_budget.total_deadline_monotonic,
            )
            pub_status = pub.status
            release_attempts += 1
            release_outcome = release_fn()
            cleanup_elapsed = time.monotonic() - cleanup_start

        passed = (
            comp.status in ("deadline_exceeded", "cancelled")
            and pub_status == "unknown"
            and release_attempts == 1
            and cleanup_elapsed <= (short_budget.cleanup_reserve_seconds + 2.0)
        )
        return AcceptanceTestOutcome(
            name="deadline_under_failure",
            passed=passed,
            wall_time_seconds=round(time.monotonic() - t0, 4),
            details={
                "request_status": comp.status,
                "publication_status": pub_status,
                "cleanup_elapsed_seconds": round(cleanup_elapsed, 4),
                "cleanup_reserve_seconds": short_budget.cleanup_reserve_seconds,
                "release_attempts": release_attempts,
                "release_outcome": release_outcome,
            },
        )


def run_v1_acceptance_suite(
    *,
    run_id: str,
    server: LlamaServerManager,
    preflight_report: dict[str, Any],
    manifest: ModelManifest,
    llama_build_id: str,
    budget: RuntimeBudget,
    resource_monitor: ResourceMonitor | None = None,
    compute_units: ComputeUnitTracker | None = None,
    release_fn: Callable[[], dict[str, Any]] | None = None,
    target_fill_fraction: float = 0.96,
    os_cache_state_label: str = "unknown",
) -> AcceptanceSuiteReport:
    """Execute all 8 V1 acceptance tests and aggregate performance, RAM/VRAM peaks, and CU accounting."""
    report = AcceptanceSuiteReport(
        run_id=run_id,
        started_at_utc=utc_now_iso(),
    )
    dry_release = release_fn or (lambda: {"status": "dry_run_release_attempted"})

    outcomes: list[AcceptanceTestOutcome] = [
        run_acceptance_empty_batch_and_failed_preflight(release_fn=dry_release),
        run_acceptance_cold_startup_and_long_input(
            server=server,
            preflight_report=preflight_report,
            manifest=manifest,
            target_fill_fraction=target_fill_fraction,
            timeout_seconds=budget.bound_work_timeout(600.0),
        ),
        run_acceptance_cold_page_cache_cost(
            server=server,
            os_cache_state_label=os_cache_state_label,
            timeout_seconds=budget.bound_work_timeout(240.0),
        ),
        run_acceptance_cancellation(server=server, budget=budget),
        run_acceptance_structured_output(
            server=server,
            timeout_seconds=budget.bound_work_timeout(180.0),
        ),
        run_acceptance_interrupted_batch(
            server=server,
            manifest=manifest,
            llama_build_id=llama_build_id,
            budget=budget,
        ),
        run_acceptance_interactive_recovery(
            server=server,
            manifest=manifest,
            llama_build_id=llama_build_id,
            budget=budget,
        ),
        run_acceptance_deadline_under_failure(server=server, release_fn=dry_release),
    ]

    report.tests = outcomes
    report.accepted_results = sum(1 for t in outcomes if t.passed)
    report.all_passed = all(t.passed for t in outcomes)
    report.finished_at_utc = utc_now_iso()
    report.metrics_summary = {
        "resource_high_water_marks": (
            resource_monitor.summary() if resource_monitor is not None else "unavailable"
        ),
        "tests_passed": report.accepted_results,
        "tests_total": len(outcomes),
    }
    cu_tracker = compute_units or ComputeUnitTracker()
    report.compute_units = cu_tracker.to_dict(accepted_results=report.accepted_results)
    return report
