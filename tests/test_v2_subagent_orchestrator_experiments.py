"""End-to-end tests for V2 Sub-Agent mailbox, V2 Checkpointed Review Orchestrator, and V2 Experiments."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time

from ablitcolab.client import CompletionResult
from ablitcolab.deadline import RuntimeBudget
from ablitcolab.experiments import (
    analyze_warm_idle_economics,
    run_quant_comparison,
    run_v2_experiment_suite,
)
from ablitcolab.manifest import QWEN27B_MODEL_MANIFEST, ServingProfile
from ablitcolab.orchestrator import (
    OrchestratorBudget,
    ReviewOrchestrator,
    SourceSnapshot,
    make_http_worker,
    parse_and_validate_findings,
)
from ablitcolab.server import LlamaServerManager
from ablitcolab.subagent import (
    LocalFilesystemMailboxBackend,
    SubagentClient,
    SubagentWorker,
)


def test_v2_subagent_mailbox_cursor_dedup_retry_stop_and_stale_detection(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    mb_dir = tmp_path / "mailbox"

    # Inject one transient upload failure to prove bounded retry & read-back verification works
    fail_once = {"done": False}

    def _fault(op: str, target: str) -> None:
        if op == "upload_json" and target == "job_live_2.result.json" and not fail_once["done"]:
            fail_once["done"] = True
            raise OSError("Simulated transient Drive 503 during upload")

    backend = LocalFilesystemMailboxBackend(mb_dir, fault_injector=_fault)
    folders = backend.ensure_default_folders()
    client = SubagentClient(backend=backend, folders=folders)

    # 1. Stale-worker detection when no live heartbeat exists
    stale_res = client.submit_and_wait(
        job_id="job_no_worker",
        messages=[{"role": "user", "content": "Reply with: NEVER"}],
        timeout_seconds=2.0,
        require_live_worker=True,
    )
    assert stale_res["status"] == "stale_worker"

    # Pre-enqueue one job before worker boot (tests initial inventory + startPageToken-first ordering)
    backend.upload_json(
        parent_id=folders.requests_folder_id,
        name="job_init_1.request.json",
        payload={
            "job_id": "job_init_1",
            "read_only": True,
            "messages": [{"role": "user", "content": "Reply with: INIT_SUB_OK"}],
            "max_tokens": 64,
            "reasoning_effort": "low",
        },
    )
    # Also plant a stale stop request targeting an OLD run_id (must be ignored!)
    client.send_stop_request("old_stale_run_999")

    prof = ServingProfile(port=free_port, ctx_size=8192, reserved_output_tokens=256)
    mgr = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=prof,
    )
    try:
        mgr.start()
        worker = SubagentWorker(
            backend=backend,
            folders=folders,
            server=mgr,
            manifest=manifest,
            llama_build_id="b12858",
            profile=prof,
            worker_run_id="worker_run_active_01",
            cursor_path=tmp_path / "cursor.json",
            budget=RuntimeBudget(total_budget_seconds=120.0, cleanup_reserve_seconds=10.0),
            warm_idle_seconds=5.0,
            heartbeat_interval_seconds=0.3,
            heartbeat_ttl_seconds=15.0,
            poll_interval_seconds=0.1,
        )

        worker_result_box: list[object] = []

        def _run_worker() -> None:
            worker_result_box.append(worker.run())

        t = threading.Thread(target=_run_worker, daemon=True)
        t.start()

        # Wait for active heartbeat to appear
        for _ in range(40):
            hb = client.latest_active_worker()
            if hb and hb["worker_run_id"] == "worker_run_active_01":
                break
            time.sleep(0.1)
        assert client.latest_active_worker() is not None

        # 2. Submit a live job via SubagentClient (triggers transient upload fault -> retries -> passes!)
        live_res = client.submit_and_wait(
            job_id="job_live_2",
            messages=[{"role": "user", "content": "Reply with: LIVE_SUB_OK_2"}],
            max_tokens=64,
            reasoning_effort="low",
            timeout_seconds=15.0,
            poll_interval_seconds=0.1,
        )
        assert live_res["status"] == "completed"
        assert "LIVE_SUB_OK_2" in live_res["output"]["content"]
        assert fail_once["done"] is True

        # 3. Replay identical job_live_2 (must deduplicate and skip!)
        backend.upload_json(
            parent_id=folders.requests_folder_id,
            name="job_live_2_replay.request.json",
            payload={
                "job_id": "job_live_2",
                "read_only": True,
                "messages": [{"role": "user", "content": "Reply with: LIVE_SUB_OK_2"}],
                "max_tokens": 64,
                "reasoning_effort": "low",
                "tools": [],
            },
        )

        # 4. Submit reused job_id with CHANGED input (must reject conflict & preserve authoritative result!)
        backend.upload_json(
            parent_id=folders.requests_folder_id,
            name="job_live_2_conflict.request.json",
            payload={
                "job_id": "job_live_2",
                "read_only": True,
                "messages": [{"role": "user", "content": "Reply with: DIFFERENT_INPUT"}],
                "max_tokens": 64,
                "reasoning_effort": "low",
            },
        )

        # 5. Submit non-read-only job (must reject!)
        backend.upload_json(
            parent_id=folders.requests_folder_id,
            name="job_write_bad.request.json",
            payload={
                "job_id": "job_write_bad",
                "read_only": False,
                "messages": [{"role": "user", "content": "Mutate disk"}],
                "max_tokens": 64,
            },
        )

        time.sleep(0.6)
        # Send run-scoped stop targeting our active worker run_id
        client.send_stop_request("worker_run_active_01")
        t.join(timeout=10.0)
        assert not t.is_alive()

        summary = worker_result_box[0]
        assert summary.exit_reason == "stop_requested"  # type: ignore[attr-defined]
        assert "job_init_1" in summary.processed_job_ids  # type: ignore[attr-defined]
        assert "job_live_2" in summary.processed_job_ids  # type: ignore[attr-defined]
        assert "job_live_2" in summary.skipped_duplicate_job_ids  # type: ignore[attr-defined]
        assert "job_write_bad" in summary.rejected_job_ids  # type: ignore[attr-defined]
        assert summary.final_cursor_token is not None  # type: ignore[attr-defined]
        assert (tmp_path / "cursor.json").exists()
    finally:
        mgr.stop()


def test_v2_orchestrator_citation_validation_and_checkpoint_resume(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "alpha.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (src_dir / "beta.py").write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")
    test_log = tmp_path / "pytest.log"
    test_log.write_text("2 passed in 0.12s\n", encoding="utf-8")

    snap = SourceSnapshot.from_paths(
        source_paths=[src_dir],
        root_dir=src_dir,
        test_results_path=test_log,
    )
    assert set(snap.files.keys()) == {"alpha.py", "beta.py"}

    # 1. Strict citation validation rejects hallucinated files and out-of-range lines
    ok_bad_file, _, err1 = parse_and_validate_findings(
        json.dumps({"findings": [{"file": "ghost.py", "line_start": 1, "line_end": 1, "severity": "low", "title": "x", "detail": "y"}]}),
        snapshot=snap,
    )
    assert ok_bad_file is False and "unknown file" in (err1 or "")

    ok_bad_line, _, err2 = parse_and_validate_findings(
        json.dumps({"findings": [{"file": "alpha.py", "line_start": 1, "line_end": 999, "severity": "low", "title": "x", "detail": "y"}]}),
        snapshot=snap,
    )
    assert ok_bad_line is False and "out-of-range" in (err2 or "")

    # 2. Checkpointed crash/resume + retry recovery on malformed initial reply
    ckpt_dir = tmp_path / "ckpt"
    calls: list[str] = []

    def _flaky_worker(messages: list[dict], max_tokens: int, effort: str) -> CompletionResult:
        user_text = messages[-1]["content"]
        calls.append(user_text[:40])
        # First call returns invalid line number -> triggers controller rejection + retry!
        if len(calls) == 1:
            return CompletionResult(
                status="completed",
                content=json.dumps({"findings": [{"file": "alpha.py", "line_start": 1, "line_end": 99, "severity": "low", "title": "bad", "detail": "bad"}]}),
                total_tokens=50,
            )
        # Second call succeeds for alpha.py
        if len(calls) == 2:
            return CompletionResult(
                status="completed",
                content=json.dumps({"findings": [{"file": "alpha.py", "line_start": 1, "line_end": 2, "severity": "info", "category": "style", "title": "Add types", "detail": "Consider type annotations"}]}),
                total_tokens=60,
            )
        # Simulate disconnect on beta.py during first run
        return CompletionResult(status="error", error="Simulated Colab disconnect")

    orch1 = ReviewOrchestrator(
        workflow_id="wf_resume_01",
        checkpoint_dir=ckpt_dir,
        worker=_flaky_worker,
        budget=OrchestratorBudget(max_turns=2, max_step_retries=1),
    )
    st1 = orch1.run(snap)
    assert st1["status"] == "turn_limit_exceeded"
    assert "review:alpha.py" in st1["completed_steps"]
    assert "review:beta.py" not in st1["completed_steps"]

    # Resume against live mock HTTP server -> must SKIP alpha.py and complete beta.py + report!
    manifest, model_dir = tiny_test_manifest_and_files
    prof = ServingProfile(port=free_port, ctx_size=8192)
    mgr = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=prof,
    )
    try:
        mgr.start()
        orch2 = ReviewOrchestrator(
            workflow_id="wf_resume_01",
            checkpoint_dir=ckpt_dir,
            worker=make_http_worker(mgr.client),
            budget=OrchestratorBudget(max_turns=10),
        )
        st2 = orch2.run(snap)
        assert st2["status"] == "completed"
        assert "review:alpha.py" in st2["completed_steps"]
        assert "review:beta.py" in st2["completed_steps"]
        assert "synthesize:report" in st2["completed_steps"]
        assert len(st2["findings"]) == 2
        report_md = Path(st2["report_path"]).read_text(encoding="utf-8")
        assert "`alpha.py:1-2`" in report_md
        assert "`beta.py:1-1`" in report_md
    finally:
        mgr.stop()


def test_v2_controlled_experiments_slots_prefix_quant_and_idle_economics(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    model_path = model_dir / manifest.primary_shard.filename
    budget = RuntimeBudget(total_budget_seconds=180.0, cleanup_reserve_seconds=10.0)
    base_prof = ServingProfile(port=free_port, ctx_size=8192, n_slots=1, enable_mtp=False)

    # Full V2 experiment suite (2-slot vs 1-slot + prefix cache + warm-idle economics)
    suite = run_v2_experiment_suite(
        binary_path=mock_llama_binary,
        model_path=model_path,
        base_profile=base_prof,
        budget=budget,
        cold_transfer_seconds=276.6,
        model_load_seconds=25.3,
        cu_rate_per_hour=11.77,
        log_dir=tmp_path,
        extra_env={"MOCK_LONG_PREFILL_DELAY": "0.35"},
    )
    assert suite["all_passed"] is True
    by_name = {e["name"]: e for e in suite["experiments"]}
    slot_exp = by_name["two_concurrent_slots"]
    assert slot_exp["passed"] is True
    assert slot_exp["treatment"]["n_slots"] == 2
    assert slot_exp["treatment"]["effective_n_ctx_slot"] == 8192
    assert slot_exp["treatment"]["overlap_confirmed"] is True
    assert slot_exp["treatment"]["any_leakage"] is False

    prefix_exp = by_name["prefix_cache_and_checkpoints"]
    assert prefix_exp["passed"] is True
    assert (prefix_exp["treatment"]["turn2_cache_n"] or 0) > 0

    econ = analyze_warm_idle_economics(
        cold_transfer_seconds=276.6,
        model_load_seconds=25.3,
        cu_rate_per_hour=11.77,
        observed_arrival_gaps_seconds=[60.0, 180.0, 900.0],
    )
    assert econ["breakeven_warm_idle_seconds"] == 301.9
    assert econ["arrival_gaps_within_breakeven_pct"] == 66.7

    # Quant / checkpoint comparison records source_checkpoint_changed accurately
    q_res = run_quant_comparison(
        binary_path=mock_llama_binary,
        baseline_manifest=manifest,
        baseline_model_path=model_path,
        candidate_manifest=QWEN27B_MODEL_MANIFEST,
        candidate_model_path=model_path,
        profile=base_prof,
        budget=budget,
        baseline_transfer_seconds=276.6,
        candidate_transfer_seconds=45.0,
        log_dir=tmp_path,
    )
    assert q_res.passed is True
    assert q_res.treatment["source_checkpoint_changed"] is True
    assert q_res.treatment["tool_call_ok"] is True
