"""End-to-end tests for V1 Batch delivery contract, crash recovery, and Interactive Session contract."""

from __future__ import annotations

import json
from pathlib import Path
import time

from ablitcolab.batch import BatchRunner, snapshot_pending_files
from ablitcolab.client import CancellationToken
from ablitcolab.deadline import RuntimeBudget
from ablitcolab.manifest import SamplingConfig, ServingProfile
from ablitcolab.runtime import ReleaseOutcome, RunConfig, V1Runner
from ablitcolab.server import LlamaServerManager
from ablitcolab.session import InteractiveSession
from ablitcolab.storage import DurableWriter, StorageLayout


def test_empty_batch_exits_before_download_and_attempts_release_on_drive_error(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    drive_root = tmp_path / "drive_colab_llm"
    StorageLayout(drive_root).ensure_dirs()

    download_called = False
    release_called = False

    def _fail_dl(**_kw: object) -> str:
        nonlocal download_called
        download_called = True
        raise AssertionError("Downloader must never be called on empty batch")

    def _release() -> ReleaseOutcome:
        nonlocal release_called
        release_called = True
        return ReleaseOutcome(attempted=True, status="dry_run")

    def _drive_fault(_path: Path) -> None:
        raise OSError("Simulated Drive write failure")

    cfg = RunConfig(
        mode="batch",
        drive_root=drive_root,
        model_dir=model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        require_a100_80gb=False,
        min_host_ram_gib=0.0,
        skip_hub_check=True,
        auto_release_runtime=True,
    )
    runner = V1Runner(
        cfg,
        writer=DurableWriter(verify_retries=1, verify_backoff_seconds=0.0, fault_injector=_drive_fault),
        release_hook=_release,
        downloader=_fail_dl,
    )
    summary = runner.run()
    assert summary["exit_reason"] == "empty_batch"
    assert download_called is False
    assert release_called is True
    assert summary["publication_status"] == "unknown"


def test_batch_ordering_malformed_reused_id_and_snapshot_isolation(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    layout = StorageLayout(tmp_path / "colab_llm")
    layout.ensure_dirs()
    writer = DurableWriter()

    # Create pending jobs with priorities and ties + malformed JSON + reused ID conflict
    jobs = [
        ("z_prio20.json", {"job_id": "job_b", "priority": 20, "messages": [{"role": "user", "content": "Reply with: JOB_B"}], "max_tokens": 128, "timeout_seconds": 30}),
        ("a_prio10_tie2.json", {"job_id": "job_a2", "priority": 10, "messages": [{"role": "user", "content": "Reply with: JOB_A2"}], "max_tokens": 128, "timeout_seconds": 30}),
        ("b_prio10_tie1.json", {"job_id": "job_a1", "priority": 10, "messages": [{"role": "user", "content": "Reply with: JOB_A1"}], "max_tokens": 128, "timeout_seconds": 30}),
        ("reused_conflict.json", {"job_id": "job_existing", "priority": 5, "messages": [{"role": "user", "content": "CHANGED INPUT"}], "max_tokens": 128, "timeout_seconds": 30}),
        ("bad_effort.json", {"job_id": "job_bad_effort", "priority": 1, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 128, "timeout_seconds": 30, "reasoning_effort": "high"}),
    ]
    for fname, obj in jobs:
        (layout.pending_dir / fname).write_text(json.dumps(obj), encoding="utf-8")
    (layout.pending_dir / "broken.json").write_text("{not valid json", encoding="utf-8")

    # Pre-seed an authoritative completed result for job_existing with a DIFFERENT input digest
    authoritative_existing = {
        "job_id": "job_existing",
        "input_digest": "deadbeef" * 8,
        "status": "completed",
        "output": {"content": "ORIGINAL_AUTHORITATIVE"},
    }
    (layout.completed_dir / "job_existing.json").write_text(
        json.dumps(authoritative_existing), encoding="utf-8"
    )

    # Take snapshot BEFORE adding a late-arriving job
    snap = snapshot_pending_files(layout)
    (layout.pending_dir / "late_arrival.json").write_text(
        json.dumps({"job_id": "job_late", "priority": 0, "messages": [{"role": "user", "content": "Reply with: LATE"}], "max_tokens": 128, "timeout_seconds": 30}),
        encoding="utf-8",
    )

    profile = ServingProfile(port=free_port, ctx_size=8192)
    budget = RuntimeBudget(total_budget_seconds=120.0, cleanup_reserve_seconds=10.0)
    srv = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=profile,
    )
    try:
        srv.start(budget=budget)
        runner = BatchRunner(
            layout=layout,
            writer=writer,
            server=srv,
            manifest=manifest,
            llama_build_id="b12858",
            profile=profile,
            run_id="batch_test_1",
            budget=budget,
        )
        res = runner.run_snapshot(snap)

        # Deterministic execution order: (10, job_a1) -> (10, job_a2) -> (20, job_b)
        assert res.completed_job_ids == ["job_a1", "job_a2", "job_b"]
        # Default reasoning_effort is "medium" for ordinary jobs
        a1_out = json.loads((layout.completed_dir / "job_a1.json").read_text(encoding="utf-8"))
        assert a1_out["effective_request_settings"]["reasoning_effort"] == "medium"
        assert a1_out["output"]["content"] == "JOB_A1"

        # Malformed inputs recorded and batch continued without deleting them
        malformed_names = {m["filename"] for m in res.malformed_inputs}
        assert malformed_names == {"broken.json", "bad_effort.json"}
        assert (layout.pending_dir / "broken.json").exists()

        # Reused ID with changed inputs rejected; original authoritative result preserved intact!
        assert len(res.rejected_reused_id_conflicts) == 1
        assert res.rejected_reused_id_conflicts[0]["job_id"] == "job_existing"
        preserved = json.loads((layout.completed_dir / "job_existing.json").read_text(encoding="utf-8"))
        assert preserved["output"]["content"] == "ORIGINAL_AUTHORITATIVE"
        assert (layout.pending_dir / "reused_conflict.json").exists()

        # Late-arriving job ignored by this snapshot (belongs to next batch)
        assert (layout.pending_dir / "late_arrival.json").exists()
        assert not (layout.completed_dir / "job_late.json").exists()
    finally:
        srv.stop()


def test_interactive_session_commands_recovery_idle_and_secret_hygiene(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    layout = StorageLayout(tmp_path / "colab_llm")
    layout.ensure_dirs()
    writer = DurableWriter()
    profile = ServingProfile(port=free_port, ctx_size=8192)
    budget = RuntimeBudget(total_budget_seconds=120.0, cleanup_reserve_seconds=10.0)

    srv = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=profile,
    )
    try:
        srv.start(budget=budget)
        sess = InteractiveSession(
            layout=layout,
            writer=writer,
            server=srv,
            manifest=manifest,
            llama_build_id="b12858",
            profile=profile,
            budget=budget,
            sampling=SamplingConfig.thinking_defaults(reasoning_effort="low"),
            max_tokens=256,
            idle_timeout_seconds=0.3,
        )
        t1 = sess.send("Remember this nonsensitive session code for later turns: EMERALD-9021. Token hf_SecretLeak1234567890. Reply with: ACK1")
        assert t1.status == "completed"

        # Verify secret redaction in persisted structured transcript and Markdown export
        sdir = layout.sessions_dir / sess.session_id
        assert (sdir / "session.json").exists()
        assert (sdir / "turns.jsonl").exists()
        assert (sdir / "transcript.md").exists()
        assert "hf_SecretLeak1234567890" not in (sdir / "turns.jsonl").read_text(encoding="utf-8")
        assert "hf_SecretLeak1234567890" not in (sdir / "transcript.md").read_text(encoding="utf-8")

        # Cancel mid-generation: marked incomplete and excluded from replay
        t2 = sess.send(
            "Write a 1500-word essay.",
            on_delta=lambda _k, _c: sess.cancel("test_cancel"),
        )
        assert t2.status == "incomplete"
        assert t2.excluded_from_replay is True

        # Save, restart server, resume from disk, verify replay excludes t2 and preserves t1!
        saved_id = sess.session_id
        sess.save(export_markdown=True)
        srv.stop()
        srv.start(budget=budget)

        resumed = InteractiveSession.resume(
            session_id=saved_id,
            layout=layout,
            writer=writer,
            server=srv,
            manifest=manifest,
            llama_build_id="b12858",
            profile=profile,
            budget=budget,
            idle_timeout_seconds=0.25,
        )
        replay = resumed.build_replay_messages(include_incomplete=False)
        assert len(replay) == 2  # Only turn 1 (user + assistant); incomplete turn 2 excluded!
        t3 = resumed.send("What was the exact session code I asked you to remember in turn 1?")
        assert t3.status == "completed"
        assert "EMERALD-9021" in t3.assistant_content

        # Idle timeout applies only while waiting for human input
        assert resumed.is_idle_expired() is False
        time.sleep(0.3)
        assert resumed.is_idle_expired() is True

        # Reset starts a brand-new session ID
        new_id = resumed.reset()
        assert new_id != saved_id
        assert len(resumed.turns) == 0
        assert (layout.sessions_dir / new_id / "session.json").exists()

        # Exit marks session exited
        exit_pub = resumed.exit(reason="user_exit")
        assert resumed.is_exited is True
        assert all(v.confirmed for v in exit_pub.values())
    finally:
        srv.stop()
