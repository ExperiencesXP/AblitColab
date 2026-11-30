"""End-to-end tests for V1Runner orchestration (batch, interactive session, CLI commands)."""

from __future__ import annotations

import json
from pathlib import Path

from ablitcolab.cli import main as cli_main
from ablitcolab.manifest import ServingProfile
from ablitcolab.runtime import ReleaseOutcome, RunConfig, V1Runner
from ablitcolab.storage import StorageLayout


def test_v1_runner_batch_and_interactive_session_lifecycle(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    drive_root = tmp_path / "drive_colab_llm"
    layout = StorageLayout(drive_root)
    layout.ensure_dirs()

    # Enqueue one sample batch job via CLI
    rc_enq = cli_main(
        [
            "enqueue-sample",
            "--drive-root",
            str(drive_root),
            "--job-id",
            "cli_job_01",
            "--priority",
            "5",
            "--prompt",
            "Reply with: CLI_OK_77",
            "--max-tokens",
            "128",
            "--reasoning-effort",
            "low",
        ]
    )
    assert rc_enq == 0
    assert (layout.pending_dir / "cli_job_01.json").exists()

    releases: list[str] = []

    def _release() -> ReleaseOutcome:
        releases.append("released")
        return ReleaseOutcome(attempted=True, status="dry_run")

    # 1. Run batch mode end-to-end through V1Runner
    cfg_batch = RunConfig(
        mode="batch",
        drive_root=drive_root,
        model_dir=model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        profile=ServingProfile(port=free_port, ctx_size=8192, reserved_output_tokens=512),
        require_a100_80gb=False,
        min_host_ram_gib=0.0,
        skip_hub_check=True,
        auto_release_runtime=True,
        initial_compute_units=100.0,
    )
    runner = V1Runner(cfg_batch, release_hook=_release)
    summary = runner.run()
    assert summary["exit_reason"] == "completed"
    assert summary["publication_status"] == "confirmed"
    assert summary["release_outcome"]["status"] == "dry_run"
    assert len(releases) == 1
    assert (layout.completed_dir / "cli_job_01.json").exists()
    assert (layout.archive_dir / "cli_job_01.json").exists()
    assert not (layout.pending_dir / "cli_job_01.json").exists()

    run_summary_path = layout.runs_dir / runner.run_id / "run_summary.json"
    assert run_summary_path.exists()
    persisted_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    assert persisted_summary["server_readiness"]["effective_n_ctx_slot"] == 8192

    # 2. Run non-blocking interactive session start -> turn -> finish lifecycle (Colab ipywidgets path)
    cfg_sess = RunConfig(
        mode="session",
        drive_root=drive_root,
        model_dir=model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        profile=ServingProfile(port=free_port, ctx_size=8192, reserved_output_tokens=512),
        require_a100_80gb=False,
        min_host_ram_gib=0.0,
        skip_hub_check=True,
        auto_release_runtime=True,
    )
    sess_runner = V1Runner(cfg_sess, release_hook=_release)
    session, start_summary = sess_runner.start_interactive_session()
    assert session is not None
    assert start_summary["server_readiness"]["ready"] is True
    turn = session.send("Reply with: INTERACTIVE_OK_88")
    assert turn.status == "completed"
    assert "INTERACTIVE_OK_88" in turn.assistant_content

    end_summary = sess_runner.finish_interactive_session("user_exit")
    assert end_summary["exit_reason"] == "user_exit"
    assert end_summary["publication_status"] == "confirmed"
    assert len(releases) == 2
    assert sess_runner.server is None


def test_cli_manifest_outputs_pinned_revision(capsys: object) -> None:
    rc = cli_main(["manifest"])
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    data = json.loads(captured.out)
    assert data["model_manifest"]["revision"] == "98eb3357afd966c25cadd082c7f830eafde7aa52"
    assert data["llama_cpp_pin"]["pr_number"] == 30592
    assert data["llama_cpp_pin"]["upstream_tag"] == "b12858"


def test_v1_runner_setup_mode_skips_weight_download(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    tmp_path: Path,
) -> None:
    manifest, _model_dir = tiny_test_manifest_and_files
    drive_root = tmp_path / "drive_colab_llm"
    empty_model_dir = tmp_path / "empty_models"
    download_called = False

    def _fail_dl(**_kw: object) -> str:
        nonlocal download_called
        download_called = True
        raise AssertionError("setup mode must never download model weights")

    cfg = RunConfig(
        mode="setup",
        drive_root=drive_root,
        model_dir=empty_model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        require_a100_80gb=True,  # setup mode must succeed even without an A100!
        skip_hub_check=True,
    )
    runner = V1Runner(cfg, downloader=_fail_dl)
    summary = runner.run()
    assert summary["exit_reason"] == "setup_passed"
    assert summary["mode_result"]["weights_downloaded"] is False
    assert download_called is False
    assert (drive_root / "batch" / "pending").is_dir()
    assert (drive_root / "bin").is_dir()

