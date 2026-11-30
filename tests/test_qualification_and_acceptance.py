"""End-to-end tests for V1 qualification fallback ladder, MTP paired comparison, and full 8-test acceptance suite."""

from __future__ import annotations

from pathlib import Path

from ablitcolab.acceptance import run_v1_acceptance_suite
from ablitcolab.deadline import ComputeUnitTracker, RuntimeBudget
from ablitcolab.manifest import ServingProfile
from ablitcolab.metrics import ResourceMonitor
from ablitcolab.qualification import run_v1_qualification
from ablitcolab.server import LlamaServerManager


def test_qualification_ladder_tries_q8_before_lowering_ctx_and_evaluates_mtp(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    budget = RuntimeBudget(total_budget_seconds=180.0, cleanup_reserve_seconds=15.0)
    base_profile = ServingProfile(
        port=free_port,
        ctx_size=16384,
        reserved_output_tokens=512,
    )

    # Simulate f16 OOM at 16384 -> ladder MUST try q8_0 at 16384 BEFORE downgrading to 8192!
    # Also make MTP decode faster so MTP is recommended at 16384 q8_0.
    def _factory_q8_and_fast_mtp(profile: ServingProfile, log_file: Path) -> LlamaServerManager:
        return LlamaServerManager(
            binary_path=mock_llama_binary,
            target_shard1_path=model_dir / manifest.primary_shard.filename,
            profile=profile,
            draft_path=(model_dir / manifest.mtp_draft.filename) if profile.enable_mtp else None,
            log_file=log_file,
            extra_env={
                "MOCK_OOM_F16_AT_CTX": "16384",
                "MOCK_DECODE_DELAY": "0.02",
                "MOCK_MTP_DECODE_DELAY": "0.002",
            },
        )

    qual = run_v1_qualification(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        draft_path=model_dir / manifest.mtp_draft.filename,
        base_profile=base_profile,
        budget=budget,
        log_dir=tmp_path / "qual_logs",
        context_ladder=(16384, 8192, 4096),
        paired_repeats=2,
        target_fill_fraction=0.75,
        server_factory=_factory_q8_and_fast_mtp,
    )
    assert qual.qualified is True
    assert qual.qualified_context_window == 16384  # Kept full context by switching to q8_0!
    assert qual.selected_profile is not None
    assert qual.selected_profile["cache_type_k"] == "q8_0"
    assert qual.selected_profile["cache_type_v"] == "q8_0"
    assert qual.mtp_recommended is True
    assert qual.selected_profile["enable_mtp"] is True
    assert len(qual.downgrade_history) == 1
    assert qual.downgrade_history[0]["cache_type_k"] == "f16"


def test_qualification_keeps_full_context_target_only_when_mtp_fails(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    budget = RuntimeBudget(total_budget_seconds=180.0, cleanup_reserve_seconds=15.0)
    base_profile = ServingProfile(
        port=free_port,
        ctx_size=16384,
        reserved_output_tokens=512,
    )

    def _factory_mtp_fail(profile: ServingProfile, log_file: Path) -> LlamaServerManager:
        return LlamaServerManager(
            binary_path=mock_llama_binary,
            target_shard1_path=model_dir / manifest.primary_shard.filename,
            profile=profile,
            draft_path=(model_dir / manifest.mtp_draft.filename) if profile.enable_mtp else None,
            log_file=log_file,
            extra_env={"MOCK_MTP_INIT_FAIL": "1"},
        )

    qual = run_v1_qualification(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        draft_path=model_dir / manifest.mtp_draft.filename,
        base_profile=base_profile,
        budget=budget,
        log_dir=tmp_path / "qual_logs_mtp_fail",
        context_ladder=(16384, 8192),
        paired_repeats=1,
        target_fill_fraction=0.70,
        server_factory=_factory_mtp_fail,
    )
    assert qual.qualified is True
    assert qual.qualified_context_window == 16384
    assert qual.mtp_recommended is False
    assert qual.selected_profile is not None
    assert qual.selected_profile["enable_mtp"] is False
    assert "mtp_failed_keeping_target_only" in qual.mtp_decision_reason


def test_full_v1_eight_test_acceptance_suite_end_to_end(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    profile = ServingProfile(
        port=free_port,
        ctx_size=8192,
        reserved_output_tokens=512,
        enable_mtp=True,
    )
    budget = RuntimeBudget(total_budget_seconds=180.0, cleanup_reserve_seconds=15.0)
    resmon = ResourceMonitor(interval_seconds=0.2)
    resmon.start()
    srv = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=profile,
        draft_path=model_dir / manifest.mtp_draft.filename,
        log_file=tmp_path / "accept_server.log",
        resource_monitor=resmon,
        extra_env={"MOCK_LONG_PREFILL_DELAY": "0.8"},
    )
    try:
        srv.start(budget=budget)
        cu = ComputeUnitTracker(initial_balance=50.0, final_balance=48.0, displayed_rate_per_hour=13.0)
        report = run_v1_acceptance_suite(
            run_id="acc_e2e_test",
            server=srv,
            preflight_report={"gpu": {"name": "NVIDIA A100-SXM4-80GB", "vram_total_mib": 81920}},
            manifest=manifest,
            llama_build_id="b12858",
            budget=budget,
            resource_monitor=resmon,
            compute_units=cu,
            target_fill_fraction=0.75,
            os_cache_state_label="unknown",
        )
        failed = [(t.name, t.details, t.error) for t in report.tests if not t.passed]
        assert report.all_passed is True, f"Acceptance tests failed: {failed}"
        assert len(report.tests) == 8
        assert report.accepted_results == 8
        assert report.compute_units["accepted_results_per_compute_unit"] == 4.0
        assert report.metrics_summary["resource_high_water_marks"]["samples"] >= 1
    finally:
        srv.stop()
        resmon.stop()
