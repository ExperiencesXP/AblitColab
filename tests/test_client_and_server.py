"""End-to-end tests for LlamaServerManager, log parser, streaming SSE assembly, truncation classification, and cancellation."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest

from ablitcolab.client import CancellationToken, ContextOverflowError
from ablitcolab.deadline import RuntimeBudget
from ablitcolab.manifest import SamplingConfig, ServingProfile
from ablitcolab.qualification import READONLY_LOOKUP_TOOLS, TOOL_FIXTURE_RECORD_ID
from ablitcolab.server import LlamaServerManager, ServerStartupError, parse_server_logs


def test_server_startup_log_parsing_and_stream_assembly(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    profile = ServingProfile(port=free_port, ctx_size=8192, enable_mtp=True)
    srv = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=profile,
        draft_path=model_dir / manifest.mtp_draft.filename,
        log_file=tmp_path / "server.log",
    )
    try:
        readiness = srv.start(budget=RuntimeBudget(total_budget_seconds=120.0, cleanup_reserve_seconds=10.0))
        assert readiness.ready is True
        assert readiness.effective_n_ctx_slot == 8192
        assert readiness.total_slots == 1
        assert readiness.speculative_enabled is True
        parsed = readiness.parsed_logs
        assert parsed["offloaded_layers"] == 49
        assert parsed["model_buffers_mib"]["CUDA0"] == 56120.5
        assert parsed["attention_kv_buffers_mib"]["CUDA0"] == 6144.0
        assert parsed["indexer_kv_buffers_mib"]["CUDA0"] == 512.0
        assert parsed["recurrent_buffers_mib"]["CUDA0"] == 256.0
        assert parsed["draft_buffers_mib"]["model:CUDA0"] == 3944.0
        assert parsed["workspace_buffers_mib"]["compute:CUDA0"] == 1024.0

        # Indexed multi-chunk tool-call assembly + reasoning + draft acceptance stats
        comp = srv.client.stream_chat_completion(
            messages=[{"role": "user", "content": f"Look up {TOOL_FIXTURE_RECORD_ID}"}],
            max_tokens=256,
            sampling=SamplingConfig.thinking_defaults(reasoning_effort="low"),
            tools=READONLY_LOOKUP_TOOLS,
        )
        assert comp.status == "completed"
        assert comp.finish_reason == "tool_calls"
        assert comp.truncation_phase is None
        assert comp.reasoning_content
        assert len(comp.tool_calls) == 1
        ok_json, parsed_args = comp.tool_calls[0].arguments_valid_json()
        assert ok_json is True
        assert parsed_args == {"record_id": TOOL_FIXTURE_RECORD_ID}
        assert comp.draft_n is not None and comp.draft_n > 0
        assert comp.accepted_draft_fraction is not None and comp.accepted_draft_fraction > 0.5

        # Truncation phase classification for finish_reason="length"
        r_think = srv.client.stream_chat_completion(
            messages=[{"role": "user", "content": "FORCE_TRUNC_THINKING"}],
            max_tokens=64,
        )
        assert r_think.finish_reason == "length"
        assert r_think.truncation_phase == "exhausted_thinking_budget"

        r_ans = srv.client.stream_chat_completion(
            messages=[{"role": "user", "content": "FORCE_TRUNC_ANSWER"}],
            max_tokens=64,
        )
        assert r_ans.finish_reason == "length"
        assert r_ans.truncation_phase == "truncated_answer"

        r_tool = srv.client.stream_chat_completion(
            messages=[{"role": "user", "content": "FORCE_TRUNC_TOOL"}],
            max_tokens=64,
        )
        assert r_tool.finish_reason == "length"
        assert r_tool.truncation_phase == "incomplete_tool_call"

        r_unk = srv.client.stream_chat_completion(
            messages=[{"role": "user", "content": "FORCE_TRUNC_EMPTY"}],
            max_tokens=64,
        )
        assert r_unk.finish_reason == "length"
        assert r_unk.truncation_phase == "unknown"

        # Context overflow check refuses oversized request before inference
        with pytest.raises(ContextOverflowError):
            srv.client.stream_chat_completion(
                messages=[{"role": "user", "content": "hello world"}],
                max_tokens=8190,
                slot_n_ctx=8192,
                validate_prompt_fit=True,
            )
    finally:
        srv.stop()


def test_silent_context_reduction_and_unsupported_setting_fail_qualification(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    profile = ServingProfile(port=free_port, ctx_size=16384, enable_mtp=False)

    # Silent context reduction (requested 16384, server silently shrinks to 8192)
    srv_shrink = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=profile,
        extra_env={"MOCK_FORCE_CTX": "8192"},
    )
    with pytest.raises(ServerStartupError) as exc_info:
        srv_shrink.start()
    assert exc_info.value.code == "context_mismatch"
    assert not srv_shrink.is_running()

    # Unsupported setting warning fails qualification
    srv_unsup = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=profile,
        extra_env={"MOCK_UNSUPPORTED_SETTING": "1"},
    )
    with pytest.raises(ServerStartupError) as exc_info2:
        srv_unsup.start()
    assert exc_info2.value.code == "unsupported_setting"
    assert not srv_unsup.is_running()


def test_prefill_and_decode_cancellation_and_stuck_slot_restart(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    profile = ServingProfile(port=free_port, ctx_size=8192, enable_mtp=False)
    budget = RuntimeBudget(total_budget_seconds=120.0, cleanup_reserve_seconds=10.0)

    # 1. Normal server: cancel during prefill and decode releases slot WITHOUT restarting
    srv = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=profile,
        extra_env={"MOCK_LONG_PREFILL_DELAY": "1.5"},
    )
    try:
        srv.start(budget=budget)
        original_pid = srv.pid

        tok_pf = CancellationToken()
        threading.Timer(0.1, lambda: tok_pf.cancel("cancel_prefill")).start()
        res_pf = srv.client.stream_chat_completion(
            messages=[{"role": "user", "content": "token_pad " * 100}],
            max_tokens=128,
            cancel_token=tok_pf,
        )
        assert res_pf.status == "cancelled"
        assert res_pf.interrupted_phase == "prefill"
        rec_pf = srv.ensure_slot_released_or_restart(grace_seconds=3.0, budget=budget)
        assert rec_pf.slot_idle is True
        assert rec_pf.restarted_server is False
        assert srv.pid == original_pid

        tok_dec = CancellationToken()
        res_dec = srv.client.stream_chat_completion(
            messages=[{"role": "user", "content": "Write a 1500-word essay."}],
            max_tokens=512,
            cancel_token=tok_dec,
            on_delta=lambda _k, _c: tok_dec.cancel("cancel_decode"),
        )
        assert res_dec.status == "cancelled"
        assert res_dec.interrupted_phase == "decode"
        assert res_dec.chunks_received <= 3
        rec_dec = srv.ensure_slot_released_or_restart(grace_seconds=3.0, budget=budget)
        assert rec_dec.slot_idle is True
        assert rec_dec.restarted_server is False
        assert srv.pid == original_pid
    finally:
        srv.stop()

    # 2. Stuck-slot simulation: server DOES restart ONLY when slot fails to release!
    srv_stuck = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=profile,
        extra_env={"MOCK_STUCK_SLOT": "1"},
    )
    try:
        srv_stuck.start(budget=budget)
        pid_before = srv_stuck.pid
        tok = CancellationToken()
        res = srv_stuck.client.stream_chat_completion(
            messages=[{"role": "user", "content": "Write a 1500-word essay."}],
            max_tokens=512,
            cancel_token=tok,
            on_delta=lambda _k, _c: tok.cancel("cancel_stuck"),
        )
        assert res.status == "cancelled"
        rec = srv_stuck.ensure_slot_released_or_restart(grace_seconds=0.6, budget=budget)
        assert rec.restarted_server is True
        assert rec.slot_idle is True
        assert srv_stuck.pid != pid_before
    finally:
        srv_stuck.stop()
