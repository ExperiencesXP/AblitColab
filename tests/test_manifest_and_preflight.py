"""Tests for pinned manifests, sampling defaults, binary/disk/hub preflight, storage durability, and redaction."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ablitcolab.deadline import ComputeUnitTracker, RuntimeBudget
from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import GpuSnapshot, redact_secrets
from ablitcolab.preflight import (
    check_disk_space,
    download_model_shards,
    run_preflight,
    verify_hf_gated_access,
    verify_llama_server_binary,
)
from ablitcolab.storage import DurableWriter, SingleWriterLock, SingleWriterLockError, StorageLayout


def test_pinned_manifest_sizes_and_kv_math() -> None:
    assert BASELINE_MODEL_MANIFEST.repo_id == "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF"
    assert BASELINE_MODEL_MANIFEST.revision == "98eb3357afd966c25cadd082c7f830eafde7aa52"
    assert len(BASELINE_MODEL_MANIFEST.shards) == 3
    assert BASELINE_MODEL_MANIFEST.target_total_bytes == 97_473_155_200
    assert BASELINE_MODEL_MANIFEST.mtp_draft_bytes == 4_135_893_632
    assert BASELINE_MODEL_MANIFEST.combined_total_bytes == 101_609_048_832

    profile = ServingProfile()
    # Exact formula from design doc: 12 * 262144 * 2 * 256 * 2 * 2 = 6 GiB
    assert profile.estimated_attention_kv_bytes() == 6 * (1024**3)

    # Vendored PR #30592 patch verifies against pinned SHA256
    patch_bytes = LLAMA_CPP_PIN.load_patch_bytes()
    assert b"LLM_TENSOR_NEXTN_SHARED_HEAD_NORM" in patch_bytes
    assert b"hparams.dsv4_compress_ratios[il] > 0" in patch_bytes


def test_sampling_defaults_and_effort_validation() -> None:
    thinking = SamplingConfig.thinking_defaults(reasoning_effort="medium")
    assert thinking.temperature == 1.0
    assert thinking.top_p == 0.95
    assert thinking.top_k == 20
    assert thinking.min_p == 0.0
    assert thinking.presence_penalty == 0.0
    assert thinking.chat_template_kwargs()["reasoning_effort"] == "medium"

    instruct = SamplingConfig.instruct_defaults()
    assert instruct.enable_thinking is False
    assert instruct.temperature == 0.7
    assert instruct.top_p == 0.80
    assert instruct.presence_penalty == 1.5
    assert "reasoning_effort" not in instruct.chat_template_kwargs()

    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        SamplingConfig.thinking_defaults(reasoning_effort="high")


def test_binary_verification_requires_provenance_not_just_flags(
    mock_llama_binary: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Valid binary with matching build_provenance.json passes
    ok_res = verify_llama_server_binary(mock_llama_binary)
    assert ok_res.ok is True
    assert ok_res.build_id == "b12858"
    assert ok_res.qwen4exp_mtp_verified is True

    # 2. Missing --lazy-mode flag in --help fails even with valid provenance
    monkeypatch.setenv("MOCK_OMIT_HELP_FLAG", "--lazy-mode")
    missing_flag = verify_llama_server_binary(mock_llama_binary)
    assert missing_flag.ok is False
    assert "--lazy-mode" in missing_flag.missing_help_tokens
    monkeypatch.delenv("MOCK_OMIT_HELP_FLAG")

    # 3. Removing build_provenance.json MUST fail even though --help has all required flags!
    prov_path = mock_llama_binary.parent / "build_provenance.json"
    saved_prov = prov_path.read_text(encoding="utf-8")
    prov_path.unlink()
    no_prov = verify_llama_server_binary(mock_llama_binary)
    assert no_prov.ok is False
    assert no_prov.qwen4exp_mtp_verified is False
    assert "Generic CLI flags alone" in (no_prov.error or "")

    # 4. Tampered binary_sha256 in provenance fails
    bad_prov = json.loads(saved_prov)
    bad_prov["binary_sha256"] = "0" * 64
    prov_path.write_text(json.dumps(bad_prov), encoding="utf-8")
    tampered = verify_llama_server_binary(mock_llama_binary)
    assert tampered.ok is False
    assert "binary_sha256 mismatch" in (tampered.error or "")


def test_hub_gated_access_verification(tiny_test_manifest_and_files: tuple) -> None:
    manifest, _model_dir = tiny_test_manifest_and_files

    class FakeHfApiOk:
        def model_info(self, repo_id: str, revision: str) -> object:
            return SimpleNamespace(gated="auto", sha=revision)

        def get_paths_info(self, repo_id: str, paths: list[str], revision: str, repo_type: str) -> list[object]:
            by_name = {f.filename: f for f in manifest.required_files(include_mtp=True)}
            return [
                SimpleNamespace(
                    path=p,
                    size=by_name[p].size_bytes,
                    lfs=SimpleNamespace(sha256=by_name[p].sha256),
                    xet_file_data=SimpleNamespace(file_hash="a" * 64),
                )
                for p in paths
            ]

    res_ok = verify_hf_gated_access(manifest=manifest, include_mtp=True, token="hf_test_valid", hf_api=FakeHfApiOk())
    assert res_ok.ok is True
    assert len(res_ok.resolved_files) == 4
    assert all(f.sha256 for f in res_ok.resolved_files)

    class FakeHfApiMasked(FakeHfApiOk):
        def get_paths_info(self, repo_id: str, paths: list[str], revision: str, repo_type: str) -> list[object]:
            by_name = {f.filename: f for f in manifest.required_files(include_mtp=True)}
            return [
                SimpleNamespace(
                    path=p,
                    size=by_name[p].size_bytes,
                    lfs=SimpleNamespace(sha256="*" * 64),
                    xet_file_data=SimpleNamespace(file_hash="*" * 64),
                )
                for p in paths
            ]

    res_masked = verify_hf_gated_access(
        manifest=manifest, include_mtp=True, token="hf_test_unapproved", hf_api=FakeHfApiMasked()
    )
    assert res_masked.ok is False
    assert "Gated access not granted" in (res_masked.error or "")


def test_preflight_disk_and_gpu_checks(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files

    # Insufficient disk margin fails BEFORE download
    disk_fail = check_disk_space(
        model_dir,
        manifest=manifest,
        include_mtp=True,
        margin_bytes=10**15,  # 1 PB
    )
    assert disk_fail.ok is False

    # Wrong GPU fails when require_a100_80gb=True
    t4_gpu = GpuSnapshot("Tesla T4", "550.54", 15360.0, 100.0, 15260.0)
    pf_gpu = run_preflight(
        model_dir=model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        require_a100_80gb=True,
        gpu_probe=lambda: t4_gpu,
        skip_hub_check=True,
    )
    assert pf_gpu.ok is False
    assert pf_gpu.failure_code == "gpu_mismatch"

    # A100 80GB passes
    a100_gpu = GpuSnapshot("NVIDIA A100-SXM4-80GB", "550.54", 81920.0, 200.0, 81720.0)
    pf_ok = run_preflight(
        model_dir=model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        require_a100_80gb=True,
        min_host_ram_gib=0.0,
        gpu_probe=lambda: a100_gpu,
        skip_hub_check=True,
        disk_runtime_overhead_bytes=0,
        disk_margin_bytes=0,
    )
    assert pf_ok.ok is True


def test_secret_redaction_and_durable_writer_and_locks(tmp_path: Path) -> None:
    dirty = {
        "hf_token": "hf_secretValue1234567890",
        "max_tokens": 4096,
        "prompt_tokens": 1200,
        "completion_tokens": 350,
        "message": "Authorization: Bearer superSecretJwt12345 and hf_AbCdEfGhIjKlMnOpQr",
        "nested": [{"api_key": "sk-1234567890abcdef123456", "safe": "hello"}],
    }
    cleaned = redact_secrets(dirty)
    assert cleaned["hf_token"] == "[REDACTED]"
    assert cleaned["max_tokens"] == 4096
    assert cleaned["prompt_tokens"] == 1200
    assert cleaned["completion_tokens"] == 350
    assert "hf_AbCdEfGhIjKlMnOpQr" not in cleaned["message"]
    assert "superSecretJwt12345" not in cleaned["message"]
    assert cleaned["nested"][0]["api_key"] == "[REDACTED]"
    assert cleaned["nested"][0]["safe"] == "hello"

    # DurableWriter normal write + readback verification
    writer = DurableWriter()
    target = tmp_path / "result.json"
    pub = writer.write_json_verified(target, dirty)
    assert pub.confirmed is True
    assert pub.status == "confirmed"
    on_disk = target.read_text(encoding="utf-8")
    assert "superSecretJwt12345" not in on_disk

    # DurableWriter fault injection marks status='unknown'
    def _boom(_p: Path) -> None:
        raise OSError("Simulated Drive timeout")

    bad_writer = DurableWriter(verify_retries=1, verify_backoff_seconds=0.0, fault_injector=_boom)
    pub_bad = bad_writer.write_json_verified(tmp_path / "fail.json", {"a": 1})
    assert pub_bad.confirmed is False
    assert pub_bad.status == "unknown"

    # SingleWriterLock blocks concurrent writer on same batch directory
    layout = StorageLayout(tmp_path / "colab_llm")
    layout.ensure_dirs()
    with SingleWriterLock(layout.batch_dir, "run_1"):
        with pytest.raises(SingleWriterLockError):
            SingleWriterLock(layout.batch_dir, "run_2").acquire()
    # Released cleanly -> new writer succeeds
    with SingleWriterLock(layout.batch_dir, "run_2"):
        pass


def test_runtime_budget_and_cu_tracker() -> None:
    now = [100.0]
    budget = RuntimeBudget(
        total_budget_seconds=7200.0,
        cleanup_reserve_seconds=300.0,
        clock=lambda: now[0],
    )
    assert budget.remaining_work_seconds() == 6900.0
    assert budget.bound_work_timeout(500.0) == 500.0
    now[0] = 7100.0  # 200s left total -> inside cleanup reserve!
    assert budget.work_deadline_expired() is True
    assert budget.remaining_work_seconds() == 0.0
    assert budget.bound_cleanup_timeout(600.0) == 200.0

    cu_empty = ComputeUnitTracker()
    assert cu_empty.to_dict(accepted_results=5)["accepted_results_per_compute_unit"] == "unavailable"
    cu = ComputeUnitTracker(initial_balance=100.0, final_balance=90.0, displayed_rate_per_hour=13.0)
    assert cu.observed_delta == 10.0
    assert cu.accepted_results_per_cu(25) == 2.5


def test_download_model_shards_reuses_and_verifies_sha256(
    tiny_test_manifest_and_files: tuple,
    tmp_path: Path,
) -> None:
    manifest, existing_dir = tiny_test_manifest_and_files
    # Reuse already verified files
    res_reuse = download_model_shards(
        existing_dir,
        manifest=manifest,
        include_mtp=True,
        verify_sha256=True,
        downloader=lambda **_kw: pytest.fail("Should not call downloader for valid existing shards"),
    )
    assert res_reuse.ok is True
    assert len(res_reuse.reused_files) == 4
    assert len(res_reuse.downloaded_files) == 0

    # Download fresh into empty dir via fake downloader
    fresh_dir = tmp_path / "fresh_models"

    def _fake_dl(*, filename: str, local_dir: str, **_kw: object) -> str:
        src = existing_dir / filename
        dst = Path(local_dir) / filename
        dst.write_bytes(src.read_bytes())
        return str(dst)

    res_dl = download_model_shards(
        fresh_dir,
        manifest=manifest,
        include_mtp=True,
        verify_sha256=True,
        downloader=_fake_dl,
    )
    assert res_dl.ok is True
    assert len(res_dl.downloaded_files) == 4
    assert res_dl.xet_enabled is True
