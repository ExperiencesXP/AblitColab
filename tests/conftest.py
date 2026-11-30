"""Shared pytest fixtures for AblitColab V1 tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import sys

import pytest

from ablitcolab.manifest import (
    LLAMA_CPP_PIN,
    ModelFileSpec,
    ModelManifest,
    compute_file_sha256,
)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def free_port() -> int:
    return find_free_port()


@pytest.fixture()
def mock_llama_binary(tmp_path: Path) -> Path:
    """Create an executable mock llama-server + verified PR #30592 build_provenance.json."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).parent / "mock_llama_server.py"
    target = bin_dir / "llama-server"
    wrapper = f"#!{sys.executable}\n" + src.read_text(encoding="utf-8")
    target.write_text(wrapper, encoding="utf-8")
    os.chmod(target, 0o755)

    bin_sha = compute_file_sha256(target)
    prov = {
        "repo": LLAMA_CPP_PIN.repo,
        "upstream_tag": LLAMA_CPP_PIN.upstream_tag,
        "upstream_commit": LLAMA_CPP_PIN.upstream_commit,
        "pr_number": LLAMA_CPP_PIN.pr_number,
        "pr_head_repo": LLAMA_CPP_PIN.pr_head_repo,
        "pr_head_commit": LLAMA_CPP_PIN.pr_head_commit,
        "patch_filename": LLAMA_CPP_PIN.patch_filename,
        "patch_sha256": LLAMA_CPP_PIN.patch_sha256,
        "qwen4exp_mtp_support": "pr30592_verified",
        "cuda_arch": "80",
        "build_id": "b12858",
        "commit_hash": "bf062c601",
        "binary_sha256": bin_sha,
    }
    (bin_dir / "build_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return target


@pytest.fixture()
def tiny_test_manifest_and_files(tmp_path: Path) -> tuple[ModelManifest, Path]:
    """Create tiny valid local shard files + matching ModelManifest for fast end-to-end tests."""
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf": b"GGUF-SHARD-1" * 100,
        "Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00002-of-00003.gguf": b"GGUF-SHARD-2" * 100,
        "Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00003-of-00003.gguf": b"GGUF-SHARD-3" * 50,
        "Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf": b"GGUF-MTP-DRAFT" * 40,
    }
    specs: dict[str, ModelFileSpec] = {}
    for name, data in files.items():
        p = model_dir / name
        p.write_bytes(data)
        specs[name] = ModelFileSpec(
            filename=name,
            size_bytes=len(data),
            git_oid="0" * 40,
            sha256=compute_file_sha256(p),
        )
    manifest = ModelManifest(
        repo_id="orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
        revision="98eb3357afd966c25cadd082c7f830eafde7aa52",
        quant_name="IQ4_XS",
        architecture="qwen4exp",
        native_context_length=262_144,
        gated="auto",
        shards=(
            specs["Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf"],
            specs["Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00002-of-00003.gguf"],
            specs["Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00003-of-00003.gguf"],
        ),
        mtp_draft=specs["Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf"],
    )
    return manifest, model_dir
