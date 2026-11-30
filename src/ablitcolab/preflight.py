"""Preflight verification, pinned CUDA llama-server provisioning, and Xet shard download."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable

from ablitcolab.deadline import RuntimeBudget, utc_now_iso
from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    LlamaCppPin,
    ModelFileSpec,
    ModelManifest,
    compute_file_sha256,
)
from ablitcolab.metrics import GpuSnapshot, read_host_meminfo_mib, query_nvidia_smi


DEFAULT_RUNTIME_OVERHEAD_BYTES: int = 4 * 1024**3  # 4 GiB for logs, build/runtime scratch
DEFAULT_DISK_MARGIN_BYTES: int = 8 * 1024**3  # 8 GiB safety margin


class PreflightError(RuntimeError):
    """Raised when preflight fails prior to model weight download."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass(frozen=True)
class BinaryVerificationResult:
    ok: bool
    binary_path: str
    binary_sha256: str | None
    build_id: str | None
    commit_hash: str | None
    version_output: str
    provenance_source: str | None
    qwen4exp_mtp_verified: bool
    missing_help_tokens: tuple[str, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["missing_help_tokens"] = list(self.missing_help_tokens)
        return data


@dataclass(frozen=True)
class DiskPreflightResult:
    ok: bool
    model_dir: str
    volume_total_bytes: int
    volume_free_bytes: int
    missing_files: tuple[str, ...]
    missing_bytes: int
    staging_bytes: int
    runtime_overhead_bytes: int
    margin_bytes: int
    required_bytes: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["missing_files"] = list(self.missing_files)
        return data


@dataclass(frozen=True)
class HubPreflightResult:
    ok: bool
    repo_id: str
    revision: str
    gated: str | bool | None
    resolved_files: tuple[ModelFileSpec, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "gated": self.gated,
            "resolved_files": [f.to_dict() for f in self.resolved_files],
            "error": self.error,
        }


@dataclass(frozen=True)
class PreflightReport:
    ok: bool
    checked_at_utc: str
    gpu: GpuSnapshot | None
    host_ram_total_mib: float | None
    host_ram_available_mib: float | None
    disk: DiskPreflightResult | None
    hub: HubPreflightResult | None
    binary: BinaryVerificationResult | None
    failure_code: str | None = None
    failure_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_at_utc": self.checked_at_utc,
            "gpu": self.gpu.to_dict() if self.gpu is not None else "unavailable",
            "host_ram_total_mib": (
                round(self.host_ram_total_mib, 2)
                if self.host_ram_total_mib is not None
                else "unavailable"
            ),
            "host_ram_available_mib": (
                round(self.host_ram_available_mib, 2)
                if self.host_ram_available_mib is not None
                else "unavailable"
            ),
            "disk": self.disk.to_dict() if self.disk is not None else None,
            "hub": self.hub.to_dict() if self.hub is not None else None,
            "binary": self.binary.to_dict() if self.binary is not None else None,
            "failure_code": self.failure_code,
            "failure_message": self.failure_message,
        }


@dataclass(frozen=True)
class DownloadResult:
    ok: bool
    model_dir: str
    primary_shard_path: str
    mtp_draft_path: str | None
    downloaded_files: tuple[str, ...]
    reused_files: tuple[str, ...]
    download_time_seconds: float
    xet_enabled: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["downloaded_files"] = list(self.downloaded_files)
        data["reused_files"] = list(self.reused_files)
        return data


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve Hugging Face token from explicit arg, env vars, or Colab Secrets without logging it."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get("HF_TOKEN")
        if secret and str(secret).strip():
            return str(secret).strip()
    except Exception:
        pass
    return None


def parse_llama_version_output(output: str) -> tuple[str | None, str | None]:
    """Extract (build_id, commit_hash) from `llama-server --version` output.

    Example llama.cpp output:
      version: 12858 (bf062c601)
      built with GNU 13.3.0 for Linux x86_64
    """
    build_id: str | None = None
    commit_hash: str | None = None

    m = re.search(r"version:\s*(\d+)\s*\(([0-9a-fA-F]{7,40})\)", output)
    if m:
        build_id = f"b{m.group(1)}"
        commit_hash = m.group(2).lower()
        return build_id, commit_hash

    m_tag = re.search(r"\b(b\d{4,6})\b", output)
    if m_tag:
        build_id = m_tag.group(1)
    m_sha = re.search(r"\b([0-9a-fA-F]{7,40})\b", output)
    if m_sha:
        commit_hash = m_sha.group(1).lower()
    return build_id, commit_hash


def _commit_matches_prefix(candidate: str | None, pinned: str) -> bool:
    if not candidate:
        return False
    c = candidate.lower().strip()
    p = pinned.lower().strip()
    if len(c) < 7:
        return False
    return p.startswith(c) or c.startswith(p)


def verify_llama_server_binary(
    binary_path: str | Path,
    *,
    pin: LlamaCppPin = LLAMA_CPP_PIN,
    provenance_path: str | Path | None = None,
    timeout_seconds: float = 15.0,
) -> BinaryVerificationResult:
    """Strictly verify pinned CUDA llama-server binary revision provenance and CLI flags.

    Generic `--help` flag presence alone never passes: the binary must either come
    from a verified mainline revision listed in `pin.verified_mainline_commits` or
    carry a SHA256-matched `build_provenance.json` proving PR #30592 (or verified
    equivalent qwen4exp self-contained draft support) was built into this binary.
    """
    path = Path(binary_path)
    if not path.exists() or not path.is_file():
        return BinaryVerificationResult(
            ok=False,
            binary_path=str(path),
            binary_sha256=None,
            build_id=None,
            commit_hash=None,
            version_output="",
            provenance_source=None,
            qwen4exp_mtp_verified=False,
            missing_help_tokens=pin.required_help_tokens,
            error=f"llama-server binary not found at {path}",
        )
    if not os.access(path, os.X_OK):
        return BinaryVerificationResult(
            ok=False,
            binary_path=str(path),
            binary_sha256=None,
            build_id=None,
            commit_hash=None,
            version_output="",
            provenance_source=None,
            qwen4exp_mtp_verified=False,
            missing_help_tokens=pin.required_help_tokens,
            error=f"llama-server binary is not executable: {path}",
        )

    binary_sha256 = compute_file_sha256(path)

    # 1. Inspect --version
    try:
        ver_proc = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return BinaryVerificationResult(
            ok=False,
            binary_path=str(path),
            binary_sha256=binary_sha256,
            build_id=None,
            commit_hash=None,
            version_output="",
            provenance_source=None,
            qwen4exp_mtp_verified=False,
            missing_help_tokens=pin.required_help_tokens,
            error=f"Failed executing llama-server --version: {exc}",
        )
    version_output = ((ver_proc.stdout or "") + "\n" + (ver_proc.stderr or "")).strip()
    if ver_proc.returncode != 0:
        return BinaryVerificationResult(
            ok=False,
            binary_path=str(path),
            binary_sha256=binary_sha256,
            build_id=None,
            commit_hash=None,
            version_output=version_output,
            provenance_source=None,
            qwen4exp_mtp_verified=False,
            missing_help_tokens=pin.required_help_tokens,
            error=f"llama-server --version exited with code {ver_proc.returncode}",
        )
    build_id, commit_hash = parse_llama_version_output(version_output)

    # 2. Verify qwen4exp PR #30592 (or verified mainline equivalent) provenance
    provenance_source: str | None = None
    qwen4exp_mtp_verified = False
    provenance_err: str | None = None

    if any(_commit_matches_prefix(commit_hash, rev) for rev in pin.verified_mainline_commits):
        qwen4exp_mtp_verified = True
        provenance_source = "verified_mainline_commit"
    else:
        prov_file = (
            Path(provenance_path)
            if provenance_path is not None
            else path.parent / "build_provenance.json"
        )
        if not prov_file.exists():
            provenance_err = (
                f"Binary commit {commit_hash!r} is not in verified_mainline_commits and "
                f"no build_provenance.json found at {prov_file}. Generic CLI flags alone "
                f"cannot verify PR #{pin.pr_number} qwen4exp MTP support."
            )
        else:
            try:
                prov = json.loads(prov_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                provenance_err = f"Failed reading build provenance {prov_file}: {exc}"
            else:
                prov_sha = str(prov.get("binary_sha256", "")).lower()
                prov_support = prov.get("qwen4exp_mtp_support")
                prov_pr = prov.get("pr_number")
                prov_patch_sha = str(prov.get("patch_sha256", "")).lower()
                prov_pr_commit = str(prov.get("pr_head_commit", "")).lower()
                prov_upstream = str(prov.get("upstream_commit", "")).lower()

                if prov_sha != binary_sha256:
                    provenance_err = (
                        f"build_provenance.json binary_sha256 mismatch: "
                        f"expected {prov_sha}, actual {binary_sha256}"
                    )
                elif prov_support not in ("pr30592_verified", "verified_equivalent"):
                    provenance_err = (
                        f"build_provenance.json qwen4exp_mtp_support={prov_support!r} is not verified"
                    )
                elif prov_support == "pr30592_verified" and not (
                    prov_pr == pin.pr_number
                    and (
                        prov_patch_sha == pin.patch_sha256
                        or _commit_matches_prefix(prov_pr_commit, pin.pr_head_commit)
                    )
                ):
                    provenance_err = (
                        f"build_provenance.json PR #{pin.pr_number} patch_sha256 / pr_head_commit "
                        f"does not match pinned recipe"
                    )
                elif commit_hash and prov_upstream and not (
                    _commit_matches_prefix(commit_hash, prov_upstream)
                    or _commit_matches_prefix(commit_hash, prov_pr_commit)
                ):
                    provenance_err = (
                        f"llama-server --version commit {commit_hash!r} does not match "
                        f"build_provenance.json upstream_commit={prov_upstream!r}"
                    )
                else:
                    qwen4exp_mtp_verified = True
                    provenance_source = str(prov_file)

    # 3. Inspect --help for required V1 flags
    try:
        help_proc = subprocess.run(
            [str(path), "--help"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return BinaryVerificationResult(
            ok=False,
            binary_path=str(path),
            binary_sha256=binary_sha256,
            build_id=build_id,
            commit_hash=commit_hash,
            version_output=version_output,
            provenance_source=provenance_source,
            qwen4exp_mtp_verified=qwen4exp_mtp_verified,
            missing_help_tokens=pin.required_help_tokens,
            error=f"Failed executing llama-server --help: {exc}",
        )
    help_text = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    missing_tokens = tuple(tok for tok in pin.required_help_tokens if tok not in help_text)

    if not qwen4exp_mtp_verified:
        return BinaryVerificationResult(
            ok=False,
            binary_path=str(path),
            binary_sha256=binary_sha256,
            build_id=build_id,
            commit_hash=commit_hash,
            version_output=version_output,
            provenance_source=provenance_source,
            qwen4exp_mtp_verified=False,
            missing_help_tokens=missing_tokens,
            error=provenance_err or "qwen4exp MTP support not verified",
        )
    if missing_tokens:
        return BinaryVerificationResult(
            ok=False,
            binary_path=str(path),
            binary_sha256=binary_sha256,
            build_id=build_id,
            commit_hash=commit_hash,
            version_output=version_output,
            provenance_source=provenance_source,
            qwen4exp_mtp_verified=True,
            missing_help_tokens=missing_tokens,
            error=f"llama-server --help is missing required tokens: {', '.join(missing_tokens)}",
        )

    return BinaryVerificationResult(
        ok=True,
        binary_path=str(path),
        binary_sha256=binary_sha256,
        build_id=build_id or pin.upstream_tag,
        commit_hash=commit_hash,
        version_output=version_output,
        provenance_source=provenance_source,
        qwen4exp_mtp_verified=True,
        missing_help_tokens=(),
    )


def build_pinned_llama_server(
    output_dir: str | Path,
    *,
    pin: LlamaCppPin = LLAMA_CPP_PIN,
    cuda_arch: str = "80",
    drive_cache_dir: str | Path | None = None,
    budget: RuntimeBudget | None = None,
    jobs: int | None = None,
) -> Path:
    """Provision verified CUDA llama-server binary (from Drive cache or clean pinned build).

    Checks `drive_cache_dir / pin.build_key` first. If absent or unverified, clones
    `ggml-org/llama.cpp` at `pin.upstream_commit`, applies the SHA256-verified vendored
    PR #30592 patch, builds `llama-server` with CUDA for `cuda_arch` (default sm_80 A100),
    writes `build_provenance.json`, verifies the binary, and caches it back to Drive.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_bin = out_dir / "llama-server"
    local_prov = out_dir / "build_provenance.json"

    # 1. Reuse already verified local binary
    if local_bin.exists():
        check = verify_llama_server_binary(local_bin, pin=pin)
        if check.ok:
            return local_bin

    # 2. Reuse verified binary cached on Drive
    cache_subdir = Path(drive_cache_dir) / pin.build_key if drive_cache_dir is not None else None
    if cache_subdir is not None and (cache_subdir / "llama-server").exists():
        shutil.copy2(cache_subdir / "llama-server", local_bin)
        os.chmod(local_bin, 0o755)
        if (cache_subdir / "build_provenance.json").exists():
            shutil.copy2(cache_subdir / "build_provenance.json", local_prov)
        # Copy any companion shared libraries if present
        for so_file in cache_subdir.glob("*.so*"):
            shutil.copy2(so_file, out_dir / so_file.name)
        check = verify_llama_server_binary(local_bin, pin=pin)
        if check.ok:
            return local_bin

    # 3. Build from pinned upstream commit + verified PR #30592 patch
    patch_bytes = pin.load_patch_bytes()
    build_jobs = jobs or max(2, os.cpu_count() or 4)

    def _run_step(cmd: list[str], cwd: Path) -> None:
        timeout = budget.bound_work_timeout(1800.0) if budget is not None else 1800.0
        if budget is not None and timeout <= 0:
            raise PreflightError("deadline_exceeded", "Runtime budget expired during llama.cpp build")
        proc = subprocess.run(cmd, cwd=str(cwd), timeout=timeout, check=False)
        if proc.returncode != 0:
            raise PreflightError(
                "llama_build_failed",
                f"Command failed (rc={proc.returncode}): {' '.join(cmd)}",
            )

    with tempfile.TemporaryDirectory(prefix="ablitcolab-llama-build-") as tmp_str:
        tmp_dir = Path(tmp_str)
        src_dir = tmp_dir / "llama.cpp"
        patch_file = tmp_dir / pin.patch_filename
        patch_file.write_bytes(patch_bytes)

        _run_step(["git", "init", str(src_dir)], tmp_dir)
        _run_step(
            ["git", "remote", "add", "origin", f"https://github.com/{pin.repo}.git"],
            src_dir,
        )
        _run_step(
            ["git", "fetch", "--depth", "1", "origin", pin.upstream_commit],
            src_dir,
        )
        _run_step(["git", "checkout", "--detach", "FETCH_HEAD"], src_dir)
        _run_step(["git", "apply", "--check", str(patch_file)], src_dir)
        _run_step(["git", "apply", str(patch_file)], src_dir)

        build_dir = src_dir / "build"
        _run_step(
            [
                "cmake",
                "-S",
                str(src_dir),
                "-B",
                str(build_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_SHARED_LIBS=OFF",
                "-DGGML_CUDA=ON",
                f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
                "-DLLAMA_CURL=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
            ],
            src_dir,
        )
        _run_step(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                "Release",
                "-j",
                str(build_jobs),
                "--target",
                "llama-server",
            ],
            src_dir,
        )

        built_bin = build_dir / "bin" / "llama-server"
        if not built_bin.exists():
            raise PreflightError("llama_build_failed", f"Expected built binary at {built_bin}")

        shutil.copy2(built_bin, local_bin)
        os.chmod(local_bin, 0o755)
        bin_sha = compute_file_sha256(local_bin)

        ver_proc = subprocess.run(
            [str(local_bin), "--version"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        build_id, commit_hash = parse_llama_version_output(
            (ver_proc.stdout or "") + "\n" + (ver_proc.stderr or "")
        )

        provenance = {
            "built_at_utc": utc_now_iso(),
            "repo": pin.repo,
            "upstream_tag": pin.upstream_tag,
            "upstream_commit": pin.upstream_commit,
            "pr_number": pin.pr_number,
            "pr_head_repo": pin.pr_head_repo,
            "pr_head_commit": pin.pr_head_commit,
            "patch_filename": pin.patch_filename,
            "patch_sha256": pin.patch_sha256,
            "qwen4exp_mtp_support": "pr30592_verified",
            "cuda_arch": cuda_arch,
            "build_id": build_id or pin.upstream_tag,
            "commit_hash": commit_hash,
            "binary_sha256": bin_sha,
        }
        local_prov.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    verified = verify_llama_server_binary(local_bin, pin=pin)
    if not verified.ok:
        raise PreflightError(
            "binary_verification_failed",
            verified.error or "Newly built llama-server failed verification",
            verified.to_dict(),
        )

    if cache_subdir is not None:
        try:
            cache_subdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_bin, cache_subdir / "llama-server")
            shutil.copy2(local_prov, cache_subdir / "build_provenance.json")
        except OSError:
            pass  # Best-effort Drive cache; local binary is already verified

    return local_bin


def check_disk_space(
    model_dir: str | Path,
    *,
    manifest: ModelManifest = BASELINE_MODEL_MANIFEST,
    include_mtp: bool = True,
    runtime_overhead_bytes: int = DEFAULT_RUNTIME_OVERHEAD_BYTES,
    margin_bytes: int = DEFAULT_DISK_MARGIN_BYTES,
    staging_bytes: int | None = None,
) -> DiskPreflightResult:
    """Compute required space on the actual download volume from missing shards + staging + margin."""
    target_dir = Path(model_dir)
    # Find nearest existing ancestor to inspect the actual mounted filesystem
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)

    missing_files: list[str] = []
    missing_bytes = 0
    max_missing_file_bytes = 0

    for spec in manifest.required_files(include_mtp=include_mtp):
        local_path = target_dir / spec.filename
        if local_path.exists() and local_path.stat().st_size == spec.size_bytes:
            continue
        missing_files.append(spec.filename)
        missing_bytes += spec.size_bytes
        max_missing_file_bytes = max(max_missing_file_bytes, spec.size_bytes)

    effective_staging = (
        staging_bytes if staging_bytes is not None else (max_missing_file_bytes if missing_files else 0)
    )
    required_bytes = missing_bytes + effective_staging + runtime_overhead_bytes + margin_bytes
    ok = usage.free >= required_bytes
    err = None
    if not ok:
        err = (
            f"Insufficient disk space on {probe}: free={usage.free / 1024**3:.2f} GiB, "
            f"required={required_bytes / 1024**3:.2f} GiB "
            f"(missing={missing_bytes / 1024**3:.2f} GiB + staging={effective_staging / 1024**3:.2f} GiB "
            f"+ runtime={runtime_overhead_bytes / 1024**3:.2f} GiB + margin={margin_bytes / 1024**3:.2f} GiB)"
        )

    return DiskPreflightResult(
        ok=ok,
        model_dir=str(target_dir),
        volume_total_bytes=usage.total,
        volume_free_bytes=usage.free,
        missing_files=tuple(missing_files),
        missing_bytes=missing_bytes,
        staging_bytes=effective_staging,
        runtime_overhead_bytes=runtime_overhead_bytes,
        margin_bytes=margin_bytes,
        required_bytes=required_bytes,
        error=err,
    )


def _is_masked_hash(val: Any) -> bool:
    if not isinstance(val, str) or not val:
        return True
    return set(val) == {"*"}


def verify_hf_gated_access(
    *,
    manifest: ModelManifest = BASELINE_MODEL_MANIFEST,
    include_mtp: bool = True,
    token: str | None = None,
    hf_api: Any | None = None,
) -> HubPreflightResult:
    """Verify gated Hugging Face access and pinned shard metadata before downloading any weight."""
    resolved_token = resolve_hf_token(token)
    if hf_api is None:
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            return HubPreflightResult(
                ok=False,
                repo_id=manifest.repo_id,
                revision=manifest.revision,
                gated=manifest.gated,
                resolved_files=(),
                error=f"huggingface_hub is not installed: {exc}",
            )
        api = HfApi(token=resolved_token)
    else:
        api = hf_api

    required = manifest.required_files(include_mtp=include_mtp)
    filenames = [spec.filename for spec in required]

    try:
        info = api.model_info(repo_id=manifest.repo_id, revision=manifest.revision)
    except Exception as exc:
        return HubPreflightResult(
            ok=False,
            repo_id=manifest.repo_id,
            revision=manifest.revision,
            gated=manifest.gated,
            resolved_files=(),
            error=f"Hugging Face Hub model_info failed for {manifest.repo_id}@{manifest.revision}: {exc}",
        )

    gated_flag = getattr(info, "gated", manifest.gated)
    is_gated = bool(gated_flag) and str(gated_flag).strip().lower() not in ("false", "none", "0")
    if is_gated and not resolved_token and hf_api is None:
        return HubPreflightResult(
            ok=False,
            repo_id=manifest.repo_id,
            revision=manifest.revision,
            gated=gated_flag,
            resolved_files=(),
            error=(
                f"Repository {manifest.repo_id} is gated ({gated_flag!r}) and no HF_TOKEN was provided. "
                "Accept the model terms on Hugging Face and store HF_TOKEN in Colab Secrets."
            ),
        )

    try:
        paths_info = api.get_paths_info(
            repo_id=manifest.repo_id,
            paths=filenames,
            revision=manifest.revision,
            repo_type="model",
        )
    except Exception as exc:
        return HubPreflightResult(
            ok=False,
            repo_id=manifest.repo_id,
            revision=manifest.revision,
            gated=gated_flag,
            resolved_files=(),
            error=f"Gated access or file metadata lookup failed at {manifest.revision}: {exc}",
        )

    by_path = {getattr(item, "path", getattr(item, "rfilename", "")): item for item in paths_info}
    resolved_specs: list[ModelFileSpec] = []
    for spec in required:
        item = by_path.get(spec.filename)
        if item is None:
            return HubPreflightResult(
                ok=False,
                repo_id=manifest.repo_id,
                revision=manifest.revision,
                gated=gated_flag,
                resolved_files=tuple(resolved_specs),
                error=f"Pinned file missing from revision {manifest.revision}: {spec.filename}",
            )
        remote_size = getattr(item, "size", None)
        if remote_size is not None and int(remote_size) != spec.size_bytes:
            return HubPreflightResult(
                ok=False,
                repo_id=manifest.repo_id,
                revision=manifest.revision,
                gated=gated_flag,
                resolved_files=tuple(resolved_specs),
                error=(
                    f"Size mismatch for {spec.filename} at {manifest.revision}: "
                    f"expected {spec.size_bytes}, got {remote_size}"
                ),
            )
        lfs = getattr(item, "lfs", None)
        lfs_sha = None
        if lfs is not None:
            raw_sha = getattr(lfs, "sha256", None) or (
                lfs.get("sha256") if isinstance(lfs, dict) else None
            ) or (lfs.get("oid") if isinstance(lfs, dict) else None)
            if not _is_masked_hash(raw_sha):
                lfs_sha = str(raw_sha)
        raw_xet = getattr(item, "xet_file_data", None)
        xet_hash = None
        if raw_xet is not None:
            cand = getattr(raw_xet, "file_hash", None) or (
                raw_xet.get("file_hash") if isinstance(raw_xet, dict) else None
            )
            if not _is_masked_hash(cand):
                xet_hash = str(cand)
        if is_gated and lfs is not None and lfs_sha is None and xet_hash is None:
            return HubPreflightResult(
                ok=False,
                repo_id=manifest.repo_id,
                revision=manifest.revision,
                gated=gated_flag,
                resolved_files=tuple(resolved_specs),
                error=(
                    f"Gated access not granted for {manifest.repo_id} (file hashes remain masked "
                    f"for {spec.filename}). Accept the repository conditions on Hugging Face."
                ),
            )
        resolved_specs.append(spec.with_hub_hashes(sha256=lfs_sha, xet_hash=xet_hash))

    # Perform lightweight authenticated HEAD check against shard 1 resolve URL if real HF Hub is used
    if is_gated and resolved_token and hf_api is None:
        try:
            from huggingface_hub import get_hf_file_metadata, hf_hub_url

            url = hf_hub_url(
                repo_id=manifest.repo_id,
                filename=manifest.primary_shard.filename,
                revision=manifest.revision,
            )
            get_hf_file_metadata(url=url, token=resolved_token, timeout=15.0)
        except Exception as exc:
            return HubPreflightResult(
                ok=False,
                repo_id=manifest.repo_id,
                revision=manifest.revision,
                gated=gated_flag,
                resolved_files=tuple(resolved_specs),
                error=f"Gated download authorization check failed: {exc}",
            )

    return HubPreflightResult(
        ok=True,
        repo_id=manifest.repo_id,
        revision=manifest.revision,
        gated=gated_flag,
        resolved_files=tuple(resolved_specs),
    )


def run_preflight(
    *,
    model_dir: str | Path,
    llama_server_path: str | Path,
    manifest: ModelManifest = BASELINE_MODEL_MANIFEST,
    pin: LlamaCppPin = LLAMA_CPP_PIN,
    include_mtp: bool = True,
    require_a100_80gb: bool = True,
    min_host_ram_gib: float = 48.0,
    hf_token: str | None = None,
    hf_api: Any | None = None,
    gpu_probe: Callable[[], GpuSnapshot | None] = query_nvidia_smi,
    skip_hub_check: bool = False,
    disk_runtime_overhead_bytes: int = DEFAULT_RUNTIME_OVERHEAD_BYTES,
    disk_margin_bytes: int = DEFAULT_DISK_MARGIN_BYTES,
    disk_staging_bytes: int | None = None,
) -> PreflightReport:
    """Run all V1 preflight checks before downloading any model shard."""
    checked_at = utc_now_iso()
    gpu = gpu_probe()
    ram_total_mib, ram_avail_mib, _ = read_host_meminfo_mib()

    if require_a100_80gb:
        if gpu is None:
            return PreflightReport(
                ok=False,
                checked_at_utc=checked_at,
                gpu=None,
                host_ram_total_mib=ram_total_mib,
                host_ram_available_mib=ram_avail_mib,
                disk=None,
                hub=None,
                binary=None,
                failure_code="gpu_missing",
                failure_message="No NVIDIA GPU detected via nvidia-smi; V1 requires an 80 GB A100.",
            )
        if "A100" not in gpu.name.upper() or gpu.vram_total_mib < 75_000.0:
            return PreflightReport(
                ok=False,
                checked_at_utc=checked_at,
                gpu=gpu,
                host_ram_total_mib=ram_total_mib,
                host_ram_available_mib=ram_avail_mib,
                disk=None,
                hub=None,
                binary=None,
                failure_code="gpu_mismatch",
                failure_message=(
                    f"Detected GPU {gpu.name!r} with {gpu.vram_total_mib:.0f} MiB VRAM; "
                    "V1 requires an 80 GB A100."
                ),
            )

    if ram_total_mib is not None and (ram_total_mib / 1024.0) < min_host_ram_gib:
        return PreflightReport(
            ok=False,
            checked_at_utc=checked_at,
            gpu=gpu,
            host_ram_total_mib=ram_total_mib,
            host_ram_available_mib=ram_avail_mib,
            disk=None,
            hub=None,
            binary=None,
            failure_code="host_ram_insufficient",
            failure_message=(
                f"Host RAM {ram_total_mib / 1024.0:.1f} GiB is below required {min_host_ram_gib:.1f} GiB."
            ),
        )

    disk = check_disk_space(
        model_dir,
        manifest=manifest,
        include_mtp=include_mtp,
        runtime_overhead_bytes=disk_runtime_overhead_bytes,
        margin_bytes=disk_margin_bytes,
        staging_bytes=disk_staging_bytes,
    )
    if not disk.ok:
        return PreflightReport(
            ok=False,
            checked_at_utc=checked_at,
            gpu=gpu,
            host_ram_total_mib=ram_total_mib,
            host_ram_available_mib=ram_avail_mib,
            disk=disk,
            hub=None,
            binary=None,
            failure_code="disk_insufficient",
            failure_message=disk.error,
        )

    binary = verify_llama_server_binary(llama_server_path, pin=pin)
    if not binary.ok:
        return PreflightReport(
            ok=False,
            checked_at_utc=checked_at,
            gpu=gpu,
            host_ram_total_mib=ram_total_mib,
            host_ram_available_mib=ram_avail_mib,
            disk=disk,
            hub=None,
            binary=binary,
            failure_code="binary_mismatch",
            failure_message=binary.error,
        )

    hub: HubPreflightResult | None = None
    if not skip_hub_check:
        hub = verify_hf_gated_access(
            manifest=manifest,
            include_mtp=include_mtp,
            token=hf_token,
            hf_api=hf_api,
        )
        if not hub.ok:
            return PreflightReport(
                ok=False,
                checked_at_utc=checked_at,
                gpu=gpu,
                host_ram_total_mib=ram_total_mib,
                host_ram_available_mib=ram_avail_mib,
                disk=disk,
                hub=hub,
                binary=binary,
                failure_code="hub_access_failed",
                failure_message=hub.error,
            )

    return PreflightReport(
        ok=True,
        checked_at_utc=checked_at,
        gpu=gpu,
        host_ram_total_mib=ram_total_mib,
        host_ram_available_mib=ram_avail_mib,
        disk=disk,
        hub=hub,
        binary=binary,
    )


def download_model_shards(
    model_dir: str | Path,
    *,
    manifest: ModelManifest = BASELINE_MODEL_MANIFEST,
    include_mtp: bool = True,
    hf_token: str | None = None,
    budget: RuntimeBudget | None = None,
    verify_sha256: bool = False,
    downloader: Callable[..., str] | None = None,
) -> DownloadResult:
    """Download all pinned IQ4_XS shards (and optional MTP draft) using Hugging Face Hub + Xet.

    Bounds the download by `budget.remaining_work_seconds()` and records download wall time
    separately from model-load time.
    """
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    token = resolve_hf_token(hf_token)

    # Ensure Xet transfer is enabled by default per design specification
    os.environ.setdefault("HF_HUB_DISABLE_XET", "0")
    xet_enabled = os.environ.get("HF_HUB_DISABLE_XET", "0") not in ("1", "true", "True")

    download_fn: Callable[..., str] | None = downloader

    t0 = time.monotonic()
    downloaded: list[str] = []
    reused: list[str] = []

    required = manifest.required_files(include_mtp=include_mtp)
    for spec in required:
        dest = target_dir / spec.filename
        if dest.exists() and dest.stat().st_size == spec.size_bytes:
            if verify_sha256 and spec.sha256:
                actual_sha = compute_file_sha256(dest)
                if actual_sha == spec.sha256:
                    reused.append(spec.filename)
                    continue
            else:
                reused.append(spec.filename)
                continue

        if download_fn is None:
            from huggingface_hub import hf_hub_download

            download_fn = hf_hub_download

        if budget is not None and budget.work_deadline_expired():
            return DownloadResult(
                ok=False,
                model_dir=str(target_dir),
                primary_shard_path=str(target_dir / manifest.primary_shard.filename),
                mtp_draft_path=(
                    str(target_dir / manifest.mtp_draft.filename)
                    if include_mtp and manifest.mtp_draft is not None
                    else None
                ),
                downloaded_files=tuple(downloaded),
                reused_files=tuple(reused),
                download_time_seconds=round(time.monotonic() - t0, 3),
                xet_enabled=xet_enabled,
                error=f"Runtime work deadline expired before downloading {spec.filename}",
            )

        err_box: list[BaseException] = []

        def _worker(filename: str = spec.filename) -> None:
            try:
                download_fn(
                    repo_id=manifest.repo_id,
                    filename=filename,
                    revision=manifest.revision,
                    local_dir=str(target_dir),
                    token=token,
                )
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)

        thread = threading.Thread(target=_worker, name=f"hf-dl-{spec.filename}", daemon=True)
        thread.start()
        while thread.is_alive():
            if budget is not None and budget.work_deadline_expired():
                return DownloadResult(
                    ok=False,
                    model_dir=str(target_dir),
                    primary_shard_path=str(target_dir / manifest.primary_shard.filename),
                    mtp_draft_path=(
                        str(target_dir / manifest.mtp_draft.filename)
                        if include_mtp and manifest.mtp_draft is not None
                        else None
                    ),
                    downloaded_files=tuple(downloaded),
                    reused_files=tuple(reused),
                    download_time_seconds=round(time.monotonic() - t0, 3),
                    xet_enabled=xet_enabled,
                    error=f"Download of {spec.filename} exceeded remaining runtime deadline",
                )
            thread.join(timeout=0.25)

        if err_box:
            return DownloadResult(
                ok=False,
                model_dir=str(target_dir),
                primary_shard_path=str(target_dir / manifest.primary_shard.filename),
                mtp_draft_path=(
                    str(target_dir / manifest.mtp_draft.filename)
                    if include_mtp and manifest.mtp_draft is not None
                    else None
                ),
                downloaded_files=tuple(downloaded),
                reused_files=tuple(reused),
                download_time_seconds=round(time.monotonic() - t0, 3),
                xet_enabled=xet_enabled,
                error=f"Failed downloading {spec.filename}: {err_box[0]}",
            )

        if not dest.exists():
            return DownloadResult(
                ok=False,
                model_dir=str(target_dir),
                primary_shard_path=str(target_dir / manifest.primary_shard.filename),
                mtp_draft_path=(
                    str(target_dir / manifest.mtp_draft.filename)
                    if include_mtp and manifest.mtp_draft is not None
                    else None
                ),
                downloaded_files=tuple(downloaded),
                reused_files=tuple(reused),
                download_time_seconds=round(time.monotonic() - t0, 3),
                xet_enabled=xet_enabled,
                error=f"Downloaded file not present at expected location: {dest}",
            )

        actual_size = dest.stat().st_size
        if actual_size != spec.size_bytes:
            return DownloadResult(
                ok=False,
                model_dir=str(target_dir),
                primary_shard_path=str(target_dir / manifest.primary_shard.filename),
                mtp_draft_path=(
                    str(target_dir / manifest.mtp_draft.filename)
                    if include_mtp and manifest.mtp_draft is not None
                    else None
                ),
                downloaded_files=tuple(downloaded),
                reused_files=tuple(reused),
                download_time_seconds=round(time.monotonic() - t0, 3),
                xet_enabled=xet_enabled,
                error=(
                    f"Size verification failed for {spec.filename}: "
                    f"expected {spec.size_bytes} bytes, got {actual_size} bytes"
                ),
            )
        if verify_sha256 and spec.sha256:
            actual_sha = compute_file_sha256(dest)
            if actual_sha != spec.sha256:
                return DownloadResult(
                    ok=False,
                    model_dir=str(target_dir),
                    primary_shard_path=str(target_dir / manifest.primary_shard.filename),
                    mtp_draft_path=(
                        str(target_dir / manifest.mtp_draft.filename)
                        if include_mtp and manifest.mtp_draft is not None
                        else None
                    ),
                    downloaded_files=tuple(downloaded),
                    reused_files=tuple(reused),
                    download_time_seconds=round(time.monotonic() - t0, 3),
                    xet_enabled=xet_enabled,
                    error=f"SHA256 mismatch for {spec.filename}: expected {spec.sha256}, got {actual_sha}",
                )
        downloaded.append(spec.filename)

    return DownloadResult(
        ok=True,
        model_dir=str(target_dir),
        primary_shard_path=str(target_dir / manifest.primary_shard.filename),
        mtp_draft_path=(
            str(target_dir / manifest.mtp_draft.filename)
            if include_mtp and manifest.mtp_draft is not None
            else None
        ),
        downloaded_files=tuple(downloaded),
        reused_files=tuple(reused),
        download_time_seconds=round(time.monotonic() - t0, 3),
        xet_enabled=xet_enabled,
    )
