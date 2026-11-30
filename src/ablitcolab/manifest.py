"""Pinned model identity, llama.cpp revision provenance, sampling defaults, and serving profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from importlib import resources
from pathlib import Path
from typing import Any


SUPPORTED_REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "xhigh")
DEFAULT_BATCH_REASONING_EFFORT: str = "medium"
QUALIFICATION_REASONING_EFFORT: str = "low"
DEFAULT_RESERVED_OUTPUT_TOKENS: int = 4096
QUALIFICATION_CONTEXT_LADDER: tuple[int, ...] = (262_144, 131_072, 65_536)
KV_CACHE_TYPE_LADDER: tuple[tuple[str, str], ...] = (("f16", "f16"), ("q8_0", "q8_0"))

# Qwen3.8-Flash-Next QSA attention layout:
# 12 QSA layers x ctx x 2 KV heads x 256 head_dim x 2 (K and V)
QWEN4EXP_QSA_LAYERS: int = 12
QWEN4EXP_KV_HEADS: int = 2
QWEN4EXP_HEAD_DIM: int = 256


@dataclass(frozen=True)
class ModelFileSpec:
    """Immutable metadata for a single GGUF file in a pinned Hugging Face revision."""

    filename: str
    size_bytes: int
    git_oid: str
    sha256: str | None = None
    xet_hash: str | None = None

    def with_hub_hashes(
        self,
        *,
        sha256: str | None = None,
        xet_hash: str | None = None,
    ) -> "ModelFileSpec":
        return ModelFileSpec(
            filename=self.filename,
            size_bytes=self.size_bytes,
            git_oid=self.git_oid,
            sha256=sha256 if sha256 is not None else self.sha256,
            xet_hash=xet_hash if xet_hash is not None else self.xet_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelManifest:
    """Immutable identity of a GGUF checkpoint and optional matching MTP draft sidecar."""

    repo_id: str
    revision: str
    quant_name: str
    architecture: str
    native_context_length: int
    gated: str
    shards: tuple[ModelFileSpec, ...]
    mtp_draft: ModelFileSpec | None = None

    @property
    def primary_shard(self) -> ModelFileSpec:
        return self.shards[0]

    @property
    def target_total_bytes(self) -> int:
        return sum(shard.size_bytes for shard in self.shards)

    @property
    def mtp_draft_bytes(self) -> int:
        return self.mtp_draft.size_bytes if self.mtp_draft is not None else 0

    @property
    def combined_total_bytes(self) -> int:
        return self.target_total_bytes + self.mtp_draft_bytes

    def required_files(self, *, include_mtp: bool = False) -> tuple[ModelFileSpec, ...]:
        if include_mtp and self.mtp_draft is not None:
            return self.shards + (self.mtp_draft,)
        return self.shards

    def to_dict(self, *, include_mtp: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "quant_name": self.quant_name,
            "architecture": self.architecture,
            "native_context_length": self.native_context_length,
            "gated": self.gated,
            "primary_shard": self.primary_shard.filename,
            "target_total_bytes": self.target_total_bytes,
            "shards": [s.to_dict() for s in self.shards],
        }
        if include_mtp and self.mtp_draft is not None:
            data["mtp_draft"] = self.mtp_draft.to_dict()
            data["combined_total_bytes"] = self.combined_total_bytes
        return data


# Verified against Hugging Face Hub API on 2026-11-30:
# https://huggingface.co/api/models/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF
# Note: repository is gated="auto"; unauthenticated tree queries mask lfs.oid (sha256)
# and xetHash, while returning exact byte sizes and git blob OIDs. Authenticated preflight
# resolves and records the exact LFS sha256 and xetHash into run provenance.
BASELINE_MODEL_MANIFEST = ModelManifest(
    repo_id="orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
    revision="98eb3357afd966c25cadd082c7f830eafde7aa52",
    quant_name="IQ4_XS",
    architecture="qwen4exp",
    native_context_length=262_144,
    gated="auto",
    shards=(
        ModelFileSpec(
            filename="Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf",
            size_bytes=44_766_155_936,
            git_oid="339646831e724fe46eb51ca4799c263d6840a320",
        ),
        ModelFileSpec(
            filename="Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00002-of-00003.gguf",
            size_bytes=44_735_995_008,
            git_oid="e42b022846167d9c615a9a992e39d8cad4b92121",
        ),
        ModelFileSpec(
            filename="Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00003-of-00003.gguf",
            size_bytes=7_971_004_256,
            git_oid="cf88ce38f35e98098dd6208dcbdbf10d3b6b0df3",
        ),
    ),
    mtp_draft=ModelFileSpec(
        filename="Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf",
        size_bytes=4_135_893_632,
        git_oid="3707e2d9349c71f6111b13a6a26382058ca46827",
    ),
)


@dataclass(frozen=True)
class LlamaCppPin:
    """Pinned CUDA llama.cpp build recipe containing PR #30592 qwen4exp MTP support."""

    repo: str
    upstream_tag: str
    upstream_commit: str
    pr_number: int
    pr_head_repo: str
    pr_head_commit: str
    patch_filename: str
    patch_sha256: str
    verified_mainline_commits: tuple[str, ...] = ()
    required_help_tokens: tuple[str, ...] = (
        "--lazy-mode",
        "--load-mode",
        "--spec-type",
        "draft-mtp",
        "--cache-type-k",
        "--cache-type-v",
        "--jinja",
    )

    @property
    def build_key(self) -> str:
        return f"llama-{self.upstream_tag}-pr{self.pr_number}-{self.patch_sha256[:12]}"

    def load_patch_bytes(self) -> bytes:
        patch_resource = resources.files("ablitcolab").joinpath("patches", self.patch_filename)
        data = patch_resource.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != self.patch_sha256:
            raise ValueError(
                f"Vendored patch {self.patch_filename} SHA256 mismatch: "
                f"expected {self.patch_sha256}, got {digest}"
            )
        return data

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "upstream_tag": self.upstream_tag,
            "upstream_commit": self.upstream_commit,
            "pr_number": self.pr_number,
            "pr_head_repo": self.pr_head_repo,
            "pr_head_commit": self.pr_head_commit,
            "patch_filename": self.patch_filename,
            "patch_sha256": self.patch_sha256,
            "build_key": self.build_key,
            "verified_mainline_commits": list(self.verified_mainline_commits),
            "required_help_tokens": list(self.required_help_tokens),
        }


LLAMA_CPP_PIN = LlamaCppPin(
    repo="ggml-org/llama.cpp",
    upstream_tag="b12858",
    upstream_commit="bf062c60187c94a50aa292ed79fda3e1f0e03ab1",
    pr_number=30592,
    pr_head_repo="GlassOnTin/llama.cpp",
    pr_head_commit="98fd535f104720d35eed43d127dd83013aafabed",
    patch_filename="llama_cpp_pr30592_qwen4exp_mtp.patch",
    patch_sha256="c745ac5a22b74256438d27e78bec03e813bb6f2fcdf4b1ee89beb8ea7bf858f6",
    # Keep empty until PR #30592 or equivalent qwen4exp MTP sidecar fixes land in mainline.
    verified_mainline_commits=(),
)


@dataclass(frozen=True)
class SamplingConfig:
    """Model-card sampling defaults for Qwen3.8-Flash-Next."""

    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repeat_penalty: float = 1.0
    enable_thinking: bool = True
    reasoning_effort: str = DEFAULT_BATCH_REASONING_EFFORT
    preserve_thinking: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.enable_thinking and self.reasoning_effort not in SUPPORTED_REASONING_EFFORTS:
            raise ValueError(
                f"Unsupported reasoning_effort={self.reasoning_effort!r}; "
                f"pinned Qwen3.8-Flash-Next template supports {SUPPORTED_REASONING_EFFORTS}"
            )
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")

    @classmethod
    def thinking_defaults(
        cls,
        *,
        reasoning_effort: str = DEFAULT_BATCH_REASONING_EFFORT,
        preserve_thinking: bool = True,
        seed: int | None = None,
    ) -> "SamplingConfig":
        """Official Qwen3.8-Flash-Next thinking-mode sampling defaults."""
        return cls(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            presence_penalty=0.0,
            repeat_penalty=1.0,
            enable_thinking=True,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            seed=seed,
        )

    @classmethod
    def instruct_defaults(cls, *, seed: int | None = None) -> "SamplingConfig":
        """Official Qwen3.8-Flash-Next non-thinking (instruct) sampling defaults."""
        return cls(
            temperature=0.7,
            top_p=0.80,
            top_k=20,
            min_p=0.0,
            presence_penalty=1.5,
            repeat_penalty=1.0,
            enable_thinking=False,
            reasoning_effort=DEFAULT_BATCH_REASONING_EFFORT,
            preserve_thinking=False,
            seed=seed,
        )

    def with_overrides(self, overrides: dict[str, Any] | None) -> "SamplingConfig":
        if not overrides:
            return self
        data = asdict(self)
        for key, value in overrides.items():
            if key not in data:
                raise ValueError(f"Unknown sampling override field: {key!r}")
            data[key] = value
        return SamplingConfig(**data)

    def chat_template_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "enable_thinking": self.enable_thinking,
            "preserve_thinking": self.preserve_thinking,
        }
        if self.enable_thinking:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs

    def to_request_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "repeat_penalty": self.repeat_penalty,
            "chat_template_kwargs": self.chat_template_kwargs(),
        }
        if self.enable_thinking:
            fields["reasoning_effort"] = self.reasoning_effort
        if self.seed is not None:
            fields["seed"] = self.seed
        return fields

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ServingProfile:
    """Exact llama-server configuration for a V1 serving run."""

    host: str = "127.0.0.1"
    port: int = 8080
    ctx_size: int = 262_144
    n_slots: int = 1
    flash_attn: str = "on"
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    load_mode: str = "mmap"
    lazy_mode: str = "on"
    gpu_layers: str = "auto"
    jinja: bool = True
    enable_mtp: bool = False
    spec_type: str = "draft-mtp"
    spec_draft_n_max: int = 2
    reserved_output_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.ctx_size <= 0:
            raise ValueError(f"ctx_size must be positive, got {self.ctx_size}")
        if self.n_slots != 1:
            raise ValueError(f"V1 requires single-slot serving (n_slots=1), got {self.n_slots}")
        if self.load_mode != "mmap":
            raise ValueError(f"V1 requires --load-mode mmap, got {self.load_mode!r}")
        if self.lazy_mode != "on":
            raise ValueError(f"V1 requires --lazy-mode on, got {self.lazy_mode!r}")
        if self.flash_attn not in ("on", "off", "auto"):
            raise ValueError(f"Invalid flash_attn={self.flash_attn!r}")
        if self.spec_draft_n_max <= 0:
            raise ValueError(f"spec_draft_n_max must be positive, got {self.spec_draft_n_max}")

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def estimated_attention_kv_bytes(self) -> int:
        """Estimate raw QSA attention KV payload bytes for K and V.

        At 262,144 tokens with f16 K and V:
        12 layers * 262,144 * 2 KV heads * 256 head_dim * 2 (K+V) * 2 bytes = 6 GiB.
        """
        bytes_per_elem = {
            "f32": 4.0,
            "f16": 2.0,
            "bf16": 2.0,
            "q8_0": 34.0 / 32.0,  # 32 int8 weights + 2-byte f16 scale per block
            "q4_0": 18.0 / 32.0,
        }
        k_bpe = bytes_per_elem.get(self.cache_type_k, 2.0)
        v_bpe = bytes_per_elem.get(self.cache_type_v, 2.0)
        elems_per_side = QWEN4EXP_QSA_LAYERS * self.ctx_size * QWEN4EXP_KV_HEADS * QWEN4EXP_HEAD_DIM
        return int(round(elems_per_side * (k_bpe + v_bpe)))

    def with_changes(self, **kwargs: Any) -> "ServingProfile":
        data = asdict(self)
        data["extra_args"] = tuple(data["extra_args"])
        data.update(kwargs)
        return ServingProfile(**data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["extra_args"] = list(self.extra_args)
        data["estimated_attention_kv_gib"] = round(self.estimated_attention_kv_bytes() / (1024**3), 3)
        return data


def compute_file_sha256(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream-compute SHA256 hex digest for a local file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
