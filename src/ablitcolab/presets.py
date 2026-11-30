"""Goal-oriented workflow presets, ablit:// pairing tokens, and Pi models.json configuration helpers."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    ModelManifest,
    QWEN27B_MODEL_MANIFEST,
    SamplingConfig,
    ServingProfile,
    get_model_manifest,
)


DEFAULT_GATEWAY_HOST: str = "127.0.0.1"
DEFAULT_GATEWAY_PORT: int = 8787
DEFAULT_GATEWAY_MODEL_ID: str = "ablit-active"
DEFAULT_GATEWAY_API_KEY: str = "ablit-local"


@dataclass(frozen=True)
class WorkflowPreset:
    """Self-describing, set-and-forget preset mapping a user goal to exact serving settings."""

    name: str
    title: str
    release: str  # "V1" | "V2" | "V3"
    mode: str
    description: str
    recommended_for: str
    model_key: str
    model_dir_name: str
    model_alias: str
    ctx_size: int
    n_slots: int = 1
    replica_count: int = 1
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    enable_mtp: bool = False
    spec_draft_n_max: int = 2
    include_mtp_download: bool = True
    default_reasoning_effort: str = "medium"
    preserve_thinking: bool = True
    exposure: str = "none"  # "cloudflared" | "local_ssh" | "none"
    budget_hours: float = 2.0
    idle_timeout_minutes: float = 30.0
    auto_release_runtime: bool = True
    require_a100_80gb: bool = True
    load_mode: str = "mmap"
    lazy_mode: str = "on"
    cache_reuse: int | None = None
    slot_prompt_similarity: float | None = None

    @property
    def manifest(self) -> ModelManifest:
        return get_model_manifest(self.model_key)

    def build_profile(
        self,
        *,
        port: int = 8081,
        api_key: str | None = None,
        ctx_size_override: int | None = None,
        reasoning_effort_override: str | None = None,
        enable_mtp_override: bool | None = None,
        n_slots_override: int | None = None,
    ) -> ServingProfile:
        eff_n_slots = n_slots_override if n_slots_override is not None else self.n_slots
        eff_mtp = enable_mtp_override if enable_mtp_override is not None else self.enable_mtp
        if eff_n_slots > 1:
            eff_mtp = False
        eff_effort = reasoning_effort_override or self.default_reasoning_effort
        return ServingProfile(
            host="127.0.0.1",
            port=port,
            ctx_size=ctx_size_override if ctx_size_override is not None else self.ctx_size,
            n_slots=eff_n_slots,
            flash_attn="on",
            cache_type_k=self.cache_type_k,
            cache_type_v=self.cache_type_v,
            load_mode=self.load_mode,
            lazy_mode=self.lazy_mode,
            gpu_layers="auto",
            jinja=True,
            enable_mtp=eff_mtp,
            spec_type="draft-mtp",
            spec_draft_n_max=self.spec_draft_n_max,
            model_alias=self.model_alias,
            api_key=api_key,
            default_reasoning_effort=eff_effort,
            preserve_thinking=self.preserve_thinking,
            cache_reuse=self.cache_reuse,
            slot_prompt_similarity=self.slot_prompt_similarity,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["manifest_repo_id"] = self.manifest.repo_id
        data["manifest_revision"] = self.manifest.revision
        return data


PRESETS: dict[str, WorkflowPreset] = {
    "live_pi_coding": WorkflowPreset(
        name="live_pi_coding",
        title="Live Pi / Coding Agent (Flash-Next 262K + MTP)",
        release="V1",
        mode="serve",
        description=(
            "Best daily driver for Pi / OpenCode / tool-calling agents. Runs Qwen3.8-Flash-Next "
            "IQ4_XS at full 262K f16 context with MTP sidecar (~2.9x faster tool calls, ~80-118 tok/s), "
            "cloudflared HTTPS tunnel, random API key, and automatic idle + deadline shutdown."
        ),
        recommended_for="Interactive coding harnesses (Pi), streaming tool calls, KV prefix reuse",
        model_key="flash-next-iq4xs",
        model_dir_name="qwen3.8-flash-next-iq4xs",
        model_alias="qwen3.8-flash-next",
        ctx_size=262_144,
        n_slots=1,
        enable_mtp=True,
        include_mtp_download=True,
        default_reasoning_effort="medium",
        exposure="cloudflared",
        idle_timeout_minutes=30.0,
        auto_release_runtime=True,
    ),
    "live_long_context": WorkflowPreset(
        name="live_long_context",
        title="Live Deep-Context Research (Flash-Next 262K, Target-Only)",
        release="V1",
        mode="serve",
        description=(
            "Runs Qwen3.8-Flash-Next IQ4_XS at full 262K f16 context with MTP disabled for faster "
            "fresh 200K+ prefill (~1,637 tok/s) and ~7 GiB free VRAM headroom."
        ),
        recommended_for="200K+ fresh-prefill document ingestion & single-shot long-context analysis",
        model_key="flash-next-iq4xs",
        model_dir_name="qwen3.8-flash-next-iq4xs",
        model_alias="qwen3.8-flash-next",
        ctx_size=262_144,
        n_slots=1,
        enable_mtp=False,
        include_mtp_download=False,
        default_reasoning_effort="medium",
        exposure="cloudflared",
        idle_timeout_minutes=30.0,
        auto_release_runtime=True,
    ),
    "live_27b_fast": WorkflowPreset(
        name="live_27b_fast",
        title="Live Fast 27B Dual-Slot Server (Qwen3.8-27B, 2 x 131K)",
        release="V2",
        mode="serve",
        description=(
            "Single Qwen3.8-27B Q4_K_M server (15.41 GiB download, ~10s load) with 2 concurrent "
            "continuous-batching slots (131,072 usable tokens per slot, shared weights, MTP off)."
        ),
        recommended_for="Quick boot, concurrent Pi + background sub-agent requests on shared 27B weights",
        model_key="qwen3.8-27b-q4km",
        model_dir_name="qwen3.8-27b-q4km",
        model_alias="qwen3.8-27b",
        ctx_size=131_072,
        n_slots=2,
        enable_mtp=False,
        include_mtp_download=False,
        default_reasoning_effort="medium",
        exposure="cloudflared",
        idle_timeout_minutes=30.0,
        auto_release_runtime=True,
        lazy_mode="auto",
    ),
    "live_27b_replicas": WorkflowPreset(
        name="live_27b_replicas",
        title="Live 27B Replicated Pool + Router (V3: 2 Independent Servers)",
        release="V3",
        mode="serve_replicas",
        description=(
            "Launches 2 independent Qwen3.8-27B processes (ports 8081 & 8082, 65,536 tokens each) "
            "behind a local least-busy OpenAI SSE router + single cloudflared endpoint."
        ),
        recommended_for="Parallel sub-agents, independent process restart isolation, mixed short/long loads",
        model_key="qwen3.8-27b-q4km",
        model_dir_name="qwen3.8-27b-q4km",
        model_alias="qwen3.8-27b",
        ctx_size=65_536,
        n_slots=1,
        replica_count=2,
        enable_mtp=False,
        include_mtp_download=False,
        default_reasoning_effort="medium",
        exposure="cloudflared",
        idle_timeout_minutes=30.0,
        auto_release_runtime=True,
        lazy_mode="auto",
    ),
    "setup_cheap_gpu": WorkflowPreset(
        name="setup_cheap_gpu",
        title="One-Time Cheap Setup (T4/L4 Binary Build & Drive Cache)",
        release="V1",
        mode="setup",
        description=(
            "Compiles & caches the pinned CUDA sm_80 llama-server binary (b12858 + PR #30592) "
            "onto Drive and verifies HF_TOKEN without requiring an A100 or downloading weights."
        ),
        recommended_for="First-time setup or after upgrading llama.cpp pin (saves A100 CUs)",
        model_key="flash-next-iq4xs",
        model_dir_name="qwen3.8-flash-next-iq4xs",
        model_alias="qwen3.8-flash-next",
        ctx_size=262_144,
        n_slots=1,
        enable_mtp=False,
        include_mtp_download=True,
        exposure="none",
        budget_hours=1.0,
        idle_timeout_minutes=15.0,
        auto_release_runtime=True,
        require_a100_80gb=False,
    ),
    "batch_offline": WorkflowPreset(
        name="batch_offline",
        title="Unattended Offline Batch Queue (Drive/batch/pending)",
        release="V1",
        mode="batch",
        description=(
            "Snapshots Drive/batch/pending/ before model download, executes jobs deterministically "
            "with atomic verified publication, and releases the A100 immediately when done."
        ),
        recommended_for="Overnight/offline analysis jobs with zero idle burn",
        model_key="flash-next-iq4xs",
        model_dir_name="qwen3.8-flash-next-iq4xs",
        model_alias="qwen3.8-flash-next",
        ctx_size=262_144,
        n_slots=1,
        enable_mtp=False,
        include_mtp_download=False,
        default_reasoning_effort="medium",
        exposure="none",
        auto_release_runtime=True,
    ),
    "subagent_mailbox": WorkflowPreset(
        name="subagent_mailbox",
        title="V2 Sub-Agent Asynchronous Mailbox Worker (Drive REST v3)",
        release="V2",
        mode="subagent",
        description=(
            "Runs a read-only V2 sub-agent worker over Drive REST v3 changes API (or local mailbox) "
            "with heartbeat, run-scoped stop handling, deduplication, and measured warm idle exit."
        ),
        recommended_for="Bounded read-only delegation from local scripts without keeping a tunnel open",
        model_key="flash-next-iq4xs",
        model_dir_name="qwen3.8-flash-next-iq4xs",
        model_alias="qwen3.8-flash-next",
        ctx_size=262_144,
        n_slots=1,
        enable_mtp=True,
        include_mtp_download=True,
        default_reasoning_effort="medium",
        exposure="none",
        idle_timeout_minutes=10.0,
        auto_release_runtime=True,
    ),
    "orchestrator_review": WorkflowPreset(
        name="orchestrator_review",
        title="V2 Checkpointed Source & Test Review Orchestrator",
        release="V2",
        mode="orchestrator",
        description=(
            "Runs the checkpointed review orchestrator over supplied source files and test logs, "
            "validating every structured finding citation before committing each step."
        ),
        recommended_for="Resumable code review & test-correlation reports over supplied artifacts",
        model_key="qwen3.8-27b-q4km",
        model_dir_name="qwen3.8-27b-q4km",
        model_alias="qwen3.8-27b",
        ctx_size=131_072,
        n_slots=1,
        enable_mtp=False,
        include_mtp_download=False,
        default_reasoning_effort="medium",
        exposure="none",
        auto_release_runtime=True,
        lazy_mode="auto",
    ),
    "qualify_flash_next": WorkflowPreset(
        name="qualify_flash_next",
        title="V1 Full-Context & MTP Qualification Suite",
        release="V1",
        mode="qualify",
        description=(
            "Verifies 262K f16 capacity, paired target-only vs MTP median E2E benchmark, "
            "3-needle deep recall, and structured tool round-trip."
        ),
        recommended_for="Validating a new GPU shape, llama.cpp revision, or Flash-Next checkpoint",
        model_key="flash-next-iq4xs",
        model_dir_name="qwen3.8-flash-next-iq4xs",
        model_alias="qwen3.8-flash-next",
        ctx_size=262_144,
        n_slots=1,
        enable_mtp=True,
        include_mtp_download=True,
        default_reasoning_effort="low",
        exposure="none",
        auto_release_runtime=True,
    ),
    "accept_v1": WorkflowPreset(
        name="accept_v1",
        title="V1 8-Test Acceptance Suite",
        release="V1",
        mode="accept",
        description=(
            "Runs all 8 V1 acceptance checks (empty batch, cold/warm page-cache, prefill/decode cancel, "
            "tool round-trip, interrupted batch recovery, interactive recovery, deadline under Drive fault)."
        ),
        recommended_for="Formal V1 sign-off and CU-per-accepted-result measurement",
        model_key="flash-next-iq4xs",
        model_dir_name="qwen3.8-flash-next-iq4xs",
        model_alias="qwen3.8-flash-next",
        ctx_size=262_144,
        n_slots=1,
        enable_mtp=False,
        include_mtp_download=False,
        default_reasoning_effort="low",
        exposure="none",
        auto_release_runtime=True,
    ),
    "bench_v2_experiments": WorkflowPreset(
        name="bench_v2_experiments",
        title="V2 Controlled Single-Variable Experiments",
        release="V2",
        mode="v2_experiments",
        description=(
            "Compares 2-slot continuous batching vs 1-slot control (MTP off), prefix-cache / "
            "recurrent checkpoint reuse, and warm-idle vs cold-restart economics."
        ),
        recommended_for="Measuring V2 optimizations one variable at a time against the V1 baseline",
        model_key="flash-next-iq4xs",
        model_dir_name="qwen3.8-flash-next-iq4xs",
        model_alias="qwen3.8-flash-next",
        ctx_size=131_072,
        n_slots=1,
        enable_mtp=False,
        include_mtp_download=False,
        default_reasoning_effort="low",
        exposure="none",
        auto_release_runtime=True,
    ),
    "bench_v3_27b_topology": WorkflowPreset(
        name="bench_v3_27b_topology",
        title="V2-V3 27B Multi-Worker Topology Acceptance Benchmark",
        release="V3",
        mode="v3_27b_acceptance",
        description=(
            "Compares Qwen3.8-27B sequential 1-slot vs 2-slot continuous batching vs 2 independent "
            "replicas under an identical mixed arrival schedule (long prefill + overlapping short job) "
            "with zero cross-session leakage verification."
        ),
        recommended_for="Selecting the optimal 27B multi-worker topology (V2 2-slot vs V3 2-replica)",
        model_key="qwen3.8-27b-q4km",
        model_dir_name="qwen3.8-27b-q4km",
        model_alias="qwen3.8-27b",
        ctx_size=65_536,
        n_slots=1,
        replica_count=2,
        enable_mtp=False,
        include_mtp_download=False,
        default_reasoning_effort="low",
        exposure="none",
        auto_release_runtime=True,
        lazy_mode="auto",
    ),
}


def get_preset(name: str) -> WorkflowPreset:
    key = name.strip().lower()
    if key not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}; available presets: {', '.join(PRESETS.keys())}")
    return PRESETS[key]


def list_presets() -> list[WorkflowPreset]:
    return list(PRESETS.values())


def render_preset_table() -> str:
    """Format a concise human-readable guide to all workflow presets."""
    lines = [
        f"{'PRESET':<24} {'REL':<4} {'MODE':<18} {'MODEL / TOPOLOGY':<34} {'USE WHEN'}",
        "-" * 116,
    ]
    for p in PRESETS.values():
        topo = f"{p.model_alias} "
        if p.replica_count > 1:
            topo += f"({p.replica_count}x{p.ctx_size // 1024}K)"
        elif p.n_slots > 1:
            topo += f"({p.n_slots}slot x {p.ctx_size // 1024}K)"
        else:
            topo += f"({p.ctx_size // 1024}K{' +MTP' if p.enable_mtp else ''})"
        lines.append(f"{p.name:<24} {p.release:<4} {p.mode:<18} {topo:<34} {p.recommended_for}")
    return "\n".join(lines)


def encode_connect_token(
    *,
    base_url: str,
    api_key: str,
    model_id: str,
    context_window: int = 262_144,
    preset: str = "live_pi_coding",
    mtp: bool = False,
    display_name: str | None = None,
) -> str:
    """Encode an opaque 1-line ablit:// pairing token for pasting into the local AblitColab Gateway."""
    payload = {
        "v": 1,
        "base_url": base_url.rstrip("/"),
        "api_key": api_key,
        "model_id": model_id,
        "context_window": int(context_window),
        "preset": preset,
        "mtp": bool(mtp),
        "display_name": display_name or f"{model_id} (Colab A100)",
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"ablit://{encoded}"


def decode_connect_token(token: str) -> dict[str, Any]:
    """Decode an ablit:// pairing token produced by Colab live serving."""
    cleaned = token.strip()
    if not cleaned.startswith("ablit://"):
        raise ValueError("Pairing token must start with 'ablit://'")
    b64 = cleaned[len("ablit://") :]
    pad = "=" * ((4 - len(b64) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode((b64 + pad).encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid ablit:// pairing token: {exc}") from exc
    if not isinstance(data, dict) or not data.get("base_url"):
        raise ValueError("Decoded pairing token is missing required 'base_url'")
    return data


def build_pi_provider_block(
    *,
    base_url: str,
    api_key: str,
    model_id: str = DEFAULT_GATEWAY_MODEL_ID,
    model_name: str = "AblitColab Active Model (Gateway)",
    context_window: int = 262_144,
    max_tokens: int = 16_384,
    enable_thinking_switcher: bool = False,
    sampling: SamplingConfig | None = None,
) -> dict[str, Any]:
    """Build a Pi (~/.pi/agent/models.json) provider block for llama-server or AblitColab Gateway."""
    norm_url = base_url.strip().rstrip("/")
    if not norm_url.endswith("/v1"):
        norm_url = f"{norm_url}/v1"

    samp = sampling or SamplingConfig.thinking_defaults()
    compat: dict[str, Any] = {
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
    }
    model_entry: dict[str, Any] = {
        "id": model_id,
        "name": model_name,
        "reasoning": True,
        "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": int(context_window),
        "maxTokens": int(max_tokens),
        "samplingParams": samp.to_pi_sampling_params(),
        "compat": compat,
    }

    if enable_thinking_switcher:
        # Pi's chat-template thinkingFormat maps /thinking levels cleanly to Qwen3.8's
        # valid set {low, medium, xhigh}, hiding minimal and mapping high -> xhigh.
        model_entry["thinkingLevelMap"] = {
            "minimal": None,
            "low": "low",
            "medium": "medium",
            "high": "xhigh",
            "xhigh": "xhigh",
        }
        compat["thinkingFormat"] = "chat-template"
        compat["chatTemplateKwargs"] = {
            "reasoning_effort": "$thinking.effort",
            "preserve_thinking": True,
        }

    return {
        "baseUrl": norm_url,
        "api": "openai-completions",
        "apiKey": api_key,
        "models": [model_entry],
    }


def build_pi_models_config(
    *,
    base_url: str,
    api_key: str,
    provider_id: str = "ablit-colab",
    model_id: str = DEFAULT_GATEWAY_MODEL_ID,
    model_name: str = "AblitColab Active Model",
    context_window: int = 262_144,
    max_tokens: int = 16_384,
    enable_thinking_switcher: bool = False,
    sampling: SamplingConfig | None = None,
) -> dict[str, Any]:
    """Return a complete standalone Pi models.json document."""
    return {
        "$schema": "https://pi.dev/schemas/models.schema.json",
        "providers": {
            provider_id: build_pi_provider_block(
                base_url=base_url,
                api_key=api_key,
                model_id=model_id,
                model_name=model_name,
                context_window=context_window,
                max_tokens=max_tokens,
                enable_thinking_switcher=enable_thinking_switcher,
                sampling=sampling,
            )
        },
    }


def default_pi_models_path() -> Path:
    return Path.home() / ".pi" / "agent" / "models.json"


def update_pi_models_json(
    *,
    base_url: str,
    api_key: str,
    provider_id: str = "ablit-colab",
    model_id: str = DEFAULT_GATEWAY_MODEL_ID,
    model_name: str = "AblitColab Active Model",
    context_window: int = 262_144,
    max_tokens: int = 16_384,
    enable_thinking_switcher: bool = False,
    models_json_path: str | Path | None = None,
) -> Path:
    """Safely merge or create ~/.pi/agent/models.json without clobbering other providers."""
    target = Path(models_json_path) if models_json_path is not None else default_pi_models_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if target.exists():
        raw = target.read_text(encoding="utf-8").strip()
        if raw:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                existing = parsed

    if "$schema" not in existing:
        existing["$schema"] = "https://pi.dev/schemas/models.schema.json"
    providers = existing.get("providers")
    if not isinstance(providers, dict):
        providers = {}
    providers[provider_id] = build_pi_provider_block(
        base_url=base_url,
        api_key=api_key,
        model_id=model_id,
        model_name=model_name,
        context_window=context_window,
        max_tokens=max_tokens,
        enable_thinking_switcher=enable_thinking_switcher,
    )
    existing["providers"] = providers

    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def build_pi_powershell_oneliner(
    *,
    base_url: str,
    api_key: str,
    provider_id: str = "ablit-colab",
    model_id: str = "qwen3.8-flash-next",
    model_name: str = "Qwen3.8-Flash-Next (Colab A100)",
    context_window: int = 262_144,
    max_tokens: int = 16_384,
    enable_thinking_switcher: bool = False,
) -> str:
    """Return a single copy-pasteable PowerShell 5.1/7+ command that safely updates ~/.pi/agent/models.json."""
    provider_block = build_pi_provider_block(
        base_url=base_url,
        api_key=api_key,
        model_id=model_id,
        model_name=model_name,
        context_window=context_window,
        max_tokens=max_tokens,
        enable_thinking_switcher=enable_thinking_switcher,
    )
    b64 = base64.b64encode(json.dumps(provider_block, separators=(",", ":")).encode("utf-8")).decode("ascii")
    return (
        "$p=Join-Path $env:USERPROFILE '.pi\\agent\\models.json'; "
        "New-Item -ItemType Directory -Force -Path (Split-Path $p) | Out-Null; "
        "$c=if(Test-Path $p){Get-Content $p -Raw | ConvertFrom-Json}else{[pscustomobject]@{'$schema'='https://pi.dev/schemas/models.schema.json';providers=[pscustomobject]@{}}}; "
        "if(-not $c.providers){$c | Add-Member -Force -NotePropertyName providers -NotePropertyValue ([pscustomobject]@{})}; "
        f"$b=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}')) | ConvertFrom-Json; "
        f"$c.providers | Add-Member -Force -NotePropertyName '{provider_id}' -NotePropertyValue $b; "
        "$c | ConvertTo-Json -Depth 12 | Set-Content -Encoding UTF8 $p; "
        "Write-Host 'Updated Pi models.json -> run /model in Pi'"
    )


__all__ = [
    "BASELINE_MODEL_MANIFEST",
    "DEFAULT_GATEWAY_API_KEY",
    "DEFAULT_GATEWAY_HOST",
    "DEFAULT_GATEWAY_MODEL_ID",
    "DEFAULT_GATEWAY_PORT",
    "PRESETS",
    "QWEN27B_MODEL_MANIFEST",
    "WorkflowPreset",
    "build_pi_models_config",
    "build_pi_powershell_oneliner",
    "build_pi_provider_block",
    "decode_connect_token",
    "default_pi_models_path",
    "encode_connect_token",
    "get_preset",
    "list_presets",
    "render_preset_table",
    "update_pi_models_json",
]
