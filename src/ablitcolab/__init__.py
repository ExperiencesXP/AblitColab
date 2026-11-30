"""AblitColab V1–V3 — Set-and-forget Colab A100 inference engine, local Gateway, and multi-worker suite."""

from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    MODEL_MANIFESTS,
    QWEN27B_MODEL_MANIFEST,
    QUALIFICATION_CONTEXT_LADDER,
    SUPPORTED_REASONING_EFFORTS,
    LlamaCppPin,
    ModelFileSpec,
    ModelManifest,
    SamplingConfig,
    ServingProfile,
    get_model_manifest,
)
from ablitcolab.presets import (
    DEFAULT_GATEWAY_API_KEY,
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_MODEL_ID,
    DEFAULT_GATEWAY_PORT,
    PRESETS,
    WorkflowPreset,
    get_preset,
    list_presets,
)

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "BASELINE_MODEL_MANIFEST",
    "DEFAULT_GATEWAY_API_KEY",
    "DEFAULT_GATEWAY_HOST",
    "DEFAULT_GATEWAY_MODEL_ID",
    "DEFAULT_GATEWAY_PORT",
    "LLAMA_CPP_PIN",
    "MODEL_MANIFESTS",
    "PRESETS",
    "QWEN27B_MODEL_MANIFEST",
    "QUALIFICATION_CONTEXT_LADDER",
    "SUPPORTED_REASONING_EFFORTS",
    "LlamaCppPin",
    "ModelFileSpec",
    "ModelManifest",
    "SamplingConfig",
    "ServingProfile",
    "WorkflowPreset",
    "get_model_manifest",
    "get_preset",
    "list_presets",
]
