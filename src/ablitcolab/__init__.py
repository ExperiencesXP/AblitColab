"""AblitColab V1 — Colab A100 inference engine for Qwen3.8-Flash-Next."""

from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    ModelFileSpec,
    ModelManifest,
    LlamaCppPin,
    SamplingConfig,
    ServingProfile,
    SUPPORTED_REASONING_EFFORTS,
    QUALIFICATION_CONTEXT_LADDER,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BASELINE_MODEL_MANIFEST",
    "LLAMA_CPP_PIN",
    "ModelFileSpec",
    "ModelManifest",
    "LlamaCppPin",
    "SamplingConfig",
    "ServingProfile",
    "SUPPORTED_REASONING_EFFORTS",
    "QUALIFICATION_CONTEXT_LADDER",
]
