# AblitColab

V1 Colab 80 GB A100 inference engine for **Qwen3.8-Flash-Next** (`orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF`, plain `IQ4_XS` + optional `MTP-draft.gguf` sidecar), implementing disposable single-slot serving with durable Google Drive state for **Batch**, **Interactive Session**, **Qualification**, and **Acceptance** modes.

## Pinned V1 Provenance

| Artifact | Value |
|---|---|
| Hugging Face Repo | [`orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF`](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF) (`gated: auto`) |
| Immutable Revision | `98eb3357afd966c25cadd082c7f830eafde7aa52` |
| Target Shards (`IQ4_XS`) | `Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf` (`44,766,155,936` B, oid `339646831e724fe46eb51ca4799c263d6840a320`)<br>`Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00002-of-00003.gguf` (`44,735,995,008` B, oid `e42b022846167d9c615a9a992e39d8cad4b92121`)<br>`Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00003-of-00003.gguf` (`7,971,004,256` B, oid `cf88ce38f35e98098dd6208dcbdbf10d3b6b0df3`)<br>**Total target:** `97,473,155,200` B (~97.47 GB decimal / 90.78 GiB) |
| MTP Draft Sidecar | `Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf` (`4,135,893,632` B / ~4.14 GB, oid `3707e2d9349c71f6111b13a6a26382058ca46827`)<br>**Combined target + sidecar:** `101,609,048,832` B (~101.61 GB) |
| Pinned `llama.cpp` Base | `ggml-org/llama.cpp` tag `b12858` (`bf062c60187c94a50aa292ed79fda3e1f0e03ab1`) |
| Required `qwen4exp` MTP Patch | PR #30592 (`GlassOnTin/llama.cpp` @ `98fd535f104720d35eed43d127dd83013aafabed`), vendored at [`src/ablitcolab/patches/llama_cpp_pr30592_qwen4exp_mtp.patch`](src/ablitcolab/patches/llama_cpp_pr30592_qwen4exp_mtp.patch) (SHA256 `c745ac5a22b74256438d27e78bec03e813bb6f2fcdf4b1ee89beb8ea7bf858f6`) |
| Baseline Serving Profile | `127.0.0.1:8080`, `-c 262144`, `-np 1`, `--jinja`, `-ngl auto`, `-fa on`, `-ctk f16 -ctv f16`, `--load-mode mmap --lazy-mode on`; optional MTP `-md <sidecar> --spec-type draft-mtp --spec-draft-n-max 2` |
| Model-Card Sampling Defaults | Thinking (default): `temp=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repeat_penalty=1.0`; `reasoning_effort` in `{"low", "medium", "xhigh"}` (`medium` default for batch jobs, `low` for qualification fixtures). Non-thinking: `temp=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`. |

> **Why PR #30592 is vendored and strictly checked in preflight:** As of `b12858`, PR #30592 (`qwen4exp : fix nextn head-mixer fallback, MTP kpool inputs, and skipped sidecar scales`) is cleanly mergeable onto `master` but not yet merged into upstream releases. Generic `--help` flags alone cannot verify architecture support; preflight verifies both `--help` flags (`--lazy-mode`, `--load-mode`, `--spec-type` with `draft-mtp`) and SHA256-matched `build_provenance.json` (or a future verified mainline commit) **before** downloading any model shard.

## Google Colab Quickstart

1. Open [`notebooks/colab_v1_inference.ipynb`](notebooks/colab_v1_inference.ipynb) in Google Colab and choose an **80 GB A100** runtime.
2. Accept the gated model conditions on Hugging Face for `orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF` and store your token in Colab Secrets as `HF_TOKEN`.
3. Configure Cell 1 (`MODE` = `batch`, `session`, `qualify`, `accept`, or `preflight`; `BUDGET_HOURS = 2.0`; `CLEANUP_RESERVE_MINUTES = 5.0`; `AUTO_RELEASE_RUNTIME`).
4. Run Cells 1–3:
   - Cell 1 starts the monotonic runtime deadline clock immediately on notebook entry.
   - Cell 2 mounts Drive, installs `ablitcolab` + `huggingface_hub[hf_xet]`, and loads `HF_TOKEN` without logging it.
   - Cell 3 builds/reuses the verified CUDA `sm_80` `llama-server` binary (cached on Drive under `colab_llm/bin/`), runs strict preflight, downloads shards via Xet onto local disk (`/content/models/...`), starts `llama-server`, runs the selected mode, and guarantees bounded cleanup + `run_summary.json` publication + runtime release attempt even if Drive writes fail.

## Durable Drive Layout (`<drive_root>/colab_llm`)

```text
colab_llm/
├── batch/
│   ├── pending/     # Immutable input job JSON files (snapshotted at startup)
│   ├── completed/   # Authoritative verified success JSONs (<job_id>.json)
│   ├── failed/      # Authoritative verified terminal failure JSONs (<job_id>.json)
│   └── archive/     # Inputs moved ONLY after result read-back digest verification
├── sessions/
│   └── <session_id>/
│       ├── session.json     # Metadata, model revision, effective sampling/effort settings
│       ├── turns.jsonl      # Append-only structured turn records (incomplete turns flagged excluded_from_replay)
│       └── transcript.md    # Markdown export
├── runs/
│   └── <run_id>/
│       ├── preflight.json
│       ├── qualification.json   # (qualify mode)
│       ├── acceptance.json      # (accept mode)
│       ├── server.log
│       ├── status.json
│       └── run_summary.json
└── bin/
    └── <build_key>/             # Cached CUDA llama-server + build_provenance.json
```

### Batch Job Schema (`batch/pending/<name>.json`)

```json
{
  "job_id": "review_001",
  "priority": 10,
  "messages": [
    {"role": "user", "content": "Summarize the attached module invariants."}
  ],
  "max_tokens": 4096,
  "timeout_seconds": 300,
  "reasoning_effort": "medium"
}
```

- Jobs are ordered deterministically by `(priority, job_id)` ascending (lower `priority` integer runs first).
- Empty `pending/` snapshots exit **before** binary/model provisioning.
- Jobs arriving after startup belong to the next batch.
- Reused `job_id`s with changed inputs are rejected while preserving the existing authoritative result and ambiguous pending input.
- Malformed input files are recorded with filename and error while the rest of the batch continues.
- `finish_reason="length"` distinguishes `exhausted_thinking_budget`, `truncated_answer`, `incomplete_tool_call`, and `unknown`.

## CLI Usage

```bash
# Show pinned model and llama.cpp manifest
ablitcolab manifest

# Enqueue a sample batch job
ablitcolab enqueue-sample --drive-root /content/drive/MyDrive/colab_llm --job-id sample_001

# Build & verify pinned CUDA llama-server (sm_80 for A100)
ablitcolab build-server --output-dir /content/bin --drive-cache-dir /content/drive/MyDrive/colab_llm/bin

# Run V1 modes (batch | session | qualify | accept | preflight)
ablitcolab run --mode qualify --auto-build-server
ablitcolab run --mode accept --auto-build-server
ablitcolab run --mode batch --auto-build-server --auto-release-runtime
ablitcolab run --mode session --auto-build-server
```

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
```

The test suite runs an end-to-end mock `llama-server` subprocess over loopback TCP (`127.0.0.1`) covering binary provenance checks, gated HF preflight, silent context-reduction rejection, streaming SSE reasoning/content/indexed tool-call assembly, prefill & decode socket-abort cancellation, stuck-slot restart recovery, batch crash recovery (before publication and after publication before archival), interactive session replay & secret redaction, the full KV-cache/context/MTP qualification ladder, and all 8 V1 acceptance checks.
