# AblitColab (V1–V3 · Set & Forget)

End-to-end Google Colab 80 GB A100 inference engine, **local PC OpenAI Gateway + Web Control Panel**, and multi-worker V2/V3 suite for **Qwen3.8-Flash-Next** and **Qwen3.8-27B**.

---

## Configure Once & Forget (Recommended Workflow)

Instead of editing Pi's `~/.pi/agent/models.json` every time Colab spins up a fresh `cloudflared` URL, run the lightweight **AblitColab Local Gateway** once on your PC:

### 1. On your PC (one-time setup)
```bash
pip install -e .
ablitcolab gateway --sync-pi --open-browser
```
- Runs a permanent local OpenAI endpoint at **`http://127.0.0.1:8787/v1`** (model ID **`ablit-active`**) and opens the dark-mode **Control Panel** at **`http://127.0.0.1:8787/`**.
- `--sync-pi` writes the `ablit-gateway` provider into `~/.pi/agent/models.json` **once** without touching your other providers.
- Automatically rewrites `ablit-active` → whichever Colab model is loaded (Flash-Next or 27B), injects the upstream Bearer key, streams SSE unbuffered with disconnect abort, and sanitizes Qwen3.8 `reasoning_effort` (`high → xhigh`, `minimal → low`) so harnesses never trigger Jinja template errors.

### 2. In Google Colab (every session)
1. Open **[`notebooks/ablitcolab_launcher.ipynb`](notebooks/ablitcolab_launcher.ipynb)** on an **80 GB A100** runtime.
2. Pick **one preset** in Cell 1 (default: **`live_pi_coding`**) and click **Runtime → Run all**.
3. When ready:
   - **Zero-copy-paste:** If you use Google Drive for Desktop on your PC, set the Gateway's watch path once to `G:\My Drive\colab_llm\live_endpoint.json` — the Gateway hot-reloads the new Colab URL & key automatically!
   - **No Drive Desktop:** Copy the **1-line `ablit://...` Connect Token** printed by Cell 3 and paste it into `http://127.0.0.1:8787/`.
4. Open **Pi**, type `/model`, pick **`AblitColab Gateway (Active Colab Model)`**, and code.
5. **Walk away safely:** Cell 3's traffic-based watchdog monitors `/slots` + `/metrics`; after `IDLE_TIMEOUT_MINUTES` (default 30 min) or `BUDGET_HOURS` (default 2 h), it tears down `cloudflared`, wipes `live_endpoint.json`, stops `llama-server`, saves `run_summary.json`, and calls `runtime.unassign()` automatically.

> **Colab policy note:** Evaluate any tunneled/remote inference deployment against current Google Colab terms. A tunnel or API key alone does not determine ToS eligibility.

---

## Preset Guide (`ablitcolab presets`)

| Preset | Release | Model / Topology | Best For |
|---|---|---|---|
| **`live_pi_coding`** *(default)* | V1 | Flash-Next `IQ4_XS` · `262K` `f16` + **MTP** (`n_max=2`) | Daily coding in **Pi** / tool-calling agents (measured **2.9× faster tool round-trips**, 80–118 tok/s on A100) |
| **`live_long_context`** | V1 | Flash-Next `IQ4_XS` · `262K` `f16` (MTP off) | 200K+ fresh-prefill research & document ingestion (1,637 tok/s prefill, ~7 GiB VRAM headroom) |
| **`live_27b_fast`** | V2 | Qwen3.8-27B `Q4_K_M` · **2 slots × 131K** | Fast ~10 s boot (15.41 GiB download), concurrent Pi + background sub-agent requests |
| **`live_27b_replicas`** | V3 | Qwen3.8-27B `Q4_K_M` · **2 independent servers + SSE router** | Parallel agents needing independent process restarts & low short-job TTFT during long prefills |
| **`setup_cheap_gpu`** | V1 | T4 / L4 one-time setup | Compile & cache `sm_80` `llama-server` onto Drive without burning A100 CUs or downloading weights |
| **`batch_offline`** | V1 | Flash-Next `IQ4_XS` · `Drive/batch/pending/` | Unattended offline batch queue with atomic verified publication & auto runtime release |
| **`subagent_mailbox`** | V2 | Drive REST v3 / local mailbox worker | Read-only asynchronous delegation with `changes.list` cursor, deduplication, heartbeat & warm-idle exit |
| **`orchestrator_review`** | V2 | Checkpointed source & test review | Resumable code-review workflow validating every `file:line` citation before committing each step |
| **`qualify_flash_next`** | V1 | Full-context & MTP paired benchmark | Qualifying 262K capacity, 3-needle recall, tool round-trip & MTP speedup |
| **`accept_v1`** | V1 | 8-test V1 acceptance suite | End-to-end correctness, cancellation, crash recovery & CU-per-accepted-result sign-off |
| **`bench_v2_experiments`** | V2 | Controlled single-variable comparisons | 2-slot vs 1-slot (MTP off), prefix-cache/checkpoints, quant comparison & warm-idle break-even math |
| **`bench_v3_27b_topology`** | V3 | 27B multi-worker topology acceptance | Compares sequential 1-slot vs 2-slot batching vs 2 independent replicas under identical mixed arrival schedules |

---

## Pinned Model & Binary Provenance

| Artifact | Value |
|---|---|
| **V1 Baseline Model** | [`orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF`](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF) @ `98eb3357afd966c25cadd082c7f830eafde7aa52` (`gated: auto`, `IQ4_XS` 3 shards = `97,473,155,200` B + `MTP-draft.gguf` = `4,135,893,632` B; combined `101,609,048,832` B, all 4 SHA256 hashes pinned) |
| **V2–V3 27B Model** | [`mincon/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/mincon/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) @ `e765954e62fceae063c5a52122929d5f104fa41c` (`gated: none`, `RVN-Q4_K_M-multilingual.gguf` = `16,547,400,224` B / 15.41 GiB, SHA256 `9ed40ccc8b8432f38b9a85d0ca67928167f5719e8c10bd299e56d34facaf6e61`) |
| **Pinned `llama.cpp`** | `ggml-org/llama.cpp` `b12858` (`bf062c60187c94a50aa292ed79fda3e1f0e03ab1`) + vendored PR #30592 (`src/ablitcolab/patches/llama_cpp_pr30592_qwen4exp_mtp.patch`, SHA256 `c745ac5a22b74256438d27e78bec03e813bb6f2fcdf4b1ee89beb8ea7bf858f6`) |
| **Default Port** | `127.0.0.1:8081` (avoids Colab's internal `node` service on `8080`); V3 replicas bind `8081`, `8082`, … behind router `8089` |

### Measured Real 80 GB A100 Qualification Results (`qualify_20261130T141522Z_0272f905`)
- **Qualified at full native 262,144 context (`f16` K/V), zero downgrades:**
  - **Target-only (262K `f16`):** 25.3 s load · 74,068 MiB VRAM used (7,085 MiB free) · 247K 3-needle recall PASS · 1,637 tok/s prefill · 52–54 tok/s decode · tool round-trip PASS in 7.00 s.
  - **With MTP sidecar (`n_max=2`, 262K `f16`):** 24.5 s load · 78,436 MiB peak VRAM (2,717 MiB free) · 247K 3-needle recall PASS · 78.6–118.0 tok/s decode (87–100% draft acceptance) · tool round-trip PASS in **2.42 s (2.9× faster)**.

---

## CLI Quick Reference

```bash
# List all set-and-forget presets
ablitcolab presets

# Run local PC Gateway + Web UI & configure Pi once
ablitcolab gateway --sync-pi --open-browser

# Or auto-watch synced Google Drive Desktop live_endpoint.json
ablitcolab gateway --watch-endpoint-file "G:\My Drive\colab_llm\live_endpoint.json" --sync-pi

# Direct 1-command Pi config update (without Gateway)
ablitcolab pi-sync --base-url https://<tunnel>.trycloudflare.com/v1 --api-key <key> --thinking-switcher

# Launch any preset directly (Colab or SSH VM)
ablitcolab launch --preset live_pi_coding
ablitcolab launch --preset live_27b_replicas --exposure cloudflared
ablitcolab launch --preset bench_v3_27b_topology --v3-ctx-ladder 65536,131072

# Run or resume V2 checkpointed review orchestrator from your PC against Gateway
ablitcolab orchestrate --workflow-id pr_review_01 --checkpoint-dir ./review_ckpt --source ./src --test-output ./pytest.log

# Submit a V2 read-only sub-agent job to a Drive REST v3 or local mailbox
ablitcolab subagent-submit --mailbox-dir ./subagent_mb --job-id check_01 --prompt "Audit error handling"
```

---

## Architecture & Module Map

- [`src/ablitcolab/presets.py`](src/ablitcolab/presets.py) — Goal presets, `ablit://` pairing tokens, Pi `models.json` generator & safe merger
- [`src/ablitcolab/gateway.py`](src/ablitcolab/gateway.py) — Local PC OpenAI SSE proxy + Web Control Panel + Drive `live_endpoint.json` auto-watcher + Qwen3.8 effort guardrails
- [`src/ablitcolab/tunnel.py`](src/ablitcolab/tunnel.py) — `cloudflared` tunnel lifecycle, `/slots` + `/metrics` traffic-based idle watchdog, `LiveServeSupervisor`
- [`src/ablitcolab/subagent.py`](src/ablitcolab/subagent.py) — **V2** Drive REST v3 Changes API mailbox worker & client (cursor, deduplication, read-back verify, heartbeat, stale-worker detection)
- [`src/ablitcolab/orchestrator.py`](src/ablitcolab/orchestrator.py) — **V2** Checkpointed review orchestrator (deterministic snapshot, strict citation validator, crash/disconnect resume)
- [`src/ablitcolab/experiments.py`](src/ablitcolab/experiments.py) — **V2** Controlled single-variable experiments (2-slot vs 1-slot, prefix cache, quant comparison, warm-idle economics)
- [`src/ablitcolab/replicas.py`](src/ablitcolab/replicas.py) — **V3** `ReplicaPool`, least-busy SSE `ReplicaRouterServer`, and 27B multi-worker topology acceptance suite
- [`src/ablitcolab/runtime.py`](src/ablitcolab/runtime.py) — Unified V1–V3 lifecycle supervisor (`AblitRunner` / `V1Runner`) with monotonic deadline & guaranteed Colab runtime release
- [`notebooks/ablitcolab_launcher.ipynb`](notebooks/ablitcolab_launcher.ipynb) — Primary set-and-forget Colab launcher (V1–V3)
- [`notebooks/colab_v1_inference.ipynb`](notebooks/colab_v1_inference.ipynb) — Classic V1 detailed-form Colab notebook

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
```
