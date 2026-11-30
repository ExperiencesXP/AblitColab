"""V2 Controlled Single-Variable Experiments against the passing V1 baseline.

Implements the V2 comparison matrix from Colab-Inference-Design.md:
1. Two concurrent slots vs one-slot control (MTP strictly disabled for both)
2. Prefix cache & recurrent checkpoint comparison (shared prefix + distinct histories)
3. Alternative quantization / checkpoint comparison (recording whether source checkpoint changed)
4. Persistent weights & warm idle economics (cold transfer vs warm reuse break-even window)

Every comparison changes strictly ONE variable and retains the passing V1 profile as rollback.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any

from ablitcolab.client import CompletionResult
from ablitcolab.deadline import RuntimeBudget, utc_now_iso
from ablitcolab.manifest import (
    ModelManifest,
    QUALIFICATION_REASONING_EFFORT,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import ResourceMonitor
from ablitcolab.server import LlamaServerManager


@dataclass
class ExperimentOutcome:
    name: str
    variable_changed: str
    passed: bool
    recommended: bool
    decision_reason: str
    control: dict[str, Any]
    treatment: dict[str, Any]
    rollback_profile: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_slot_comparison(
    *,
    binary_path: str | Path,
    model_path: str | Path,
    base_profile: ServingProfile,
    budget: RuntimeBudget,
    log_dir: Path | None = None,
    resource_monitor: ResourceMonitor | None = None,
    extra_env: dict[str, str] | None = None,
) -> ExperimentOutcome:
    """Compare 1-slot sequential control vs 2-slot concurrent continuous batching (MTP strictly off)."""
    if base_profile.enable_mtp:
        base_profile = base_profile.with_changes(enable_mtp=False)

    control_profile = base_profile.with_changes(n_slots=1, enable_mtp=False)
    treatment_profile = base_profile.with_changes(n_slots=2, enable_mtp=False)
    sampling = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)

    fixtures = [
        (
            "slot_fixture_A",
            [
                {
                    "role": "user",
                    "content": (
                        "BEGINNING_VERIFICATION_TOKEN=SLOT_ALPHA_1 "
                        + " ".join(["token_pad"] * 60)
                        + " MIDDLE_VERIFICATION_TOKEN=SLOT_ALPHA_2 "
                        + "END_VERIFICATION_TOKEN=SLOT_ALPHA_3"
                    ),
                }
            ],
            ["SLOT_ALPHA_1", "SLOT_ALPHA_2", "SLOT_ALPHA_3"],
            ["SLOT_BETA_1", "SLOT_BETA_2"],
        ),
        (
            "slot_fixture_B",
            [
                {
                    "role": "user",
                    "content": (
                        "BEGINNING_VERIFICATION_TOKEN=SLOT_BETA_1 "
                        + " ".join(["token_pad"] * 60)
                        + " MIDDLE_VERIFICATION_TOKEN=SLOT_BETA_2 "
                        + "END_VERIFICATION_TOKEN=SLOT_BETA_3"
                    ),
                }
            ],
            ["SLOT_BETA_1", "SLOT_BETA_2", "SLOT_BETA_3"],
            ["SLOT_ALPHA_1", "SLOT_ALPHA_2"],
        ),
    ]

    def _measure(label: str, prof: ServingProfile) -> dict[str, Any]:
        mgr = LlamaServerManager(
            binary_path=binary_path,
            target_shard1_path=model_path,
            profile=prof,
            log_file=(log_dir / f"v2_slots_{label}.log") if log_dir else None,
            resource_monitor=resource_monitor,
            extra_env=extra_env,
        )
        try:
            rep = mgr.start(budget=budget)
            t0 = time.monotonic()

            def _run_fix(item: tuple[str, list[dict[str, Any]], list[str], list[str]]) -> dict[str, Any]:
                fid, msgs, expected, forbidden = item
                ts = time.monotonic()
                res: CompletionResult = mgr.client.stream_chat_completion(
                    messages=msgs,
                    max_tokens=128,
                    sampling=sampling,
                    timeout_seconds=min(120.0, max(10.0, budget.remaining_work_seconds())),
                    slot_n_ctx=prof.ctx_size,
                )
                te = time.monotonic()
                ok = res.status == "completed" and all(tok in res.content for tok in expected)
                leaked = any(bad in res.content or bad in res.reasoning_content for bad in forbidden)
                return {
                    "fixture_id": fid,
                    "start_offset_s": round(ts - t0, 4),
                    "end_offset_s": round(te - t0, 4),
                    "wall_s": round(res.wall_time_seconds, 4),
                    "ok": ok and not leaked,
                    "leaked": leaked,
                    "completion_tokens": res.completion_tokens or 0,
                }

            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(_run_fix, fx) for fx in fixtures]
                job_res = [f.result() for f in futs]

            total_wall = time.monotonic() - t0
            overlap = (
                max(job_res[0]["start_offset_s"], job_res[1]["start_offset_s"])
                < min(job_res[0]["end_offset_s"], job_res[1]["end_offset_s"])
            )
            return {
                "n_slots": rep.total_slots,
                "effective_n_ctx_slot": rep.effective_n_ctx_slot,
                "total_wall_seconds": round(total_wall, 4),
                "overlap_confirmed": overlap,
                "all_correct": all(j["ok"] for j in job_res),
                "any_leakage": any(j["leaked"] for j in job_res),
                "jobs": job_res,
            }
        finally:
            mgr.stop(drain_seconds=5.0)

    try:
        ctrl = _measure("1slot", control_profile)
        treat = _measure("2slot", treatment_profile)
        passed = (
            ctrl["all_correct"]
            and treat["all_correct"]
            and not treat["any_leakage"]
            and treat["n_slots"] == 2
            and treat["effective_n_ctx_slot"] == treatment_profile.ctx_size
        )
        faster = treat["total_wall_seconds"] < ctrl["total_wall_seconds"]
        rec = passed and faster and treat["overlap_confirmed"]
        reason = (
            f"2-slot completed in {treat['total_wall_seconds']}s vs 1-slot {ctrl['total_wall_seconds']}s "
            f"(overlap={treat['overlap_confirmed']}, leakage={treat['any_leakage']})."
        )
        return ExperimentOutcome(
            name="two_concurrent_slots",
            variable_changed="n_slots: 1 -> 2 (MTP disabled for both)",
            passed=passed,
            recommended=rec,
            decision_reason=reason,
            control=ctrl,
            treatment=treat,
            rollback_profile=control_profile.to_dict(),
        )
    except Exception as exc:
        return ExperimentOutcome(
            name="two_concurrent_slots",
            variable_changed="n_slots: 1 -> 2 (MTP disabled for both)",
            passed=False,
            recommended=False,
            decision_reason=f"Experiment failed; retaining V1 single-slot rollback: {exc}",
            control={},
            treatment={},
            rollback_profile=control_profile.to_dict(),
            error=str(exc),
        )


def run_prefix_cache_comparison(
    *,
    binary_path: str | Path,
    model_path: str | Path,
    base_profile: ServingProfile,
    budget: RuntimeBudget,
    cache_reuse: int = 256,
    slot_prompt_similarity: float = 0.25,
    log_dir: Path | None = None,
    resource_monitor: ResourceMonitor | None = None,
    extra_env: dict[str, str] | None = None,
) -> ExperimentOutcome:
    """Replay shared-prefix sessions with distinct histories comparing default vs tuned prefix caching."""
    control_profile = base_profile.with_changes(cache_reuse=None, slot_prompt_similarity=None)
    treatment_profile = base_profile.with_changes(
        cache_reuse=cache_reuse,
        slot_prompt_similarity=slot_prompt_similarity,
    )
    sampling = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
    shared_prefix = (
        "Shared architecture specification: "
        + " ".join(f"invariant_{i}=strict_check_{i}" for i in range(1, 90))
    )

    def _run_replay(label: str, prof: ServingProfile) -> dict[str, Any]:
        mgr = LlamaServerManager(
            binary_path=binary_path,
            target_shard1_path=model_path,
            profile=prof,
            log_file=(log_dir / f"v2_prefix_{label}.log") if log_dir else None,
            resource_monitor=resource_monitor,
            extra_env=extra_env,
        )
        try:
            mgr.start(budget=budget)
            r1 = mgr.client.stream_chat_completion(
                messages=[
                    {"role": "system", "content": shared_prefix},
                    {"role": "user", "content": "Reply with: PREFIX_TURN_1"},
                ],
                max_tokens=64,
                sampling=sampling,
                timeout_seconds=60.0,
            )
            r2 = mgr.client.stream_chat_completion(
                messages=[
                    {"role": "system", "content": shared_prefix},
                    {"role": "user", "content": "Reply with: PREFIX_TURN_2"},
                ],
                max_tokens=64,
                sampling=sampling,
                timeout_seconds=60.0,
            )
            ok = (
                r1.status == "completed"
                and "PREFIX_TURN_1" in r1.content
                and r2.status == "completed"
                and "PREFIX_TURN_2" in r2.content
            )
            return {
                "all_correct": ok,
                "turn1_wall_s": round(r1.wall_time_seconds, 4),
                "turn2_wall_s": round(r2.wall_time_seconds, 4),
                "turn2_prompt_ms": r2.prompt_ms,
                "turn2_cache_n": r2.cache_n,
            }
        finally:
            mgr.stop(drain_seconds=5.0)

    try:
        ctrl = _run_replay("default", control_profile)
        treat = _run_replay("tuned", treatment_profile)
        passed = ctrl["all_correct"] and treat["all_correct"]
        improved = (treat.get("turn2_cache_n") or 0) >= (ctrl.get("turn2_cache_n") or 0) and (
            treat["turn2_wall_s"] <= ctrl["turn2_wall_s"] * 1.05
        )
        return ExperimentOutcome(
            name="prefix_cache_and_checkpoints",
            variable_changed=f"cache_reuse={cache_reuse}, slot_prompt_similarity={slot_prompt_similarity}",
            passed=passed,
            recommended=passed and improved,
            decision_reason=(
                f"Warm turn-2 wall: tuned={treat['turn2_wall_s']}s (cache_n={treat['turn2_cache_n']}) "
                f"vs default={ctrl['turn2_wall_s']}s (cache_n={ctrl['turn2_cache_n']})."
            ),
            control=ctrl,
            treatment=treat,
            rollback_profile=control_profile.to_dict(),
        )
    except Exception as exc:
        return ExperimentOutcome(
            name="prefix_cache_and_checkpoints",
            variable_changed=f"cache_reuse={cache_reuse}, slot_prompt_similarity={slot_prompt_similarity}",
            passed=False,
            recommended=False,
            decision_reason=f"Prefix cache comparison failed; retaining V1 defaults: {exc}",
            control={},
            treatment={},
            rollback_profile=control_profile.to_dict(),
            error=str(exc),
        )


def run_quant_comparison(
    *,
    binary_path: str | Path,
    baseline_manifest: ModelManifest,
    baseline_model_path: str | Path,
    candidate_manifest: ModelManifest,
    candidate_model_path: str | Path,
    profile: ServingProfile,
    budget: RuntimeBudget,
    baseline_transfer_seconds: float = 0.0,
    candidate_transfer_seconds: float = 0.0,
    log_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> ExperimentOutcome:
    """Compare baseline vs candidate quant/checkpoint on identical review & tool-call fixtures."""
    source_changed = (
        baseline_manifest.repo_id != candidate_manifest.repo_id
        or baseline_manifest.revision != candidate_manifest.revision
    )
    sampling = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_catalog_entry",
                "description": "Read-only lookup of a catalog record by ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"record_id": {"type": "string"}},
                    "required": ["record_id"],
                },
            },
        }
    ]

    def _eval(label: str, mpath: str | Path, manifest: ModelManifest, xfer_s: float) -> dict[str, Any]:
        mgr = LlamaServerManager(
            binary_path=binary_path,
            target_shard1_path=mpath,
            profile=profile,
            log_file=(log_dir / f"v2_quant_{label}.log") if log_dir else None,
            extra_env=extra_env,
        )
        try:
            rep = mgr.start(budget=budget)
            rev = mgr.client.stream_chat_completion(
                messages=[{"role": "user", "content": "Reply with: QUANT_REVIEW_OK"}],
                max_tokens=64,
                sampling=sampling,
                timeout_seconds=60.0,
            )
            tc = mgr.client.stream_chat_completion(
                messages=[{"role": "user", "content": "Look up record REC-4091 using lookup_catalog_entry."}],
                max_tokens=128,
                tools=tools,
                sampling=sampling,
                timeout_seconds=60.0,
            )
            tc_ok = bool(tc.tool_calls and tc.tool_calls[0].name == "lookup_catalog_entry")
            pl = rep.parsed_logs or {}
            return {
                "repo_id": manifest.repo_id,
                "revision": manifest.revision,
                "quant_name": manifest.quant_name,
                "transfer_seconds": round(xfer_s, 3),
                "model_load_seconds": rep.model_load_time_seconds,
                "offloaded_layers": pl.get("offloaded_layers"),
                "total_layers": pl.get("total_layers"),
                "review_ok": rev.status == "completed" and "QUANT_REVIEW_OK" in rev.content,
                "tool_call_ok": tc_ok,
                "review_wall_s": round(rev.wall_time_seconds, 4),
                "tool_wall_s": round(tc.wall_time_seconds, 4),
            }
        finally:
            mgr.stop(drain_seconds=5.0)

    try:
        ctrl = _eval("baseline", baseline_model_path, baseline_manifest, baseline_transfer_seconds)
        treat = _eval("candidate", candidate_model_path, candidate_manifest, candidate_transfer_seconds)
        treat["source_checkpoint_changed"] = source_changed
        passed = treat["review_ok"] and treat["tool_call_ok"]
        faster_total = (
            treat["transfer_seconds"] + treat["model_load_seconds"] + treat["review_wall_s"]
        ) < (
            ctrl["transfer_seconds"] + ctrl["model_load_seconds"] + ctrl["review_wall_s"]
        )
        return ExperimentOutcome(
            name="quant_comparison",
            variable_changed=f"quant: {baseline_manifest.quant_name} -> {candidate_manifest.quant_name} (source_changed={source_changed})",
            passed=passed,
            recommended=passed and faster_total,
            decision_reason=(
                f"Candidate {candidate_manifest.quant_name}: review_ok={treat['review_ok']}, "
                f"tool_ok={treat['tool_call_ok']}, source_checkpoint_changed={source_changed}."
            ),
            control=ctrl,
            treatment=treat,
            rollback_profile=profile.to_dict(),
        )
    except Exception as exc:
        return ExperimentOutcome(
            name="quant_comparison",
            variable_changed=f"quant: {baseline_manifest.quant_name} -> {candidate_manifest.quant_name}",
            passed=False,
            recommended=False,
            decision_reason=f"Quant comparison failed; keeping V1 baseline quant: {exc}",
            control={},
            treatment={},
            rollback_profile=profile.to_dict(),
            error=str(exc),
        )


def analyze_warm_idle_economics(
    *,
    cold_transfer_seconds: float,
    model_load_seconds: float,
    cu_rate_per_hour: float = 11.77,
    observed_arrival_gaps_seconds: list[float] | None = None,
) -> dict[str, Any]:
    """Compute exact break-even warm idle timeout vs cold restart cost in compute units."""
    cold_overhead_s = max(0.0, cold_transfer_seconds) + max(0.0, model_load_seconds)
    cold_restart_cu = (cold_overhead_s / 3600.0) * cu_rate_per_hour
    # Keeping the A100 warm is cheaper than releasing & cold-restarting whenever the next
    # job arrives sooner than `cold_overhead_s` (the break-even idle window!).
    breakeven_idle_s = cold_overhead_s
    gaps = [g for g in (observed_arrival_gaps_seconds or []) if g >= 0]
    pct_covered = (
        round(100.0 * sum(1 for g in gaps if g <= breakeven_idle_s) / len(gaps), 1)
        if gaps
        else None
    )
    recommended_idle_s = max(60.0, min(1800.0, round(breakeven_idle_s, 1)))
    return {
        "cold_transfer_seconds": round(cold_transfer_seconds, 2),
        "model_load_seconds": round(model_load_seconds, 2),
        "cold_restart_overhead_seconds": round(cold_overhead_s, 2),
        "cu_rate_per_hour": cu_rate_per_hour,
        "cold_restart_cu": round(cold_restart_cu, 4),
        "breakeven_warm_idle_seconds": round(breakeven_idle_s, 2),
        "recommended_warm_idle_seconds": recommended_idle_s,
        "arrival_gaps_within_breakeven_pct": pct_covered,
    }


def run_v2_experiment_suite(
    *,
    binary_path: str | Path,
    model_path: str | Path,
    base_profile: ServingProfile,
    budget: RuntimeBudget,
    cold_transfer_seconds: float = 276.6,
    model_load_seconds: float = 25.3,
    cu_rate_per_hour: float = 11.77,
    log_dir: Path | None = None,
    resource_monitor: ResourceMonitor | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run controlled V2 single-variable experiments and emit summary retaining V1 rollback."""
    started = utc_now_iso()
    slot_exp = run_slot_comparison(
        binary_path=binary_path,
        model_path=model_path,
        base_profile=base_profile,
        budget=budget,
        log_dir=log_dir,
        resource_monitor=resource_monitor,
        extra_env=extra_env,
    )
    prefix_exp = run_prefix_cache_comparison(
        binary_path=binary_path,
        model_path=model_path,
        base_profile=base_profile.with_changes(n_slots=1),
        budget=budget,
        log_dir=log_dir,
        resource_monitor=resource_monitor,
        extra_env=extra_env,
    )
    idle_econ = analyze_warm_idle_economics(
        cold_transfer_seconds=cold_transfer_seconds,
        model_load_seconds=model_load_seconds,
        cu_rate_per_hour=cu_rate_per_hour,
    )
    outcomes = [slot_exp, prefix_exp]
    return {
        "started_at_utc": started,
        "finished_at_utc": utc_now_iso(),
        "all_passed": all(o.passed for o in outcomes),
        "rollback_v1_profile": base_profile.with_changes(n_slots=1).to_dict(),
        "experiments": [o.to_dict() for o in outcomes],
        "warm_idle_economics": idle_econ,
    }


__all__ = [
    "ExperimentOutcome",
    "analyze_warm_idle_economics",
    "run_prefix_cache_comparison",
    "run_quant_comparison",
    "run_slot_comparison",
    "run_v2_experiment_suite",
]
