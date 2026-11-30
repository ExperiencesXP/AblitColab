"""V1 Full-context, KV-cache fallback ladder, and MTP paired qualification suite."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import statistics
import time
from typing import Any, Callable

from ablitcolab.client import CompletionResult, LlamaServerClient
from ablitcolab.deadline import RuntimeBudget, utc_now_iso
from ablitcolab.manifest import (
    DEFAULT_RESERVED_OUTPUT_TOKENS,
    KV_CACHE_TYPE_LADDER,
    QUALIFICATION_CONTEXT_LADDER,
    QUALIFICATION_REASONING_EFFORT,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import ResourceMonitor, compute_io_delta, sample_system_resources
from ablitcolab.server import LlamaServerManager, ServerStartupError


# Fixed, nonsensitive read-only lookup tool schema used across qualification and acceptance tests.
READONLY_LOOKUP_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_catalog_entry",
            "description": "Read-only lookup of an internal nonsensitive catalog record by ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "record_id": {
                        "type": "string",
                        "description": "Catalog record identifier (e.g. REC-4091).",
                    }
                },
                "required": ["record_id"],
                "additionalProperties": False,
            },
        },
    }
]

TOOL_FIXTURE_RECORD_ID = "REC-4091"
TOOL_FIXTURE_EXPECTED_VALUE = "COBALT-PINE-7319"
TOOL_FIXTURE_RESPONSE_JSON = (
    '{"record_id": "REC-4091", "status": "verified", "checksum_code": "COBALT-PINE-7319"}'
)

SMOKE_EXPECTED_TOKEN = "QUAL-SMOKE-OK-9142"
NEEDLE_BEGIN = "ALPHA-CEDAR-1104"
NEEDLE_MIDDLE = "DELTA-SPRUCE-5582"
NEEDLE_END = "OMEGA-BIRCH-8847"


@dataclass
class FixtureScore:
    """Separate scoring of truncation, recall/correctness, tool accuracy, and performance."""

    fixture_name: str
    passed: bool
    truncated: bool
    truncation_phase: str | None
    recall_passed: bool | None
    tool_accuracy_passed: bool | None
    status: str
    finish_reason: str | None
    prompt_tokens_counted: int | None
    wall_time_seconds: float
    ttft_seconds: float | None
    prompt_ms: float | None
    predicted_ms: float | None
    prompt_per_second: float | None
    predicted_per_second: float | None
    draft_n: int | None
    draft_n_accepted: int | None
    accepted_draft_fraction: float | None
    io_delta: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_near_limit_needle_messages(
    client: LlamaServerClient,
    *,
    slot_n_ctx: int,
    reserved_output_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS,
    sampling: SamplingConfig | None = None,
    tools: list[dict[str, Any]] | None = None,
    target_fill_fraction: float = 0.96,
    prefix_nonce: str = "RUN0",
) -> tuple[list[dict[str, Any]], int, dict[str, str]]:
    """Construct a deterministic nonsensitive prompt sized right up to slot_n_ctx - reserved_output_tokens.

    Places distinct verification tokens at beginning, middle, and end of the document,
    and counts the exact rendered prompt (including tool schemas) via server /apply-template + /tokenize.
    """
    cfg = sampling or SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
    max_prompt_tokens = max(512, slot_n_ctx - reserved_output_tokens)
    target_prompt_tokens = max(256, int(max_prompt_tokens * min(0.99, max(0.5, target_fill_fraction))))

    needles = {
        "beginning": NEEDLE_BEGIN,
        "middle": NEEDLE_MIDDLE,
        "end": NEEDLE_END,
    }

    system_msg = (
        "You are executing a deterministic long-context recall verification fixture. "
        "Extract the three requested tokens accurately and concisely."
    )

    def _assemble(n_blocks: int) -> list[dict[str, Any]]:
        half = n_blocks // 2
        lines_a = [
            f"[{prefix_nonce}-SEG-{i:05d}] Archive telemetry ledger entry {i}: nominal sensor reading "
            f"channel-{(i % 7) + 1} calibration state steady, sector north-{i % 19}, checksum offset {i * 13 % 997}."
            for i in range(half)
        ]
        lines_b = [
            f"[{prefix_nonce}-SEG-{i:05d}] Archive telemetry ledger entry {i}: nominal sensor reading "
            f"channel-{(i % 7) + 1} calibration state steady, sector south-{i % 19}, checksum offset {i * 17 % 997}."
            for i in range(half, n_blocks)
        ]
        doc = (
            f"BEGINNING_VERIFICATION_TOKEN={needles['beginning']}\n"
            + "\n".join(lines_a)
            + f"\nMIDDLE_VERIFICATION_TOKEN={needles['middle']}\n"
            + "\n".join(lines_b)
            + f"\nEND_VERIFICATION_TOKEN={needles['end']}\n\n"
            "Question: Return the exact values of BEGINNING_VERIFICATION_TOKEN, "
            "MIDDLE_VERIFICATION_TOKEN, and END_VERIFICATION_TOKEN."
        )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": doc},
        ]

    # Measure base overhead and per-block token cost once
    base_msgs = _assemble(2)
    base_toks = client.count_prompt_tokens(messages=base_msgs, tools=tools, sampling=cfg)
    sample_msgs = _assemble(12)
    sample_toks = client.count_prompt_tokens(messages=sample_msgs, tools=tools, sampling=cfg)
    toks_per_block = max(1.0, (sample_toks - base_toks) / 10.0)

    n_blocks = max(2, int((target_prompt_tokens - base_toks) / toks_per_block) + 2)

    # Calibrate in at most 4 exact server tokenization passes so we never overflow slot_n_ctx - reserved_output_tokens
    msgs = _assemble(n_blocks)
    actual_toks = client.count_prompt_tokens(messages=msgs, tools=tools, sampling=cfg)
    for _ in range(4):
        if actual_toks <= max_prompt_tokens and actual_toks >= int(target_prompt_tokens * 0.92):
            break
        delta_toks = target_prompt_tokens - actual_toks
        delta_blocks = int(delta_toks / toks_per_block)
        if delta_blocks == 0:
            if actual_toks > max_prompt_tokens and n_blocks > 2:
                delta_blocks = -max(1, int((actual_toks - max_prompt_tokens) / toks_per_block) + 1)
            else:
                break
        n_blocks = max(2, n_blocks + delta_blocks)
        msgs = _assemble(n_blocks)
        actual_toks = client.count_prompt_tokens(messages=msgs, tools=tools, sampling=cfg)

    # Hard guard: trim if still slightly over max_prompt_tokens
    while actual_toks > max_prompt_tokens and n_blocks > 2:
        over = actual_toks - max_prompt_tokens
        step = max(1, int(over / toks_per_block) + 1)
        n_blocks = max(2, n_blocks - step)
        msgs = _assemble(n_blocks)
        actual_toks = client.count_prompt_tokens(messages=msgs, tools=tools, sampling=cfg)

    return msgs, actual_toks, needles


def run_smoke_fixture(
    server: LlamaServerManager,
    *,
    max_tokens: int = 512,
    timeout_seconds: float = 120.0,
) -> FixtureScore:
    """Short smoke test verifying completion health and exact recall before heavy prefill."""
    cfg = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
    msgs = [
        {"role": "system", "content": "Follow instructions literally and concisely."},
        {"role": "user", "content": f"Reply with this exact token and nothing else: {SMOKE_EXPECTED_TOKEN}"},
    ]
    counted = server.client.count_prompt_tokens(messages=msgs, sampling=cfg)
    before = sample_system_resources(server_pid=server.pid)
    comp = server.client.stream_chat_completion(
        messages=msgs,
        max_tokens=max_tokens,
        sampling=cfg,
        timeout_seconds=timeout_seconds,
        slot_n_ctx=server.profile.ctx_size,
        validate_prompt_fit=False,
    )
    after = sample_system_resources(server_pid=server.pid)

    truncated = comp.finish_reason == "length"
    recall_ok = comp.status == "completed" and (SMOKE_EXPECTED_TOKEN in comp.content)
    passed = recall_ok and not truncated
    return _score_from_completion(
        fixture_name="smoke",
        comp=comp,
        prompt_tokens_counted=counted,
        passed=passed,
        recall_passed=recall_ok,
        tool_accuracy_passed=None,
        io_delta=compute_io_delta(before, after),
        details={"expected_token": SMOKE_EXPECTED_TOKEN, "content_preview": comp.content[:200]},
    )


def run_long_context_recall_fixture(
    server: LlamaServerManager,
    *,
    reserved_output_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS,
    target_fill_fraction: float = 0.96,
    timeout_seconds: float = 600.0,
    prefix_nonce: str = "QUAL",
    include_tools_in_budget: bool = True,
) -> FixtureScore:
    """Near-limit prompt test with beginning/middle/end needle retrieval and 4,096 reserved output tokens."""
    cfg = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
    tools = READONLY_LOOKUP_TOOLS if include_tools_in_budget else None
    msgs, counted, needles = build_near_limit_needle_messages(
        server.client,
        slot_n_ctx=server.profile.ctx_size,
        reserved_output_tokens=reserved_output_tokens,
        sampling=cfg,
        tools=tools,
        target_fill_fraction=target_fill_fraction,
        prefix_nonce=prefix_nonce,
    )
    server.client.ensure_context_capacity(
        prompt_tokens=counted,
        max_tokens=reserved_output_tokens,
        slot_n_ctx=server.profile.ctx_size,
    )

    before = sample_system_resources(server_pid=server.pid)
    comp = server.client.stream_chat_completion(
        messages=msgs,
        max_tokens=reserved_output_tokens,
        sampling=cfg,
        tools=tools,
        timeout_seconds=timeout_seconds,
        slot_n_ctx=server.profile.ctx_size,
        validate_prompt_fit=False,
    )
    after = sample_system_resources(server_pid=server.pid)

    found = {k: (v in comp.content) for k, v in needles.items()}
    recall_ok = comp.status == "completed" and all(found.values())
    truncated = comp.finish_reason == "length"
    passed = recall_ok and not truncated
    return _score_from_completion(
        fixture_name="long_context_needle_recall",
        comp=comp,
        prompt_tokens_counted=counted,
        passed=passed,
        recall_passed=recall_ok,
        tool_accuracy_passed=None,
        io_delta=compute_io_delta(before, after),
        details={
            "slot_n_ctx": server.profile.ctx_size,
            "reserved_output_tokens": reserved_output_tokens,
            "target_fill_fraction": target_fill_fraction,
            "needles_found": found,
            "content_preview": comp.content[:300],
        },
    )


def run_tool_roundtrip_fixture(
    server: LlamaServerManager,
    *,
    reserved_output_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS,
    tool_result_reserve_tokens: int = 512,
    timeout_seconds: float = 180.0,
) -> FixtureScore:
    """Two-turn structured tool round trip: verify valid tool_call args, feed result, verify turn-2 answer."""
    cfg = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You have a read-only catalog lookup tool. Always call lookup_catalog_entry "
                "before answering questions about catalog records."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Look up catalog record {TOOL_FIXTURE_RECORD_ID} using lookup_catalog_entry "
                "and report its exact checksum_code."
            ),
        },
    ]
    counted_t1 = server.client.count_prompt_tokens(
        messages=messages,
        tools=READONLY_LOOKUP_TOOLS,
        sampling=cfg,
    )
    server.client.ensure_context_capacity(
        prompt_tokens=counted_t1,
        max_tokens=reserved_output_tokens,
        slot_n_ctx=server.profile.ctx_size,
        extra_reserve=tool_result_reserve_tokens,
    )

    before = sample_system_resources(server_pid=server.pid)
    t1 = server.client.stream_chat_completion(
        messages=messages,
        max_tokens=reserved_output_tokens,
        sampling=cfg,
        tools=READONLY_LOOKUP_TOOLS,
        timeout_seconds=timeout_seconds,
        slot_n_ctx=server.profile.ctx_size,
        validate_prompt_fit=False,
    )

    # Validate Turn 1 emitted a valid structured tool call with matching arguments
    t1_truncated = t1.finish_reason == "length"
    valid_call = None
    parsed_args: Any = None
    for tc in t1.tool_calls:
        ok_json, args_obj = tc.arguments_valid_json()
        if tc.name == "lookup_catalog_entry" and ok_json and args_obj.get("record_id") == TOOL_FIXTURE_RECORD_ID:
            valid_call = tc
            parsed_args = args_obj
            break

    if t1.status != "completed" or valid_call is None:
        after = sample_system_resources(server_pid=server.pid)
        return _score_from_completion(
            fixture_name="structured_tool_roundtrip",
            comp=t1,
            prompt_tokens_counted=counted_t1,
            passed=False,
            recall_passed=False,
            tool_accuracy_passed=False,
            io_delta=compute_io_delta(before, after),
            details={
                "stage": "turn1_tool_call",
                "expected_tool": "lookup_catalog_entry",
                "expected_record_id": TOOL_FIXTURE_RECORD_ID,
                "observed_tool_calls": [tc.to_openai_dict() for tc in t1.tool_calls],
                "turn1_truncated": t1_truncated,
            },
        )

    # Turn 2: supply deterministic fixture tool result and verify final answer uses checksum_code
    assistant_turn1: dict[str, Any] = {
        "role": "assistant",
        "content": t1.content,
        "tool_calls": [tc.to_openai_dict() for tc in t1.tool_calls],
    }
    if t1.reasoning_content and cfg.preserve_thinking:
        assistant_turn1["reasoning_content"] = t1.reasoning_content

    turn2_messages = messages + [
        assistant_turn1,
        {
            "role": "tool",
            "tool_call_id": valid_call.id,
            "name": valid_call.name,
            "content": TOOL_FIXTURE_RESPONSE_JSON,
        },
    ]
    counted_t2 = server.client.count_prompt_tokens(
        messages=turn2_messages,
        tools=READONLY_LOOKUP_TOOLS,
        sampling=cfg,
    )
    server.client.ensure_context_capacity(
        prompt_tokens=counted_t2,
        max_tokens=reserved_output_tokens,
        slot_n_ctx=server.profile.ctx_size,
    )

    t2 = server.client.stream_chat_completion(
        messages=turn2_messages,
        max_tokens=reserved_output_tokens,
        sampling=cfg,
        tools=READONLY_LOOKUP_TOOLS,
        timeout_seconds=timeout_seconds,
        slot_n_ctx=server.profile.ctx_size,
        validate_prompt_fit=False,
    )
    after = sample_system_resources(server_pid=server.pid)

    t2_truncated = t2.finish_reason == "length"
    any_truncated = t1_truncated or t2_truncated
    value_used = t2.status == "completed" and (TOOL_FIXTURE_EXPECTED_VALUE in t2.content)
    tool_ok = True
    passed = tool_ok and value_used and not any_truncated

    return FixtureScore(
        fixture_name="structured_tool_roundtrip",
        passed=passed,
        truncated=any_truncated,
        truncation_phase=t2.truncation_phase or t1.truncation_phase,
        recall_passed=value_used,
        tool_accuracy_passed=tool_ok,
        status=t2.status,
        finish_reason=t2.finish_reason,
        prompt_tokens_counted=counted_t2,
        wall_time_seconds=round(t1.wall_time_seconds + t2.wall_time_seconds, 4),
        ttft_seconds=round(t1.ttft_seconds, 4) if t1.ttft_seconds is not None else None,
        prompt_ms=t2.prompt_ms,
        predicted_ms=t2.predicted_ms,
        prompt_per_second=t2.prompt_per_second,
        predicted_per_second=t2.predicted_per_second,
        draft_n=(t1.draft_n or 0) + (t2.draft_n or 0) if (t1.draft_n or t2.draft_n) else None,
        draft_n_accepted=(
            (t1.draft_n_accepted or 0) + (t2.draft_n_accepted or 0)
            if (t1.draft_n_accepted is not None or t2.draft_n_accepted is not None)
            else None
        ),
        accepted_draft_fraction=t2.accepted_draft_fraction or t1.accepted_draft_fraction,
        io_delta=compute_io_delta(before, after),
        details={
            "turn1_tool_name": valid_call.name,
            "turn1_parsed_args": parsed_args,
            "turn1_finish_reason": t1.finish_reason,
            "turn2_finish_reason": t2.finish_reason,
            "expected_value": TOOL_FIXTURE_EXPECTED_VALUE,
            "turn2_content_preview": t2.content[:300],
        },
    )


def run_mtp_canary_fixture(
    server: LlamaServerManager,
    *,
    max_tokens: int = 256,
    timeout_seconds: float = 120.0,
) -> FixtureScore:
    """Verify backend reports drafted and accepted tokens when MTP speculative decoding is active."""
    cfg = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
    msgs = [
        {"role": "system", "content": "Be direct and thorough."},
        {
            "role": "user",
            "content": (
                "Write a 6-step numbered checklist for verifying an atomic file write "
                "on a mounted network filesystem in Python."
            ),
        },
    ]
    counted = server.client.count_prompt_tokens(messages=msgs, sampling=cfg)
    before = sample_system_resources(server_pid=server.pid)
    comp = server.client.stream_chat_completion(
        messages=msgs,
        max_tokens=max_tokens,
        sampling=cfg,
        timeout_seconds=timeout_seconds,
        slot_n_ctx=server.profile.ctx_size,
        validate_prompt_fit=False,
    )
    after = sample_system_resources(server_pid=server.pid)

    reported_drafts = comp.draft_n is not None and comp.draft_n > 0 and comp.draft_n_accepted is not None
    passed = comp.status == "completed" and reported_drafts
    return _score_from_completion(
        fixture_name="mtp_draft_canary",
        comp=comp,
        prompt_tokens_counted=counted,
        passed=passed,
        recall_passed=reported_drafts,
        tool_accuracy_passed=None,
        io_delta=compute_io_delta(before, after),
        details={"draft_reported": reported_drafts},
    )


def _score_from_completion(
    *,
    fixture_name: str,
    comp: CompletionResult,
    prompt_tokens_counted: int | None,
    passed: bool,
    recall_passed: bool | None,
    tool_accuracy_passed: bool | None,
    io_delta: dict[str, Any],
    details: dict[str, Any],
) -> FixtureScore:
    return FixtureScore(
        fixture_name=fixture_name,
        passed=passed,
        truncated=(comp.finish_reason == "length"),
        truncation_phase=comp.truncation_phase,
        recall_passed=recall_passed,
        tool_accuracy_passed=tool_accuracy_passed,
        status=comp.status,
        finish_reason=comp.finish_reason,
        prompt_tokens_counted=prompt_tokens_counted,
        wall_time_seconds=round(comp.wall_time_seconds, 4),
        ttft_seconds=round(comp.ttft_seconds, 4) if comp.ttft_seconds is not None else None,
        prompt_ms=comp.prompt_ms,
        predicted_ms=comp.predicted_ms,
        prompt_per_second=comp.prompt_per_second,
        predicted_per_second=comp.predicted_per_second,
        draft_n=comp.draft_n,
        draft_n_accepted=comp.draft_n_accepted,
        accepted_draft_fraction=comp.accepted_draft_fraction,
        io_delta=io_delta,
        details=details,
    )


@dataclass
class QualificationReport:
    qualified: bool
    selected_profile: dict[str, Any] | None
    mtp_recommended: bool
    mtp_decision_reason: str
    qualified_context_window: int | None
    downgrade_history: list[dict[str, Any]] = field(default_factory=list)
    profile_attempts: list[dict[str, Any]] = field(default_factory=list)
    kv_cache_comparison: dict[str, Any] | None = None
    mtp_paired_comparison: dict[str, Any] | None = None
    started_at_utc: str = field(default_factory=utc_now_iso)
    finished_at_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_v1_qualification(
    *,
    binary_path: str | Path,
    target_shard1_path: str | Path,
    draft_path: str | Path | None,
    base_profile: ServingProfile,
    budget: RuntimeBudget,
    log_dir: Path,
    resource_monitor: ResourceMonitor | None = None,
    context_ladder: tuple[int, ...] = QUALIFICATION_CONTEXT_LADDER,
    kv_ladder: tuple[tuple[str, str], ...] = KV_CACHE_TYPE_LADDER,
    paired_repeats: int = 3,
    compare_kv_cache_types: bool = False,
    target_fill_fraction: float = 0.96,
    server_factory: Callable[[ServingProfile, Path], LlamaServerManager] | None = None,
) -> QualificationReport:
    """Execute full V1 context + KV-cache fallback ladder and target-only vs MTP paired comparison.

    Ladder order (per Design Doc § Full-context and MTP qualification):
      1. Prioritize full context (262,144): try f16 K/V first, then q8_0 K/V BEFORE lowering context.
      2. If 262,144 fails both cache types, try 131,072 (f16 -> q8_0), then 65,536 (f16 -> q8_0).
      3. Record the reason for every downgrade; reject silent context reduction or unsupported flags.
      4. Optionally compare f16 vs q8_0 at the same deep prompt length (drafting disabled) if both fit.
      5. At the largest passing window, launch with MTP sidecar (-md ... --spec-type draft-mtp --spec-draft-n-max 2),
         verify draft token reporting + identical fixtures, and compare median warm end-to-end times across
         repeated paired runs (separating cold and warm runs).
      6. Enable MTP by default ONLY if it improves median end-to-end time and passes all correctness checks.
    """
    report = QualificationReport(
        qualified=False,
        selected_profile=None,
        mtp_recommended=False,
        mtp_decision_reason="not_evaluated",
        qualified_context_window=None,
    )

    def _make_server(profile: ServingProfile, label: str) -> LlamaServerManager:
        log_file = log_dir / f"qual_{label}.log"
        if server_factory is not None:
            return server_factory(profile, log_file)
        return LlamaServerManager(
            binary_path=binary_path,
            target_shard1_path=target_shard1_path,
            profile=profile,
            draft_path=draft_path if profile.enable_mtp else None,
            log_file=log_file,
            resource_monitor=resource_monitor,
        )

    def _evaluate_profile(
        profile: ServingProfile,
        label: str,
        *,
        run_mtp_canary: bool = False,
        repeats: int = 1,
    ) -> tuple[bool, dict[str, Any]]:
        attempt_rec: dict[str, Any] = {
            "label": label,
            "profile": profile.to_dict(),
            "started_at_utc": utc_now_iso(),
            "readiness": None,
            "fixtures": [],
            "cold_wall_seconds": None,
            "warm_wall_seconds_list": [],
            "median_warm_wall_seconds": None,
            "passed": False,
            "failure_reason": None,
        }
        srv = _make_server(profile, label)
        try:
            readiness = srv.start(budget=budget)
            attempt_rec["readiness"] = readiness.to_dict()

            # 1. Smoke test
            smoke = run_smoke_fixture(srv, timeout_seconds=budget.bound_work_timeout(120.0))
            attempt_rec["fixtures"].append(smoke.to_dict())
            if not smoke.passed:
                attempt_rec["failure_reason"] = f"smoke fixture failed: {smoke.details}"
                return False, attempt_rec

            # 2. Optional MTP canary check (verify backend reports drafted/accepted tokens)
            if run_mtp_canary:
                canary = run_mtp_canary_fixture(srv, timeout_seconds=budget.bound_work_timeout(120.0))
                attempt_rec["fixtures"].append(canary.to_dict())
                if not canary.passed:
                    attempt_rec["failure_reason"] = "MTP canary failed to report drafted/accepted tokens"
                    return False, attempt_rec

            # 3. Near-limit full-context beginning/middle/end needle retrieval (cold + optional warm repeats)
            cold_long = run_long_context_recall_fixture(
                srv,
                reserved_output_tokens=profile.reserved_output_tokens,
                target_fill_fraction=target_fill_fraction,
                timeout_seconds=budget.bound_work_timeout(600.0),
                prefix_nonce=f"{label}-COLD",
            )
            attempt_rec["fixtures"].append({**cold_long.to_dict(), "run_phase": "cold"})
            attempt_rec["cold_wall_seconds"] = cold_long.wall_time_seconds
            if not cold_long.passed:
                attempt_rec["failure_reason"] = (
                    f"long_context_needle_recall failed (truncated={cold_long.truncated}, "
                    f"recall={cold_long.recall_passed}, phase={cold_long.truncation_phase})"
                )
                return False, attempt_rec

            # 4. Structured tool round trip
            tool_score = run_tool_roundtrip_fixture(
                srv,
                reserved_output_tokens=profile.reserved_output_tokens,
                timeout_seconds=budget.bound_work_timeout(180.0),
            )
            attempt_rec["fixtures"].append(tool_score.to_dict())
            if not tool_score.passed:
                attempt_rec["failure_reason"] = (
                    f"structured_tool_roundtrip failed (tool_acc={tool_score.tool_accuracy_passed}, "
                    f"recall={tool_score.recall_passed}, truncated={tool_score.truncated})"
                )
                return False, attempt_rec

            # 5. Repeated warm paired runs (fresh prefix per repeat to avoid KV prefix cache skew)
            warm_walls: list[float] = []
            for rep_idx in range(repeats):
                if budget.work_deadline_expired():
                    break
                rep_long = run_long_context_recall_fixture(
                    srv,
                    reserved_output_tokens=profile.reserved_output_tokens,
                    target_fill_fraction=target_fill_fraction,
                    timeout_seconds=budget.bound_work_timeout(600.0),
                    prefix_nonce=f"{label}-WARM-{rep_idx + 1}",
                )
                attempt_rec["fixtures"].append({**rep_long.to_dict(), "run_phase": f"warm_{rep_idx + 1}"})
                if not rep_long.passed:
                    attempt_rec["failure_reason"] = f"warm repeat {rep_idx + 1} failed correctness/truncation"
                    return False, attempt_rec
                warm_walls.append(rep_long.wall_time_seconds)

            attempt_rec["warm_wall_seconds_list"] = warm_walls
            if warm_walls:
                attempt_rec["median_warm_wall_seconds"] = round(statistics.median(warm_walls), 4)
            attempt_rec["passed"] = True
            return True, attempt_rec

        except ServerStartupError as exc:
            attempt_rec["failure_reason"] = f"startup_error[{exc.code}]: {exc}"
            if exc.parsed_logs is not None:
                attempt_rec["parsed_logs"] = exc.parsed_logs.to_dict()
            return False, attempt_rec
        except Exception as exc:
            attempt_rec["failure_reason"] = f"{type(exc).__name__}: {exc}"
            return False, attempt_rec
        finally:
            srv.stop(drain_seconds=10.0)

    # Phase 1: Target-only fallback ladder (prioritize full context, f16 -> q8_0 before lowering context)
    passing_target_profile: ServingProfile | None = None
    passing_target_record: dict[str, Any] | None = None

    for ctx_size in context_ladder:
        for cache_k, cache_v in kv_ladder:
            if budget.work_deadline_expired():
                report.downgrade_history.append(
                    {
                        "ctx_size": ctx_size,
                        "cache_type_k": cache_k,
                        "cache_type_v": cache_v,
                        "reason": "work_deadline_expired",
                    }
                )
                break
            candidate = base_profile.with_changes(
                ctx_size=ctx_size,
                cache_type_k=cache_k,
                cache_type_v=cache_v,
                enable_mtp=False,
            )
            label = f"target_c{ctx_size}_{cache_k}_{cache_v}"
            ok, rec = _evaluate_profile(candidate, label, run_mtp_canary=False, repeats=paired_repeats)
            report.profile_attempts.append(rec)
            if ok:
                passing_target_profile = candidate
                passing_target_record = rec
                break
            report.downgrade_history.append(
                {
                    "ctx_size": ctx_size,
                    "cache_type_k": cache_k,
                    "cache_type_v": cache_v,
                    "enable_mtp": False,
                    "reason": rec.get("failure_reason") or "qualification_failed",
                }
            )
        if passing_target_profile is not None or budget.work_deadline_expired():
            break

    if passing_target_profile is None or passing_target_record is None:
        report.qualified = False
        report.mtp_decision_reason = "target_only_failed_all_ladder_profiles"
        report.finished_at_utc = utc_now_iso()
        return report

    report.qualified = True
    report.qualified_context_window = passing_target_profile.ctx_size
    report.selected_profile = passing_target_profile.to_dict()

    # Optional KV cache comparison when f16 passed and operator requests f16 vs q8_0 deep prompt comparison
    if (
        compare_kv_cache_types
        and passing_target_profile.cache_type_k == "f16"
        and not budget.work_deadline_expired()
    ):
        q8_candidate = passing_target_profile.with_changes(
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            enable_mtp=False,
        )
        q8_ok, q8_rec = _evaluate_profile(
            q8_candidate,
            f"compare_q8_c{q8_candidate.ctx_size}",
            run_mtp_canary=False,
            repeats=1,
        )
        report.profile_attempts.append(q8_rec)
        report.kv_cache_comparison = {
            "ctx_size": passing_target_profile.ctx_size,
            "f16_cold_wall_seconds": passing_target_record.get("cold_wall_seconds"),
            "f16_median_warm_wall_seconds": passing_target_record.get("median_warm_wall_seconds"),
            "q8_0_passed": q8_ok,
            "q8_0_cold_wall_seconds": q8_rec.get("cold_wall_seconds"),
            "q8_0_median_warm_wall_seconds": q8_rec.get("median_warm_wall_seconds"),
        }

    # Phase 2: Qualify MTP sidecar at the EXACT same passing context window & cache type
    if draft_path is None or not Path(draft_path).exists():
        report.mtp_recommended = False
        report.mtp_decision_reason = "mtp_sidecar_not_present"
        report.finished_at_utc = utc_now_iso()
        return report

    if budget.work_deadline_expired():
        report.mtp_recommended = False
        report.mtp_decision_reason = "work_deadline_expired_before_mtp_comparison"
        report.finished_at_utc = utc_now_iso()
        return report

    mtp_candidate = passing_target_profile.with_changes(enable_mtp=True)
    mtp_label = f"mtp_c{mtp_candidate.ctx_size}_{mtp_candidate.cache_type_k}_{mtp_candidate.cache_type_v}"
    mtp_ok, mtp_rec = _evaluate_profile(
        mtp_candidate,
        mtp_label,
        run_mtp_canary=True,
        repeats=paired_repeats,
    )
    report.profile_attempts.append(mtp_rec)

    target_median = passing_target_record.get("median_warm_wall_seconds")
    mtp_median = mtp_rec.get("median_warm_wall_seconds")
    report.mtp_paired_comparison = {
        "ctx_size": passing_target_profile.ctx_size,
        "cache_type_k": passing_target_profile.cache_type_k,
        "cache_type_v": passing_target_profile.cache_type_v,
        "paired_repeats": paired_repeats,
        "target_only_cold_wall_seconds": passing_target_record.get("cold_wall_seconds"),
        "target_only_median_warm_wall_seconds": target_median,
        "mtp_passed": mtp_ok,
        "mtp_cold_wall_seconds": mtp_rec.get("cold_wall_seconds"),
        "mtp_median_warm_wall_seconds": mtp_median,
        "mtp_failure_reason": mtp_rec.get("failure_reason"),
    }

    if not mtp_ok:
        report.mtp_recommended = False
        report.mtp_decision_reason = f"mtp_failed_keeping_target_only: {mtp_rec.get('failure_reason')}"
        report.downgrade_history.append(
            {
                "ctx_size": mtp_candidate.ctx_size,
                "cache_type_k": mtp_candidate.cache_type_k,
                "cache_type_v": mtp_candidate.cache_type_v,
                "enable_mtp": True,
                "reason": mtp_rec.get("failure_reason") or "mtp_qualification_failed",
            }
        )
    elif target_median is not None and mtp_median is not None and mtp_median < target_median:
        report.mtp_recommended = True
        report.mtp_decision_reason = (
            f"mtp_improved_median_e2e_time ({mtp_median:.3f}s < {target_median:.3f}s)"
        )
        report.selected_profile = mtp_candidate.to_dict()
    else:
        report.mtp_recommended = False
        report.mtp_decision_reason = (
            f"mtp_did_not_improve_median_e2e_time (mtp={mtp_median}, target={target_median}); keeping target-only"
        )

    report.finished_at_utc = utc_now_iso()
    return report
