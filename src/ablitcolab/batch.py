"""V1 Batch mode delivery engine with durable publication, digest deduplication, and crash recovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Callable

from ablitcolab.client import CancellationToken, ContextOverflowError
from ablitcolab.deadline import RuntimeBudget, utc_now_iso
from ablitcolab.manifest import (
    DEFAULT_BATCH_REASONING_EFFORT,
    SUPPORTED_REASONING_EFFORTS,
    ModelManifest,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import redact_secrets
from ablitcolab.server import LlamaServerManager
from ablitcolab.storage import (
    DurableWriter,
    SingleWriterLock,
    StorageLayout,
    canonical_json_digest,
)


_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,127}$")


@dataclass(frozen=True)
class BatchJob:
    """Validated immutable batch job input."""

    job_id: str
    priority: int
    messages: list[dict[str, Any]]
    max_tokens: int
    timeout_seconds: float
    reasoning_effort: str
    enable_thinking: bool
    preserve_thinking: bool
    tools: list[dict[str, Any]] | None
    sampling_overrides: dict[str, Any] | None
    metadata: dict[str, Any]
    source_path: Path
    input_digest: str

    def build_sampling_config(self) -> SamplingConfig:
        base = (
            SamplingConfig.thinking_defaults(
                reasoning_effort=self.reasoning_effort,
                preserve_thinking=self.preserve_thinking,
            )
            if self.enable_thinking
            else SamplingConfig.instruct_defaults()
        )
        return base.with_overrides(self.sampling_overrides)


@dataclass(frozen=True)
class MalformedJobRecord:
    filename: str
    source_path: str
    error: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchSnapshot:
    """Immutable snapshot of pending job files taken at batch startup."""

    taken_at_utc: str
    raw_files: tuple[Path, ...]

    @property
    def is_empty(self) -> bool:
        return len(self.raw_files) == 0


def snapshot_pending_files(layout: StorageLayout) -> BatchSnapshot:
    """Snapshot pending/*.json filenames at startup; files arriving later belong to the next batch."""
    if not layout.pending_dir.exists():
        return BatchSnapshot(taken_at_utc=utc_now_iso(), raw_files=())
    files = sorted(
        p
        for p in layout.pending_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".json"
    )
    return BatchSnapshot(taken_at_utc=utc_now_iso(), raw_files=tuple(files))


def compute_job_input_digest(canonical_fields: dict[str, Any]) -> str:
    return canonical_json_digest(canonical_fields)


def parse_batch_job_file(path: Path) -> tuple[BatchJob | None, MalformedJobRecord | None]:
    """Parse and strictly validate a single pending job JSON file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"Invalid JSON or unreadable file: {exc}",
        )

    if not isinstance(raw, dict):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error="Job file root must be a JSON object",
        )

    job_id = raw.get("job_id")
    if not isinstance(job_id, str) or not _SAFE_JOB_ID_RE.match(job_id):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"Invalid or missing job_id: {job_id!r}",
        )

    priority = raw.get("priority", 100)
    if isinstance(priority, bool) or not isinstance(priority, int):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"priority must be an integer, got {priority!r}",
        )

    messages = raw.get("messages")
    if not isinstance(messages, list) or not messages or not all(
        isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages
    ):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error="messages must be a non-empty list of role-bearing message objects",
        )

    max_tokens_raw = raw.get("max_tokens", raw.get("output_token_allowance"))
    if isinstance(max_tokens_raw, bool) or not isinstance(max_tokens_raw, int) or max_tokens_raw <= 0:
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"max_tokens / output_token_allowance must be a positive integer, got {max_tokens_raw!r}",
        )

    timeout_raw = raw.get("timeout_seconds", raw.get("timeout", 300.0))
    if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)) or float(timeout_raw) <= 0:
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"timeout / timeout_seconds must be a positive number, got {timeout_raw!r}",
        )

    enable_thinking = raw.get("enable_thinking", True)
    if not isinstance(enable_thinking, bool):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"enable_thinking must be a boolean, got {enable_thinking!r}",
        )

    preserve_thinking = raw.get("preserve_thinking", True)
    if not isinstance(preserve_thinking, bool):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"preserve_thinking must be a boolean, got {preserve_thinking!r}",
        )

    reasoning_effort = raw.get("reasoning_effort", DEFAULT_BATCH_REASONING_EFFORT)
    if not isinstance(reasoning_effort, str):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"reasoning_effort must be a string, got {reasoning_effort!r}",
        )
    if enable_thinking and reasoning_effort not in SUPPORTED_REASONING_EFFORTS:
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=(
                f"Unsupported reasoning_effort={reasoning_effort!r}; "
                f"supported values are {SUPPORTED_REASONING_EFFORTS}"
            ),
        )

    tools = raw.get("tools")
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error="tools must be a list of tool definition objects when provided",
        )

    sampling_overrides = raw.get("sampling")
    if sampling_overrides is not None and not isinstance(sampling_overrides, dict):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error="sampling overrides must be an object when provided",
        )

    metadata = raw.get("metadata") or {}
    if not isinstance(metadata, dict):
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error="metadata must be an object when provided",
        )

    # Validate sampling overrides eagerly so malformed overrides fail cleanly before inference
    canonical_fields = {
        "job_id": job_id,
        "priority": priority,
        "messages": messages,
        "max_tokens": max_tokens_raw,
        "timeout_seconds": float(timeout_raw),
        "reasoning_effort": reasoning_effort,
        "enable_thinking": enable_thinking,
        "preserve_thinking": preserve_thinking,
        "tools": tools,
        "sampling": sampling_overrides,
    }
    job = BatchJob(
        job_id=job_id,
        priority=priority,
        messages=messages,
        max_tokens=max_tokens_raw,
        timeout_seconds=float(timeout_raw),
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
        tools=tools,
        sampling_overrides=sampling_overrides,
        metadata=metadata,
        source_path=path,
        input_digest=compute_job_input_digest(canonical_fields),
    )
    try:
        job.build_sampling_config()
    except ValueError as exc:
        return None, MalformedJobRecord(
            filename=path.name,
            source_path=str(path),
            error=f"Invalid sampling overrides: {exc}",
        )
    return job, None


@dataclass
class BatchRunSummary:
    run_id: str
    started_at_utc: str
    finished_at_utc: str | None = None
    exit_reason: str = "completed"
    snapshot_file_count: int = 0
    completed_job_ids: list[str] = field(default_factory=list)
    failed_job_ids: list[str] = field(default_factory=list)
    skipped_completed_job_ids: list[str] = field(default_factory=list)
    skipped_failed_job_ids: list[str] = field(default_factory=list)
    rejected_reused_id_conflicts: list[dict[str, Any]] = field(default_factory=list)
    malformed_inputs: list[dict[str, Any]] = field(default_factory=list)
    incomplete_job_ids: list[str] = field(default_factory=list)
    unconfirmed_publications: list[dict[str, Any]] = field(default_factory=list)
    slot_recoveries: list[dict[str, Any]] = field(default_factory=list)
    job_outcomes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_existing_result(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, f"Existing result {path} is not a JSON object"
        return data, None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"Existing result {path} is unreadable: {exc}"


class BatchRunner:
    """Executes a snapshotted finite V1 batch against a single-slot llama-server."""

    def __init__(
        self,
        *,
        layout: StorageLayout,
        writer: DurableWriter,
        server: LlamaServerManager,
        manifest: ModelManifest,
        llama_build_id: str,
        profile: ServingProfile,
        run_id: str,
        budget: RuntimeBudget,
        slot_grace_seconds: float = 10.0,
        retry_failed: bool = False,
        cancel_token: CancellationToken | None = None,
        on_stage: Callable[[str, BatchJob], None] | None = None,
    ) -> None:
        self.layout = layout
        self.writer = writer
        self.server = server
        self.manifest = manifest
        self.llama_build_id = llama_build_id
        self.profile = profile
        self.run_id = run_id
        self.budget = budget
        self.slot_grace_seconds = slot_grace_seconds
        self.retry_failed = retry_failed
        self.cancel_token = cancel_token or CancellationToken()
        self.on_stage = on_stage

    def run_snapshot(self, snapshot: BatchSnapshot) -> BatchRunSummary:
        """Process a pre-captured snapshot of pending files under single-writer exclusivity."""
        summary = BatchRunSummary(
            run_id=self.run_id,
            started_at_utc=utc_now_iso(),
            snapshot_file_count=len(snapshot.raw_files),
        )
        if snapshot.is_empty:
            summary.exit_reason = "empty_batch"
            summary.finished_at_utc = utc_now_iso()
            return summary

        self.layout.ensure_dirs()
        with SingleWriterLock(self.layout.batch_dir, self.run_id):
            valid_jobs: list[BatchJob] = []
            seen_in_pending: dict[str, BatchJob] = {}

            for path in snapshot.raw_files:
                if not path.exists():
                    continue
                job, bad = parse_batch_job_file(path)
                if bad is not None:
                    summary.malformed_inputs.append(bad.to_dict())
                    continue
                assert job is not None
                prev = seen_in_pending.get(job.job_id)
                if prev is not None:
                    if prev.input_digest != job.input_digest:
                        # Ambiguous duplicate ID in pending/ with changed inputs: reject both for reconciliation
                        valid_jobs = [j for j in valid_jobs if j.job_id != job.job_id]
                        summary.rejected_reused_id_conflicts.append(
                            {
                                "job_id": job.job_id,
                                "reason": "duplicate_pending_job_id_with_different_inputs",
                                "files": [prev.source_path.name, job.source_path.name],
                                "digests": [prev.input_digest, job.input_digest],
                            }
                        )
                    else:
                        summary.malformed_inputs.append(
                            {
                                "filename": job.source_path.name,
                                "source_path": str(job.source_path),
                                "error": f"Duplicate identical pending file for job_id={job.job_id}; skipped duplicate",
                            }
                        )
                    continue
                seen_in_pending[job.job_id] = job
                valid_jobs.append(job)

            # Deterministic ordering: ascending priority (lower number = higher priority), tie-break by job_id
            valid_jobs.sort(key=lambda j: (j.priority, j.job_id))

            for job in valid_jobs:
                if self.cancel_token.is_cancelled():
                    summary.exit_reason = "cancelled"
                    break
                if self.budget.work_deadline_expired():
                    summary.exit_reason = "deadline_exceeded"
                    break

                self._process_single_job(job, summary)

                if self.cancel_token.is_cancelled():
                    summary.exit_reason = "cancelled"
                    break
                if self.budget.work_deadline_expired():
                    summary.exit_reason = "deadline_exceeded"
                    break

        summary.finished_at_utc = utc_now_iso()
        return summary

    def _process_single_job(self, job: BatchJob, summary: BatchRunSummary) -> None:
        completed_path = self.layout.completed_dir / f"{job.job_id}.json"
        failed_path = self.layout.failed_dir / f"{job.job_id}.json"

        # 1. Reconcile against existing authoritative results
        existing_completed, comp_err = _read_existing_result(completed_path)
        if comp_err is not None:
            summary.rejected_reused_id_conflicts.append(
                {
                    "job_id": job.job_id,
                    "reason": "unreadable_existing_completed_result",
                    "error": comp_err,
                    "pending_file": job.source_path.name,
                }
            )
            return
        if existing_completed is not None:
            existing_digest = existing_completed.get("input_digest")
            if existing_digest == job.input_digest:
                # Crash-after-publication-before-archival recovery: skip re-inference and archive pending input
                arch = self.writer.archive_file_verified(job.source_path, self.layout.archive_dir)
                summary.skipped_completed_job_ids.append(job.job_id)
                summary.job_outcomes.append(
                    {
                        "job_id": job.job_id,
                        "action": "skipped_already_completed",
                        "input_digest": job.input_digest,
                        "archive_status": arch.status,
                    }
                )
                return
            # Reject reused job_id with changed inputs; preserve existing authoritative result and ambiguous pending file
            summary.rejected_reused_id_conflicts.append(
                {
                    "job_id": job.job_id,
                    "reason": "reused_job_id_with_changed_inputs",
                    "existing_result": str(completed_path),
                    "existing_digest": existing_digest,
                    "pending_digest": job.input_digest,
                    "pending_file": job.source_path.name,
                }
            )
            return

        attempt = 1
        existing_failed, fail_err = _read_existing_result(failed_path)
        if fail_err is not None:
            summary.rejected_reused_id_conflicts.append(
                {
                    "job_id": job.job_id,
                    "reason": "unreadable_existing_failed_result",
                    "error": fail_err,
                    "pending_file": job.source_path.name,
                }
            )
            return
        if existing_failed is not None:
            existing_digest = existing_failed.get("input_digest")
            if existing_digest != job.input_digest:
                summary.rejected_reused_id_conflicts.append(
                    {
                        "job_id": job.job_id,
                        "reason": "reused_job_id_with_changed_inputs",
                        "existing_result": str(failed_path),
                        "existing_digest": existing_digest,
                        "pending_digest": job.input_digest,
                        "pending_file": job.source_path.name,
                    }
                )
                return
            if not self.retry_failed:
                arch = self.writer.archive_file_verified(job.source_path, self.layout.archive_dir)
                summary.skipped_failed_job_ids.append(job.job_id)
                summary.job_outcomes.append(
                    {
                        "job_id": job.job_id,
                        "action": "skipped_prior_terminal_failure",
                        "input_digest": job.input_digest,
                        "archive_status": arch.status,
                    }
                )
                return
            attempt = int(existing_failed.get("attempt") or 1) + 1

        # 2. Bound generation timeout by remaining work deadline
        remaining_work = self.budget.remaining_work_seconds()
        if remaining_work <= 0.0:
            summary.incomplete_job_ids.append(job.job_id)
            summary.exit_reason = "deadline_exceeded"
            return

        effective_timeout = min(job.timeout_seconds, remaining_work)
        bounded_by_run_deadline = remaining_work < job.timeout_seconds
        sampling = job.build_sampling_config()
        started_at = utc_now_iso()

        # 3. Validate prompt + output allowance fits active slot capacity
        try:
            prompt_tokens = self.server.client.count_prompt_tokens(
                messages=job.messages,
                tools=job.tools,
                sampling=sampling,
                timeout=min(30.0, effective_timeout),
            )
            self.server.client.ensure_context_capacity(
                prompt_tokens=prompt_tokens,
                max_tokens=job.max_tokens,
                slot_n_ctx=self.profile.ctx_size,
            )
        except ContextOverflowError as exc:
            self._publish_terminal_failure(
                job=job,
                attempt=attempt,
                started_at=started_at,
                error_code="context_overflow",
                error_message=str(exc),
                sampling=sampling,
                summary=summary,
            )
            return
        except Exception as exc:
            self._publish_terminal_failure(
                job=job,
                attempt=attempt,
                started_at=started_at,
                error_code="prompt_count_error",
                error_message=str(exc),
                sampling=sampling,
                summary=summary,
            )
            return

        # 4. Stream completion
        comp = self.server.client.stream_chat_completion(
            messages=job.messages,
            max_tokens=job.max_tokens,
            sampling=sampling,
            tools=job.tools,
            timeout_seconds=effective_timeout,
            cancel_token=self.cancel_token,
            slot_n_ctx=self.profile.ctx_size,
            validate_prompt_fit=False,
        )

        # 5. Handle cancellation / run deadline vs per-job timeout vs errors
        if comp.status == "cancelled" or (
            comp.status == "deadline_exceeded" and (bounded_by_run_deadline or self.budget.work_deadline_expired())
        ):
            # Do NOT publish partial success or partial tool call; leave pending input intact for next boot.
            recovery = self.server.ensure_slot_released_or_restart(
                grace_seconds=self.slot_grace_seconds,
                budget=self.budget,
                allow_restart=not self.cancel_token.is_cancelled(),
            )
            summary.slot_recoveries.append({"job_id": job.job_id, **recovery.to_dict()})
            summary.incomplete_job_ids.append(job.job_id)
            summary.job_outcomes.append(
                {
                    "job_id": job.job_id,
                    "action": "incomplete_interrupted",
                    "status": comp.status,
                    "interrupted_phase": comp.interrupted_phase,
                    "slot_recovery": recovery.to_dict(),
                }
            )
            return

        if comp.status == "deadline_exceeded":
            # Per-job timeout while runtime budget remains alive: verify slot release, publish terminal failure (no partial output)
            recovery = self.server.ensure_slot_released_or_restart(
                grace_seconds=self.slot_grace_seconds,
                budget=self.budget,
                allow_restart=True,
            )
            summary.slot_recoveries.append({"job_id": job.job_id, **recovery.to_dict()})
            self._publish_terminal_failure(
                job=job,
                attempt=attempt,
                started_at=started_at,
                error_code="job_timeout",
                error_message=comp.error or f"Job exceeded timeout of {job.timeout_seconds}s",
                sampling=sampling,
                summary=summary,
                timing=comp.to_timing_dict(),
                tokens=comp.to_tokens_dict(),
                interrupted_phase=comp.interrupted_phase,
            )
            return

        if comp.status != "completed":
            recovery = self.server.ensure_slot_released_or_restart(
                grace_seconds=self.slot_grace_seconds,
                budget=self.budget,
                allow_restart=True,
            )
            summary.slot_recoveries.append({"job_id": job.job_id, **recovery.to_dict()})
            self._publish_terminal_failure(
                job=job,
                attempt=attempt,
                started_at=started_at,
                error_code="inference_error",
                error_message=comp.error or "Streaming completion error",
                sampling=sampling,
                summary=summary,
                timing=comp.to_timing_dict(),
                tokens=comp.to_tokens_dict(),
            )
            return

        # 6. Build authoritative success record and publish durably
        if self.on_stage is not None:
            self.on_stage("before_publish", job)

        result_record: dict[str, Any] = {
            "job_id": job.job_id,
            "input_digest": job.input_digest,
            "run_id": self.run_id,
            "attempt": attempt,
            "model_repo": self.manifest.repo_id,
            "model_revision": self.manifest.revision,
            "model_quant": self.manifest.quant_name,
            "llama_build_id": self.llama_build_id,
            "serving_profile": self.profile.to_dict(),
            "status": "completed",
            "output": comp.to_output_dict(),
            "error": None,
            "effective_request_settings": comp.effective_request_settings,
            "timing": {
                "started_at_utc": started_at,
                "finished_at_utc": utc_now_iso(),
                **comp.to_timing_dict(),
            },
            "tokens": comp.to_tokens_dict(),
            "finish_reason": comp.finish_reason,
            "truncation_phase": comp.truncation_phase,
            "metadata": redact_secrets(job.metadata),
        }

        pub = self.writer.write_json_verified(
            completed_path,
            result_record,
            deadline_monotonic=self.budget.total_deadline_monotonic,
        )
        if not pub.confirmed:
            summary.unconfirmed_publications.append(
                {"job_id": job.job_id, "target": str(completed_path), **pub.to_dict()}
            )
            # Keep pending input untouched when publication cannot be confirmed!
            summary.job_outcomes.append(
                {
                    "job_id": job.job_id,
                    "action": "publication_unconfirmed",
                    "publication_status": pub.status,
                    "error": pub.error,
                }
            )
            return

        summary.completed_job_ids.append(job.job_id)

        if self.on_stage is not None:
            self.on_stage("after_publish_before_archive", job)

        # 7. Archive pending input ONLY after confirming completed result is readable
        arch = self.writer.archive_file_verified(job.source_path, self.layout.archive_dir)
        summary.job_outcomes.append(
            {
                "job_id": job.job_id,
                "action": "completed",
                "finish_reason": comp.finish_reason,
                "truncation_phase": comp.truncation_phase,
                "publication_status": pub.status,
                "archive_status": arch.status,
                "wall_time_seconds": round(comp.wall_time_seconds, 4),
            }
        )

    def _publish_terminal_failure(
        self,
        *,
        job: BatchJob,
        attempt: int,
        started_at: str,
        error_code: str,
        error_message: str,
        sampling: SamplingConfig,
        summary: BatchRunSummary,
        timing: dict[str, Any] | None = None,
        tokens: dict[str, Any] | None = None,
        interrupted_phase: str | None = None,
    ) -> None:
        failed_path = self.layout.failed_dir / f"{job.job_id}.json"
        if self.on_stage is not None:
            self.on_stage("before_publish", job)

        record: dict[str, Any] = {
            "job_id": job.job_id,
            "input_digest": job.input_digest,
            "run_id": self.run_id,
            "attempt": attempt,
            "model_repo": self.manifest.repo_id,
            "model_revision": self.manifest.revision,
            "model_quant": self.manifest.quant_name,
            "llama_build_id": self.llama_build_id,
            "serving_profile": self.profile.to_dict(),
            "status": "failed",
            "output": None,  # Never publish partial success or partial tool calls
            "error": {
                "code": error_code,
                "message": error_message,
                "interrupted_phase": interrupted_phase,
            },
            "effective_request_settings": {
                **sampling.to_dict(),
                "max_tokens": job.max_tokens,
                "stream": True,
                "tools_count": len(job.tools) if job.tools else 0,
            },
            "timing": {
                "started_at_utc": started_at,
                "finished_at_utc": utc_now_iso(),
                **(timing or {}),
            },
            "tokens": tokens or {},
            "finish_reason": None,
            "truncation_phase": None,
            "metadata": redact_secrets(job.metadata),
        }

        pub = self.writer.write_json_verified(
            failed_path,
            record,
            deadline_monotonic=self.budget.total_deadline_monotonic,
        )
        if not pub.confirmed:
            summary.unconfirmed_publications.append(
                {"job_id": job.job_id, "target": str(failed_path), **pub.to_dict()}
            )
            return

        summary.failed_job_ids.append(job.job_id)

        if self.on_stage is not None:
            self.on_stage("after_publish_before_archive", job)

        arch = self.writer.archive_file_verified(job.source_path, self.layout.archive_dir)
        summary.job_outcomes.append(
            {
                "job_id": job.job_id,
                "action": "failed",
                "error_code": error_code,
                "publication_status": pub.status,
                "archive_status": arch.status,
            }
        )
