"""V2 Checkpointed Review Orchestrator — independent of any warm Colab session.

Controller owns the plan, supplied evidence snapshot, provider token/turn/time budget,
strict structured-findings validation (model replies are untrusted data), and durable
step checkpoints so disconnects or restarts resume cleanly from the last committed step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable

from ablitcolab.client import CancellationToken, CompletionResult, LlamaServerClient
from ablitcolab.deadline import utc_now_iso
from ablitcolab.manifest import DEFAULT_BATCH_REASONING_EFFORT, SamplingConfig
from ablitcolab.storage import DurableWriter


_VALID_SEVERITIES = ("critical", "high", "medium", "low", "info")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class SnapshotFile:
    rel_path: str
    sha256: str
    line_count: int
    content: str

    def numbered_excerpt(self, start_line: int = 1, end_line: int | None = None) -> str:
        lines = self.content.splitlines()
        s = max(1, start_line)
        e = min(len(lines), end_line if end_line is not None else len(lines))
        return "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1))

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "sha256": self.sha256,
            "line_count": self.line_count,
        }


@dataclass
class SourceSnapshot:
    root_dir: str
    files: dict[str, SnapshotFile]
    test_results_text: str | None = None
    test_results_sha256: str | None = None

    @classmethod
    def from_paths(
        cls,
        *,
        source_paths: list[str | Path],
        root_dir: str | Path | None = None,
        test_results_path: str | Path | None = None,
        max_file_bytes: int = 256_000,
    ) -> "SourceSnapshot":
        resolved_root = Path(root_dir).resolve() if root_dir is not None else None
        files: dict[str, SnapshotFile] = {}
        expanded: list[Path] = []
        for p in source_paths:
            path = Path(p).resolve()
            if path.is_dir():
                for child in sorted(path.rglob("*")):
                    if child.is_file() and ".git" not in child.parts and "__pycache__" not in child.parts:
                        expanded.append(child)
            elif path.is_file():
                expanded.append(path)

        if resolved_root is None and expanded:
            resolved_root = expanded[0].parent

        for fpath in sorted(set(expanded)):
            raw = fpath.read_bytes()
            if len(raw) > max_file_bytes:
                raw = raw[:max_file_bytes]
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            try:
                rel = str(fpath.relative_to(resolved_root)) if resolved_root is not None else fpath.name
            except ValueError:
                rel = fpath.name
            rel = rel.replace("\\", "/")
            files[rel] = SnapshotFile(
                rel_path=rel,
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                line_count=max(1, len(text.splitlines())),
                content=text,
            )

        test_text: str | None = None
        test_sha: str | None = None
        if test_results_path is not None and Path(test_results_path).exists():
            test_text = Path(test_results_path).read_text(encoding="utf-8", errors="replace")
            test_sha = hashlib.sha256(test_text.encode("utf-8")).hexdigest()

        return cls(
            root_dir=str(resolved_root or ""),
            files=files,
            test_results_text=test_text,
            test_results_sha256=test_sha,
        )

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "root_dir": self.root_dir,
            "files": {k: v.to_meta_dict() for k, v in self.files.items()},
            "test_results_sha256": self.test_results_sha256,
        }


@dataclass(frozen=True)
class ValidatedFinding:
    file: str
    line_start: int
    line_end: int
    severity: str
    category: str
    title: str
    detail: str
    evidence_quote: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OrchestratorBudget:
    max_turns: int = 32
    max_wall_seconds: float = 1800.0
    max_total_tokens: int = 500_000
    max_step_retries: int = 2
    started_monotonic: float = field(default_factory=time.monotonic)
    turns_used: int = 0
    tokens_used: int = 0

    def remaining_seconds(self) -> float:
        return max(0.0, self.max_wall_seconds - (time.monotonic() - self.started_monotonic))

    def check_exhausted(self) -> str | None:
        if self.turns_used >= self.max_turns:
            return "turn_limit_exceeded"
        if self.remaining_seconds() <= 0:
            return "time_limit_exceeded"
        if self.tokens_used >= self.max_total_tokens:
            return "provider_budget_exceeded"
        return None


def parse_and_validate_findings(
    raw_content: str,
    *,
    snapshot: SourceSnapshot,
    expected_file: str | None = None,
) -> tuple[bool, list[ValidatedFinding], str | None]:
    """Parse untrusted model JSON output and strictly validate every file & line citation."""
    text = raw_content.strip()
    m = _JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, [], f"Invalid JSON from worker: {exc}"

    if isinstance(parsed, dict) and isinstance(parsed.get("findings"), list):
        raw_list = parsed["findings"]
    elif isinstance(parsed, list):
        raw_list = parsed
    else:
        return False, [], "Worker output must be a JSON object with a 'findings' list or a JSON list"

    validated: list[ValidatedFinding] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            return False, [], f"Finding #{idx} is not an object"
        fpath = str(item.get("file") or expected_file or "").strip().replace("\\", "/")
        if fpath not in snapshot.files:
            return False, [], f"Finding #{idx} cites unknown file {fpath!r} not in snapshot"
        snap_file = snapshot.files[fpath]
        try:
            ls = int(item.get("line_start", 1))
            le = int(item.get("line_end", ls))
        except (TypeError, ValueError):
            return False, [], f"Finding #{idx} has non-integer line bounds"
        if ls < 1 or le < ls or le > snap_file.line_count:
            return (
                False,
                [],
                f"Finding #{idx} cites out-of-range lines {ls}-{le} for {fpath} (1..{snap_file.line_count})",
            )
        sev = str(item.get("severity") or "medium").strip().lower()
        if sev not in _VALID_SEVERITIES:
            return False, [], f"Finding #{idx} has invalid severity {sev!r}"
        title = str(item.get("title") or "").strip()
        detail = str(item.get("detail") or "").strip()
        if not title or not detail:
            return False, [], f"Finding #{idx} missing required 'title' or 'detail'"
        validated.append(
            ValidatedFinding(
                file=fpath,
                line_start=ls,
                line_end=le,
                severity=sev,
                category=str(item.get("category") or "general").strip(),
                title=title,
                detail=detail,
                evidence_quote=str(item.get("evidence_quote") or "").strip(),
            )
        )
    return True, validated, None


WorkerCallable = Callable[[list[dict[str, Any]], int, str], CompletionResult]


def make_http_worker(
    client: LlamaServerClient,
    *,
    model: str = "default",
    cancel_token: CancellationToken | None = None,
) -> WorkerCallable:
    """Wrap a LlamaServerClient (direct, Gateway, or replica router) as a bounded orchestrator worker."""

    def _call(messages: list[dict[str, Any]], max_tokens: int, effort: str) -> CompletionResult:
        return client.stream_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            sampling=SamplingConfig.thinking_defaults(reasoning_effort=effort),
            model=model,
            timeout_seconds=180.0,
            cancel_token=cancel_token,
        )

    return _call


class ReviewOrchestrator:
    """Checkpointed V2 review orchestrator: snapshot -> per-file worker analysis -> validation -> cited report."""

    def __init__(
        self,
        *,
        workflow_id: str,
        checkpoint_dir: str | Path,
        worker: WorkerCallable,
        budget: OrchestratorBudget | None = None,
        reasoning_effort: str = DEFAULT_BATCH_REASONING_EFFORT,
        cancel_token: CancellationToken | None = None,
        writer: DurableWriter | None = None,
    ) -> None:
        self.workflow_id = workflow_id
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.checkpoint_dir / "orchestrator_state.json"
        self.report_path = self.checkpoint_dir / "review_report.md"
        self.worker = worker
        self.budget = budget or OrchestratorBudget()
        self.reasoning_effort = reasoning_effort
        self.cancel_token = cancel_token or CancellationToken()
        self.writer = writer or DurableWriter(verify_retries=2, verify_backoff_seconds=0.05)

    def _load_or_init_state(self, snapshot: SourceSnapshot) -> dict[str, Any]:
        if self.state_path.exists():
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("workflow_id") == self.workflow_id:
                return data
        return {
            "workflow_id": self.workflow_id,
            "status": "in_progress",
            "started_at_utc": utc_now_iso(),
            "updated_at_utc": utc_now_iso(),
            "snapshot": snapshot.to_meta_dict(),
            "completed_steps": {},
            "failed_steps": {},
            "findings": [],
            "turns_used": 0,
            "tokens_used": 0,
            "report_path": None,
        }

    def _commit_state(self, state: dict[str, Any]) -> None:
        state["updated_at_utc"] = utc_now_iso()
        state["turns_used"] = self.budget.turns_used
        state["tokens_used"] = self.budget.tokens_used
        self.writer.write_json_verified(self.state_path, state)

    def run(self, snapshot: SourceSnapshot) -> dict[str, Any]:
        """Run or resume the checkpointed review workflow over `snapshot`."""
        state = self._load_or_init_state(snapshot)
        self.budget.turns_used = int(state.get("turns_used") or 0)
        self.budget.tokens_used = int(state.get("tokens_used") or 0)
        self._commit_state(state)

        # Step 1..N: Bounded read-only review per supplied source file
        for rel_path in sorted(snapshot.files.keys()):
            step_key = f"review:{rel_path}"
            if step_key in state["completed_steps"]:
                continue

            if self.cancel_token.is_cancelled():
                state["status"] = "cancelled"
                self._commit_state(state)
                return state

            exhausted = self.budget.check_exhausted()
            if exhausted is not None:
                state["status"] = exhausted
                self._commit_state(state)
                return state

            snap_file = snapshot.files[rel_path]
            test_ctx = (
                f"\n\nSupplied test results:\n{snapshot.test_results_text[:4000]}"
                if snapshot.test_results_text
                else ""
            )
            base_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a read-only code review worker. Return ONLY a valid JSON object "
                        'of the form {"findings": [{"file": "...", "line_start": 1, "line_end": 1, '
                        '"severity": "critical|high|medium|low|info", "category": "...", '
                        '"title": "...", "detail": "...", "evidence_quote": "..."}]}. '
                        "Every cited file and line range MUST exist verbatim in the supplied snippet."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Review file `{rel_path}` (lines 1..{snap_file.line_count}):\n\n"
                        f"{snap_file.numbered_excerpt()}{test_ctx}"
                    ),
                },
            ]

            validated_findings: list[ValidatedFinding] | None = None
            last_err: str | None = None
            messages = list(base_messages)
            for attempt in range(1, self.budget.max_step_retries + 2):
                if self.cancel_token.is_cancelled():
                    state["status"] = "cancelled"
                    self._commit_state(state)
                    return state
                exhausted = self.budget.check_exhausted()
                if exhausted is not None:
                    state["status"] = exhausted
                    self._commit_state(state)
                    return state

                res = self.worker(messages, 1536, self.reasoning_effort)
                self.budget.turns_used += 1
                self.budget.tokens_used += int(res.total_tokens or ((res.prompt_tokens or 0) + (res.completion_tokens or 0)))

                if res.status != "completed":
                    last_err = f"worker status={res.status}: {res.error}"
                    continue

                ok, findings, err = parse_and_validate_findings(
                    res.content,
                    snapshot=snapshot,
                    expected_file=rel_path,
                )
                if ok:
                    validated_findings = findings
                    break
                last_err = err
                messages = list(base_messages) + [
                    {"role": "assistant", "content": res.content},
                    {
                        "role": "user",
                        "content": (
                            f"Validation rejected your response: {err}. "
                            f"Return ONLY valid JSON with valid file={rel_path!r} and line numbers within 1..{snap_file.line_count}."
                        ),
                    },
                ]

            if validated_findings is None:
                state["failed_steps"][step_key] = {
                    "error": last_err or "validation_failed",
                    "failed_at_utc": utc_now_iso(),
                }
                self._commit_state(state)
                continue

            finding_dicts = [f.to_dict() for f in validated_findings]
            state["findings"].extend(finding_dicts)
            state["completed_steps"][step_key] = {
                "file": rel_path,
                "sha256": snap_file.sha256,
                "finding_count": len(finding_dicts),
                "committed_at_utc": utc_now_iso(),
            }
            self._commit_state(state)

        # Final synthesis step: produce durable Markdown report citing exact file:line locations
        if "synthesize:report" not in state["completed_steps"]:
            md = self._render_markdown_report(state, snapshot)
            pub = self.writer.write_text_verified(self.report_path, md)
            state["report_path"] = str(self.report_path)
            state["completed_steps"]["synthesize:report"] = {
                "report_path": str(self.report_path),
                "publication": pub.status,
                "committed_at_utc": utc_now_iso(),
            }

        state["status"] = "completed_with_failures" if state["failed_steps"] else "completed"
        self._commit_state(state)
        return state

    @staticmethod
    def _render_markdown_report(state: dict[str, Any], snapshot: SourceSnapshot) -> str:
        findings = state.get("findings") or []
        lines = [
            f"# Code Review Report — `{state['workflow_id']}`",
            "",
            f"- **Generated (UTC):** {utc_now_iso()}",
            f"- **Files reviewed:** {len(snapshot.files)}",
            f"- **Validated findings:** {len(findings)}",
            f"- **Failed steps:** {len(state.get('failed_steps') or {})}",
            f"- **Test results supplied:** {'yes' if snapshot.test_results_text else 'no'}",
            "",
            "## Findings",
            "",
        ]
        if not findings:
            lines.append("No issues flagged across the supplied snapshot.")
        else:
            for idx, f in enumerate(findings, 1):
                loc = f"`{f['file']}:{f['line_start']}-{f['line_end']}`"
                lines.extend(
                    [
                        f"### {idx}. [{f['severity'].upper()}] {f['title']} ({loc})",
                        f"- **Category:** {f['category']}",
                        f"- **Detail:** {f['detail']}",
                    ]
                )
                if f.get("evidence_quote"):
                    lines.append(f"- **Evidence:** `{f['evidence_quote']}`")
                lines.append("")

        if snapshot.test_results_text:
            lines.extend(
                [
                    "## Supplied Test Evidence Excerpt",
                    "",
                    "```text",
                    snapshot.test_results_text[:2000].rstrip(),
                    "```",
                    "",
                ]
            )
        return "\n".join(lines) + "\n"


__all__ = [
    "OrchestratorBudget",
    "ReviewOrchestrator",
    "SnapshotFile",
    "SourceSnapshot",
    "ValidatedFinding",
    "make_http_worker",
    "parse_and_validate_findings",
]
