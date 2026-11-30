"""V1 Interactive session manager with durable transcripts, Markdown export, replay recovery, and idle timeout."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from ablitcolab.client import CancellationToken, CompletionResult, ContextOverflowError
from ablitcolab.deadline import RuntimeBudget, utc_now_iso
from ablitcolab.manifest import (
    DEFAULT_BATCH_REASONING_EFFORT,
    DEFAULT_RESERVED_OUTPUT_TOKENS,
    ModelManifest,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.metrics import redact_secrets, redact_text
from ablitcolab.server import LlamaServerManager
from ablitcolab.storage import DurableWriter, PublishVerification, StorageLayout


DEFAULT_IDLE_TIMEOUT_SECONDS: float = 20.0 * 60.0  # 20 minutes while waiting for human input


@dataclass
class SessionTurn:
    turn_id: int
    timestamp_utc: str
    user_message: str
    assistant_content: str
    assistant_reasoning: str
    tool_calls: list[dict[str, Any]]
    status: str  # "completed" | "incomplete" | "error"
    excluded_from_replay: bool
    effective_request_settings: dict[str, Any]
    timing: dict[str, Any]
    tokens: dict[str, Any]
    finish_reason: str | None = None
    truncation_phase: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return redact_secrets(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionTurn":
        return cls(
            turn_id=int(data["turn_id"]),
            timestamp_utc=str(data.get("timestamp_utc", "")),
            user_message=str(data.get("user_message", "")),
            assistant_content=str(data.get("assistant_content", "")),
            assistant_reasoning=str(data.get("assistant_reasoning", "")),
            tool_calls=list(data.get("tool_calls") or []),
            status=str(data.get("status", "incomplete")),
            excluded_from_replay=bool(data.get("excluded_from_replay", True)),
            effective_request_settings=dict(data.get("effective_request_settings") or {}),
            timing=dict(data.get("timing") or {}),
            tokens=dict(data.get("tokens") or {}),
            finish_reason=data.get("finish_reason"),
            truncation_phase=data.get("truncation_phase"),
            error=data.get("error"),
        )


@dataclass
class SessionMetadata:
    session_id: str
    created_at_utc: str
    updated_at_utc: str
    model_repo: str
    model_revision: str
    llama_build_id: str
    serving_profile: dict[str, Any]
    system_prompt: str | None
    sampling: dict[str, Any]
    max_tokens: int
    turn_count: int = 0
    completed_turn_count: int = 0
    status: str = "active"  # "active" | "saved" | "reset" | "exited" | "idle_timeout" | "deadline_exceeded"

    def to_dict(self) -> dict[str, Any]:
        return redact_secrets(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionMetadata":
        return cls(
            session_id=str(data["session_id"]),
            created_at_utc=str(data.get("created_at_utc", "")),
            updated_at_utc=str(data.get("updated_at_utc", "")),
            model_repo=str(data.get("model_repo", "")),
            model_revision=str(data.get("model_revision", "")),
            llama_build_id=str(data.get("llama_build_id", "")),
            serving_profile=dict(data.get("serving_profile") or {}),
            system_prompt=data.get("system_prompt"),
            sampling=dict(data.get("sampling") or {}),
            max_tokens=int(data.get("max_tokens") or DEFAULT_RESERVED_OUTPUT_TOKENS),
            turn_count=int(data.get("turn_count") or 0),
            completed_turn_count=int(data.get("completed_turn_count") or 0),
            status=str(data.get("status") or "active"),
        )


def new_session_id(prefix: str = "sess") -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}"


def export_session_markdown(meta: SessionMetadata, turns: list[SessionTurn]) -> str:
    """Render structured session transcript as a human-readable Markdown export."""
    lines = [
        f"# Session `{meta.session_id}`",
        "",
        f"- **Created (UTC):** {meta.created_at_utc}",
        f"- **Updated (UTC):** {meta.updated_at_utc}",
        f"- **Model:** `{meta.model_repo}` @ `{meta.model_revision}`",
        f"- **llama.cpp build:** `{meta.llama_build_id}`",
        f"- **Status:** `{meta.status}`",
        f"- **Sampling defaults:** `{json.dumps(meta.sampling, sort_keys=True)}`",
        "",
    ]
    if meta.system_prompt:
        lines.extend(["## System Prompt", "", redact_text(meta.system_prompt), ""])

    for turn in turns:
        tag = "" if turn.status == "completed" else f" [{turn.status.upper()} — excluded from replay]"
        lines.append(f"## Turn {turn.turn_id}{tag}")
        lines.append("")
        lines.append(f"*{turn.timestamp_utc}*")
        lines.append("")
        lines.append("### User")
        lines.append("")
        lines.append(redact_text(turn.user_message))
        lines.append("")
        if turn.assistant_reasoning:
            lines.append("<details><summary>Reasoning</summary>")
            lines.append("")
            lines.append(redact_text(turn.assistant_reasoning))
            lines.append("")
            lines.append("</details>")
            lines.append("")
        lines.append("### Assistant")
        lines.append("")
        if turn.assistant_content:
            lines.append(redact_text(turn.assistant_content))
        elif turn.error:
            lines.append(f"*Error: {redact_text(turn.error)}*")
        else:
            lines.append("*(no assistant content)*")
        lines.append("")
        if turn.tool_calls:
            lines.append("```json")
            lines.append(json.dumps(redact_secrets(turn.tool_calls), indent=2))
            lines.append("```")
            lines.append("")
        eff = turn.effective_request_settings
        lines.append(
            f"> finish_reason=`{turn.finish_reason}` | truncation_phase=`{turn.truncation_phase}` | "
            f"enable_thinking=`{eff.get('enable_thinking')}` | reasoning_effort=`{eff.get('reasoning_effort')}`"
        )
        lines.append("")
    return "\n".join(lines)


class InteractiveSession:
    """Manages a single V1 interactive conversation with send/cancel/reset/save/exit semantics.

    - Saves structured transcript (`session.json` + `turns.jsonl` + `transcript.md`) after each turn.
    - Interrupted turns are marked `status='incomplete'` and `excluded_from_replay=True`.
    - Idle threshold (default 20 min) applies ONLY while waiting for human input, never during active generation.
    """

    def __init__(
        self,
        *,
        layout: StorageLayout,
        writer: DurableWriter,
        server: LlamaServerManager,
        manifest: ModelManifest,
        llama_build_id: str,
        profile: ServingProfile,
        budget: RuntimeBudget,
        session_id: str | None = None,
        system_prompt: str | None = None,
        sampling: SamplingConfig | None = None,
        max_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS,
        per_turn_timeout_seconds: float = 600.0,
        idle_timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
        slot_grace_seconds: float = 10.0,
    ) -> None:
        self.layout = layout
        self.writer = writer
        self.server = server
        self.manifest = manifest
        self.llama_build_id = llama_build_id
        self.profile = profile
        self.budget = budget
        self.per_turn_timeout_seconds = per_turn_timeout_seconds
        self.idle_timeout_seconds = idle_timeout_seconds
        self.slot_grace_seconds = slot_grace_seconds

        self._lock = threading.Lock()
        self._active_cancel: CancellationToken | None = None
        self._generating: bool = False
        self._exited: bool = False
        self._last_human_activity_monotonic: float = time.monotonic()

        self.sampling = sampling or SamplingConfig.thinking_defaults(
            reasoning_effort=DEFAULT_BATCH_REASONING_EFFORT
        )
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.turns: list[SessionTurn] = []

        now = utc_now_iso()
        sid = session_id or new_session_id()
        self.metadata = SessionMetadata(
            session_id=sid,
            created_at_utc=now,
            updated_at_utc=now,
            model_repo=manifest.repo_id,
            model_revision=manifest.revision,
            llama_build_id=llama_build_id,
            serving_profile=profile.to_dict(),
            system_prompt=redact_text(system_prompt) if system_prompt else None,
            sampling=self.sampling.to_dict(),
            max_tokens=max_tokens,
        )

    @property
    def session_id(self) -> str:
        return self.metadata.session_id

    @property
    def session_dir(self) -> Path:
        return self.layout.session_dir(self.session_id)

    @property
    def is_generating(self) -> bool:
        with self._lock:
            return self._generating

    @property
    def is_exited(self) -> bool:
        with self._lock:
            return self._exited

    def idle_seconds(self) -> float:
        """Seconds spent waiting for human input; returns 0.0 while a generation is active."""
        with self._lock:
            if self._generating:
                return 0.0
            return max(0.0, time.monotonic() - self._last_human_activity_monotonic)

    def is_idle_expired(self) -> bool:
        """Idle timeout applies ONLY while waiting for human input (never during generation)."""
        with self._lock:
            if self._generating:
                return False
            return (time.monotonic() - self._last_human_activity_monotonic) >= self.idle_timeout_seconds

    def touch_human_activity(self) -> None:
        with self._lock:
            self._last_human_activity_monotonic = time.monotonic()

    @classmethod
    def list_sessions(cls, layout: StorageLayout) -> list[str]:
        if not layout.sessions_dir.exists():
            return []
        return sorted(
            p.name
            for p in layout.sessions_dir.iterdir()
            if p.is_dir() and (p / "session.json").exists()
        )

    @classmethod
    def resume(
        cls,
        *,
        session_id: str,
        layout: StorageLayout,
        writer: DurableWriter,
        server: LlamaServerManager,
        manifest: ModelManifest,
        llama_build_id: str,
        profile: ServingProfile,
        budget: RuntimeBudget,
        per_turn_timeout_seconds: float = 600.0,
        idle_timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
        slot_grace_seconds: float = 10.0,
    ) -> "InteractiveSession":
        """Reconstruct a conversation and its sampling/thinking settings from a saved session transcript."""
        sdir = layout.sessions_dir / session_id
        meta_path = sdir / "session.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Saved session metadata not found: {meta_path}")
        meta = SessionMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))

        sampling = SamplingConfig(**meta.sampling) if meta.sampling else SamplingConfig.thinking_defaults()
        session = cls(
            layout=layout,
            writer=writer,
            server=server,
            manifest=manifest,
            llama_build_id=llama_build_id,
            profile=profile,
            budget=budget,
            session_id=meta.session_id,
            system_prompt=meta.system_prompt,
            sampling=sampling,
            max_tokens=meta.max_tokens,
            per_turn_timeout_seconds=per_turn_timeout_seconds,
            idle_timeout_seconds=idle_timeout_seconds,
            slot_grace_seconds=slot_grace_seconds,
        )
        session.metadata = meta
        session.metadata.llama_build_id = llama_build_id
        session.metadata.serving_profile = profile.to_dict()
        session.metadata.status = "active"

        turns_path = sdir / "turns.jsonl"
        loaded_turns: list[SessionTurn] = []
        if turns_path.exists():
            for raw_line in turns_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                loaded_turns.append(SessionTurn.from_dict(json.loads(line)))
        session.turns = loaded_turns
        session.metadata.turn_count = len(loaded_turns)
        session.metadata.completed_turn_count = sum(
            1 for t in loaded_turns if t.status == "completed" and not t.excluded_from_replay
        )
        session.touch_human_activity()
        return session

    def build_replay_messages(self, *, include_incomplete: bool = False) -> list[dict[str, Any]]:
        """Build OpenAI chat messages from saved turns, excluding incomplete turns by default."""
        msgs: list[dict[str, Any]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        for turn in self.turns:
            if not include_incomplete and (turn.excluded_from_replay or turn.status != "completed"):
                continue
            msgs.append({"role": "user", "content": turn.user_message})
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": turn.assistant_content,
            }
            if turn.assistant_reasoning and self.sampling.preserve_thinking:
                assistant_msg["reasoning_content"] = turn.assistant_reasoning
            if turn.tool_calls:
                assistant_msg["tool_calls"] = turn.tool_calls
            msgs.append(assistant_msg)
        return msgs

    def update_settings(
        self,
        *,
        sampling: SamplingConfig | None = None,
        max_tokens: int | None = None,
    ) -> None:
        if sampling is not None:
            self.sampling = sampling
            self.metadata.sampling = sampling.to_dict()
        if max_tokens is not None:
            if max_tokens <= 0:
                raise ValueError("max_tokens must be positive")
            self.max_tokens = max_tokens
            self.metadata.max_tokens = max_tokens
        self.touch_human_activity()

    def send(
        self,
        user_message: str,
        *,
        sampling_override: SamplingConfig | None = None,
        max_tokens_override: int | None = None,
        timeout_override: float | None = None,
        on_delta: Callable[[str, str], None] | None = None,
    ) -> SessionTurn:
        """Send a user turn using streaming completion, persist structured record, and handle cancellation."""
        if self.is_exited:
            raise RuntimeError("Session has already exited")
        if self.budget.work_deadline_expired():
            self.metadata.status = "deadline_exceeded"
            self.save()
            raise RuntimeError("Runtime work deadline has expired")

        clean_user = redact_text(user_message)
        eff_sampling = sampling_override or self.sampling
        eff_max_tokens = max_tokens_override or self.max_tokens
        req_timeout = timeout_override or self.per_turn_timeout_seconds
        bounded_timeout = self.budget.bound_work_timeout(req_timeout)
        if bounded_timeout <= 0.0:
            self.metadata.status = "deadline_exceeded"
            self.save()
            raise RuntimeError("No remaining work budget for new turn")

        messages = self.build_replay_messages(include_incomplete=False)
        messages.append({"role": "user", "content": clean_user})

        cancel_tok = CancellationToken()
        with self._lock:
            if self._generating:
                raise RuntimeError("A generation is already in progress on this single-slot session")
            self._generating = True
            self._active_cancel = cancel_tok

        turn_id = len(self.turns) + 1
        ts = utc_now_iso()
        comp: CompletionResult | None = None
        err_msg: str | None = None

        try:
            comp = self.server.client.stream_chat_completion(
                messages=messages,
                max_tokens=eff_max_tokens,
                sampling=eff_sampling,
                timeout_seconds=bounded_timeout,
                cancel_token=cancel_tok,
                on_delta=on_delta,
                slot_n_ctx=self.profile.ctx_size,
                validate_prompt_fit=True,
            )
        except ContextOverflowError as exc:
            err_msg = str(exc)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._generating = False
                self._active_cancel = None
                self._last_human_activity_monotonic = time.monotonic()

        if err_msg is not None or comp is None:
            turn = SessionTurn(
                turn_id=turn_id,
                timestamp_utc=ts,
                user_message=clean_user,
                assistant_content="",
                assistant_reasoning="",
                tool_calls=[],
                status="error",
                excluded_from_replay=True,
                effective_request_settings={
                    **eff_sampling.to_dict(),
                    "max_tokens": eff_max_tokens,
                    "stream": True,
                },
                timing={},
                tokens={},
                error=redact_text(err_msg or "unknown session error"),
            )
        elif comp.status == "completed":
            turn = SessionTurn(
                turn_id=turn_id,
                timestamp_utc=ts,
                user_message=clean_user,
                assistant_content=redact_text(comp.content),
                assistant_reasoning=redact_text(comp.reasoning_content),
                tool_calls=redact_secrets([tc.to_openai_dict() for tc in comp.tool_calls]),
                status="completed",
                excluded_from_replay=False,
                effective_request_settings=comp.effective_request_settings,
                timing=comp.to_timing_dict(),
                tokens=comp.to_tokens_dict(),
                finish_reason=comp.finish_reason,
                truncation_phase=comp.truncation_phase,
            )
        else:
            # Cancelled or deadline exceeded: verify slot release (restart server only if release fails)
            recovery = self.server.ensure_slot_released_or_restart(
                grace_seconds=self.slot_grace_seconds,
                budget=self.budget,
                allow_restart=True,
            )
            turn = SessionTurn(
                turn_id=turn_id,
                timestamp_utc=ts,
                user_message=clean_user,
                assistant_content=redact_text(comp.content),
                assistant_reasoning=redact_text(comp.reasoning_content),
                tool_calls=[],  # Never persist partial tool calls from an interrupted generation
                status="incomplete",
                excluded_from_replay=True,
                effective_request_settings=comp.effective_request_settings,
                timing={**comp.to_timing_dict(), "slot_recovery": recovery.to_dict()},
                tokens=comp.to_tokens_dict(),
                finish_reason=None,
                truncation_phase=None,
                error=redact_text(comp.error or comp.status),
            )

        self.turns.append(turn)
        self.metadata.turn_count = len(self.turns)
        self.metadata.completed_turn_count = sum(
            1 for t in self.turns if t.status == "completed" and not t.excluded_from_replay
        )
        self.metadata.updated_at_utc = utc_now_iso()
        self.metadata.sampling = eff_sampling.to_dict()
        self.metadata.max_tokens = eff_max_tokens

        # Save structured transcript after EVERY turn (completed or incomplete)
        self.save(export_markdown=True)
        return turn

    def cancel(self, reason: str = "user_cancelled") -> bool:
        """Cancel an active generation immediately, closing the HTTP stream even during prefill."""
        self.touch_human_activity()
        with self._lock:
            tok = self._active_cancel
        if tok is not None:
            tok.cancel(reason=reason)
            return True
        return False

    def save(self, *, export_markdown: bool = True) -> dict[str, PublishVerification]:
        """Persist structured session.json, turns.jsonl, and optional Markdown export."""
        self.touch_human_activity()
        sdir = self.session_dir
        results: dict[str, PublishVerification] = {}

        turns_text = "\n".join(
            json.dumps(t.to_dict(), sort_keys=True, ensure_ascii=False) for t in self.turns
        )
        if turns_text:
            turns_text += "\n"
        results["turns"] = self.writer.write_text_verified(
            sdir / "turns.jsonl",
            turns_text,
            redact=False,
            deadline_monotonic=self.budget.total_deadline_monotonic,
        )
        results["metadata"] = self.writer.write_json_verified(
            sdir / "session.json",
            self.metadata.to_dict(),
            redact=True,
            deadline_monotonic=self.budget.total_deadline_monotonic,
        )
        if export_markdown:
            md = export_session_markdown(self.metadata, self.turns)
            results["markdown"] = self.writer.write_text_verified(
                sdir / "transcript.md",
                md,
                redact=False,
                deadline_monotonic=self.budget.total_deadline_monotonic,
            )
        return results

    def reset(self, *, system_prompt: str | None = None) -> str:
        """Save current session cleanly, then start a brand-new session ID."""
        if self.is_generating:
            self.cancel("session_reset")
        self.metadata.status = "reset"
        self.metadata.updated_at_utc = utc_now_iso()
        self.save(export_markdown=True)

        now = utc_now_iso()
        new_id = new_session_id()
        eff_system = system_prompt if system_prompt is not None else self.system_prompt
        self.system_prompt = eff_system
        self.turns = []
        self.metadata = SessionMetadata(
            session_id=new_id,
            created_at_utc=now,
            updated_at_utc=now,
            model_repo=self.manifest.repo_id,
            model_revision=self.manifest.revision,
            llama_build_id=self.llama_build_id,
            serving_profile=self.profile.to_dict(),
            system_prompt=redact_text(eff_system) if eff_system else None,
            sampling=self.sampling.to_dict(),
            max_tokens=self.max_tokens,
            status="active",
        )
        self.save(export_markdown=True)
        return new_id

    def exit(self, *, reason: str = "exited") -> dict[str, PublishVerification]:
        """Cancel any in-flight generation, mark session exited, and flush structured transcript + Markdown."""
        if self.is_generating:
            self.cancel(reason)
        with self._lock:
            self._exited = True
        self.metadata.status = reason
        self.metadata.updated_at_utc = utc_now_iso()
        return self.save(export_markdown=True)
