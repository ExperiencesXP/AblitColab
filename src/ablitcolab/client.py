"""Streaming OpenAI-compatible client with immediate socket abort, SSE assembly, and token counting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import http.client
import json
import socket
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

from ablitcolab.manifest import SamplingConfig


class ContextOverflowError(ValueError):
    """Raised when rendered prompt + reserved output tokens exceed the active slot context."""


class CancellationToken:
    """Thread-safe cancellation primitive that immediately aborts any bound HTTP socket."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []
        self._reason: str | None = None

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def register_abort(self, callback: Callable[[], None]) -> None:
        call_now = False
        with self._lock:
            if self._event.is_set():
                call_now = True
            else:
                self._callbacks.append(callback)
        if call_now:
            try:
                callback()
            except Exception:
                pass

    def unregister_abort(self, callback: Callable[[], None]) -> None:
        with self._lock:
            try:
                self._callbacks.remove(callback)
            except ValueError:
                pass

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            if not self._event.is_set():
                self._reason = reason
                self._event.set()
            callbacks = list(self._callbacks)
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass


@dataclass
class AssembledToolCall:
    index: int
    id: str
    type: str
    name: str
    arguments: str

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }

    def arguments_valid_json(self) -> tuple[bool, Any]:
        if not self.arguments.strip():
            return False, None
        try:
            parsed = json.loads(self.arguments)
            return isinstance(parsed, dict), parsed
        except json.JSONDecodeError:
            return False, None


def classify_truncation_phase(
    *,
    finish_reason: str | None,
    content: str,
    reasoning_content: str,
    tool_calls: list[AssembledToolCall],
    saw_any_delta: bool,
) -> str | None:
    """Distinguish finish_reason='length' phases per V1 batch delivery contract.

    Returns one of:
      - None (when finish_reason != 'length')
      - 'incomplete_tool_call'
      - 'truncated_answer'
      - 'exhausted_thinking_budget'
      - 'unknown'
    """
    if finish_reason != "length":
        return None
    if not saw_any_delta:
        return "unknown"
    if tool_calls:
        return "incomplete_tool_call"
    if content:
        return "truncated_answer"
    if reasoning_content:
        return "exhausted_thinking_budget"
    return "unknown"


@dataclass
class CompletionResult:
    status: str  # "completed" | "cancelled" | "deadline_exceeded" | "error"
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[AssembledToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    truncation_phase: str | None = None
    model: str | None = None
    system_fingerprint: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cache_n: int | None = None
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    prompt_per_second: float | None = None
    predicted_per_second: float | None = None
    draft_n: int | None = None
    draft_n_accepted: int | None = None
    wall_time_seconds: float = 0.0
    ttft_seconds: float | None = None
    effective_request_settings: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    interrupted_phase: str | None = None  # "prefill" | "decode" | None
    chunks_received: int = 0

    @property
    def accepted_draft_fraction(self) -> float | None:
        if self.draft_n is None or self.draft_n <= 0 or self.draft_n_accepted is None:
            return None
        return round(self.draft_n_accepted / self.draft_n, 4)

    def to_output_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "content": self.content,
            "reasoning_content": self.reasoning_content,
        }
        if self.tool_calls:
            out["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        return out

    def to_timing_dict(self) -> dict[str, Any]:
        return {
            "wall_time_seconds": round(self.wall_time_seconds, 4),
            "ttft_seconds": round(self.ttft_seconds, 4) if self.ttft_seconds is not None else "unavailable",
            "prompt_ms": round(self.prompt_ms, 3) if self.prompt_ms is not None else "unavailable",
            "predicted_ms": round(self.predicted_ms, 3) if self.predicted_ms is not None else "unavailable",
            "prompt_per_second": (
                round(self.prompt_per_second, 3) if self.prompt_per_second is not None else "unavailable"
            ),
            "predicted_per_second": (
                round(self.predicted_per_second, 3)
                if self.predicted_per_second is not None
                else "unavailable"
            ),
        }

    def to_tokens_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens if self.prompt_tokens is not None else "unavailable",
            "completion_tokens": (
                self.completion_tokens if self.completion_tokens is not None else "unavailable"
            ),
            "total_tokens": self.total_tokens if self.total_tokens is not None else "unavailable",
            "cache_n": self.cache_n if self.cache_n is not None else "unavailable",
            "draft_n": self.draft_n if self.draft_n is not None else "unavailable",
            "draft_n_accepted": (
                self.draft_n_accepted if self.draft_n_accepted is not None else "unavailable"
            ),
            "accepted_draft_fraction": (
                self.accepted_draft_fraction
                if self.accepted_draft_fraction is not None
                else "unavailable"
            ),
        }


class _ToolCallAccumulator:
    def __init__(self) -> None:
        self._items: dict[int, AssembledToolCall] = {}

    def apply_delta(self, delta_list: list[dict[str, Any]]) -> None:
        for entry in delta_list:
            idx = int(entry.get("index", 0))
            if idx not in self._items:
                self._items[idx] = AssembledToolCall(
                    index=idx,
                    id=str(entry.get("id") or f"call_{idx}"),
                    type=str(entry.get("type") or "function"),
                    name="",
                    arguments="",
                )
            tc = self._items[idx]
            if entry.get("id"):
                tc.id = str(entry["id"])
            if entry.get("type"):
                tc.type = str(entry["type"])
            fn = entry.get("function")
            if isinstance(fn, dict):
                if fn.get("name"):
                    tc.name += str(fn["name"])
                if fn.get("arguments") is not None:
                    tc.arguments += str(fn["arguments"])

    def finalize(self) -> list[AssembledToolCall]:
        return [self._items[idx] for idx in sorted(self._items)]


def _force_abort_connection(
    conn: http.client.HTTPConnection,
    raw_sock: socket.socket | None = None,
) -> None:
    """Immediately close underlying TCP socket so llama-server sees disconnect mid-prefill or mid-decode."""
    sockets: list[socket.socket] = []
    if raw_sock is not None:
        sockets.append(raw_sock)
    conn_sock = getattr(conn, "sock", None)
    if conn_sock is not None and conn_sock is not raw_sock:
        sockets.append(conn_sock)
    for sock in sockets:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass
    try:
        conn.close()
    except Exception:
        pass


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse scalar Prometheus metric lines into a {metric_name: float_value} dict."""
    parsed: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].split("{", 1)[0]
        try:
            parsed[name] = float(parts[-1])
        except ValueError:
            continue
    return parsed


class LlamaServerClient:
    """HTTP/HTTPS client for llama-server OpenAI-compatible streaming and monitoring endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081",
        *,
        api_key: str | None = None,
    ) -> None:
        raw = base_url.strip().rstrip("/")
        if raw.endswith("/v1"):
            raw = raw[:-3].rstrip("/")
        parsed = urlparse(raw)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Expected http:// or https:// base_url, got {base_url!r}")
        self.base_url = raw
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key.strip() if api_key and api_key.strip() else None

    def _full_path(self, path: str) -> str:
        if not self.base_path:
            return path
        return f"{self.base_path}{path}"

    def _make_connection(self, timeout: float) -> http.client.HTTPConnection:
        eff_timeout = max(0.5, timeout)
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=eff_timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=eff_timeout)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _json_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float = 15.0,
    ) -> tuple[int, Any]:
        conn = self._make_connection(timeout)
        try:
            headers = self._headers({"Accept": "application/json"})
            body_bytes: bytes | None = None
            if payload is not None:
                headers["Content-Type"] = "application/json"
                body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn.request(method, self._full_path(path), body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if not raw:
                return resp.status, {}
            try:
                return resp.status, json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return resp.status, {"raw": raw.decode("utf-8", errors="replace")}
        finally:
            conn.close()

    def health(self, *, timeout: float = 5.0) -> tuple[int, dict[str, Any]]:
        status, data = self._json_request("GET", "/health", timeout=timeout)
        return status, data if isinstance(data, dict) else {"raw": data}

    def props(self, *, timeout: float = 10.0) -> dict[str, Any]:
        status, data = self._json_request("GET", "/props", timeout=timeout)
        if status != 200 or not isinstance(data, dict):
            raise RuntimeError(f"GET /props returned HTTP {status}: {data}")
        return data

    def models(self, *, timeout: float = 10.0) -> dict[str, Any]:
        status, data = self._json_request("GET", "/v1/models", timeout=timeout)
        if status != 200 or not isinstance(data, dict):
            raise RuntimeError(f"GET /v1/models returned HTTP {status}: {data}")
        return data

    def slots(self, *, timeout: float = 5.0) -> list[dict[str, Any]]:
        status, data = self._json_request("GET", "/slots", timeout=timeout)
        if status != 200 or not isinstance(data, list):
            raise RuntimeError(f"GET /slots returned HTTP {status}: {data}")
        return data

    def metrics(self, *, timeout: float = 5.0) -> dict[str, float]:
        """Fetch and parse Prometheus /metrics counters from llama-server."""
        conn = self._make_connection(timeout)
        try:
            conn.request("GET", self._full_path("/metrics"), headers=self._headers({"Accept": "text/plain"}))
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"GET /metrics returned HTTP {resp.status}: {raw[:300]}")
            return parse_prometheus_metrics(raw)
        finally:
            conn.close()

    def apply_template(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        sampling: SamplingConfig | None = None,
        timeout: float = 30.0,
    ) -> str:
        """Render prompt via server's pinned Jinja chat template including tool schemas."""
        cfg = sampling or SamplingConfig.thinking_defaults()
        body: dict[str, Any] = {
            "messages": messages,
            "chat_template_kwargs": cfg.chat_template_kwargs(),
        }
        if cfg.enable_thinking:
            body["reasoning_effort"] = cfg.reasoning_effort
        if tools:
            body["tools"] = tools
        status, data = self._json_request("POST", "/apply-template", body, timeout=timeout)
        if status != 200 or not isinstance(data, dict) or "prompt" not in data:
            raise RuntimeError(f"POST /apply-template failed (HTTP {status}): {data}")
        return str(data["prompt"])

    def tokenize(
        self,
        content: str,
        *,
        add_special: bool = False,
        parse_special: bool = True,
        timeout: float = 30.0,
    ) -> list[int]:
        body = {
            "content": content,
            "add_special": add_special,
            "parse_special": parse_special,
        }
        status, data = self._json_request("POST", "/tokenize", body, timeout=timeout)
        if status != 200 or not isinstance(data, dict) or "tokens" not in data:
            raise RuntimeError(f"POST /tokenize failed (HTTP {status}): {data}")
        return list(data["tokens"])

    def count_prompt_tokens(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        sampling: SamplingConfig | None = None,
        timeout: float = 30.0,
    ) -> int:
        """Count exact rendered prompt tokens including tool schemas and template markers."""
        rendered = self.apply_template(
            messages=messages,
            tools=tools,
            sampling=sampling,
            timeout=timeout,
        )
        tokens = self.tokenize(rendered, add_special=False, parse_special=True, timeout=timeout)
        return len(tokens)

    @staticmethod
    def ensure_context_capacity(
        *,
        prompt_tokens: int,
        max_tokens: int,
        slot_n_ctx: int,
        extra_reserve: int = 0,
    ) -> None:
        needed = prompt_tokens + max_tokens + extra_reserve
        if needed > slot_n_ctx:
            raise ContextOverflowError(
                f"Prompt ({prompt_tokens} tokens) + reserved output ({max_tokens} tokens"
                + (f" + extra reserve {extra_reserve}" if extra_reserve else "")
                + f") = {needed} exceeds active slot capacity {slot_n_ctx}."
            )

    def stream_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        sampling: SamplingConfig | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        model: str = "default",
        timeout_seconds: float = 300.0,
        cancel_token: CancellationToken | None = None,
        on_delta: Callable[[str, str], None] | None = None,
        slot_n_ctx: int | None = None,
        validate_prompt_fit: bool = False,
    ) -> CompletionResult:
        """Execute streaming /v1/chat/completions (stream=True) with immediate socket abort."""
        cfg = sampling or SamplingConfig.thinking_defaults()
        t_start = time.monotonic()
        deadline = t_start + max(0.05, timeout_seconds)

        effective_settings: dict[str, Any] = {
            **cfg.to_dict(),
            "max_tokens": max_tokens,
            "stream": True,
            "tools_count": len(tools) if tools else 0,
        }

        if cancel_token is not None and cancel_token.is_cancelled():
            return CompletionResult(
                status="cancelled",
                wall_time_seconds=0.0,
                effective_request_settings=effective_settings,
                interrupted_phase="prefill",
                error=cancel_token.reason or "cancelled before request",
            )

        if validate_prompt_fit and slot_n_ctx is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return CompletionResult(
                    status="deadline_exceeded",
                    wall_time_seconds=time.monotonic() - t_start,
                    effective_request_settings=effective_settings,
                    interrupted_phase="prefill",
                    error="deadline expired before prompt token count",
                )
            prompt_toks = self.count_prompt_tokens(
                messages=messages,
                tools=tools,
                sampling=cfg,
                timeout=min(30.0, rem),
            )
            self.ensure_context_capacity(
                prompt_tokens=prompt_toks,
                max_tokens=max_tokens,
                slot_n_ctx=slot_n_ctx,
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            **cfg.to_request_fields(),
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = self._make_connection(max(1.0, timeout_seconds + 5.0))

        abort_state: dict[str, Any] = {"reason": None, "raw_sock": None}
        abort_lock = threading.Lock()
        done_event = threading.Event()

        def _abort(reason: str) -> None:
            with abort_lock:
                if abort_state["reason"] is None:
                    abort_state["reason"] = reason
                raw_sock = abort_state["raw_sock"]
            _force_abort_connection(conn, raw_sock)

        def _on_cancel() -> None:
            _abort(
                (cancel_token.reason if cancel_token and cancel_token.reason else "cancelled")
            )

        if cancel_token is not None:
            cancel_token.register_abort(_on_cancel)

        def _deadline_watchdog() -> None:
            while not done_event.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    _abort("deadline_exceeded")
                    return
                if cancel_token is not None and cancel_token.is_cancelled():
                    _on_cancel()
                    return
                done_event.wait(timeout=min(0.05, rem))

        watchdog = threading.Thread(target=_deadline_watchdog, name="sse-deadline", daemon=True)
        watchdog.start()

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc = _ToolCallAccumulator()
        finish_reason: str | None = None
        resp_model: str | None = None
        sys_fp: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        total_tokens: int | None = None
        cache_n: int | None = None
        prompt_ms: float | None = None
        predicted_ms: float | None = None
        prompt_tps: float | None = None
        predicted_tps: float | None = None
        draft_n: int | None = None
        draft_n_accepted: int | None = None
        ttft_s: float | None = None
        saw_any_delta = False
        chunks_received = 0

        try:
            conn.connect()
            with abort_lock:
                abort_state["raw_sock"] = conn.sock
                already_aborted = abort_state["reason"]
            if already_aborted is not None:
                _force_abort_connection(conn, abort_state["raw_sock"])
                raise InterruptedError(already_aborted)
            conn.request(
                "POST",
                self._full_path("/v1/chat/completions"),
                body=body_bytes,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                    }
                ),
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                return CompletionResult(
                    status="error",
                    wall_time_seconds=time.monotonic() - t_start,
                    effective_request_settings=effective_settings,
                    error=f"HTTP {resp.status}: {err_body[:1000]}",
                )

            data_lines: list[str] = []

            def _process_sse_event(lines: list[str]) -> bool:
                nonlocal finish_reason, resp_model, sys_fp
                nonlocal prompt_tokens, completion_tokens, total_tokens
                nonlocal cache_n, prompt_ms, predicted_ms, prompt_tps, predicted_tps
                nonlocal draft_n, draft_n_accepted, ttft_s, saw_any_delta, chunks_received

                raw_data = "\n".join(lines).strip()
                if not raw_data:
                    return False
                if raw_data == "[DONE]":
                    return True
                try:
                    event = json.loads(raw_data)
                except json.JSONDecodeError:
                    return False

                chunks_received += 1
                if event.get("model"):
                    resp_model = str(event["model"])
                if event.get("system_fingerprint"):
                    sys_fp = str(event["system_fingerprint"])

                usage = event.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                    if usage.get("total_tokens") is not None:
                        total_tokens = int(usage["total_tokens"])

                timings = event.get("timings")
                if isinstance(timings, dict):
                    if timings.get("cache_n") is not None:
                        cache_n = int(timings["cache_n"])
                    if timings.get("prompt_ms") is not None:
                        prompt_ms = float(timings["prompt_ms"])
                    if timings.get("predicted_ms") is not None:
                        predicted_ms = float(timings["predicted_ms"])
                    if timings.get("prompt_per_second") is not None:
                        prompt_tps = float(timings["prompt_per_second"])
                    if timings.get("predicted_per_second") is not None:
                        predicted_tps = float(timings["predicted_per_second"])
                    if timings.get("draft_n") is not None:
                        draft_n = int(timings["draft_n"])
                    if timings.get("draft_n_accepted") is not None:
                        draft_n_accepted = int(timings["draft_n_accepted"])
                    if prompt_tokens is None and timings.get("prompt_n") is not None:
                        prompt_tokens = int(timings["prompt_n"]) + int(timings.get("cache_n") or 0)
                    if completion_tokens is None and timings.get("predicted_n") is not None:
                        completion_tokens = int(timings["predicted_n"])

                choices = event.get("choices")
                if isinstance(choices, list) and choices:
                    choice0 = choices[0]
                    if choice0.get("finish_reason") is not None:
                        finish_reason = str(choice0["finish_reason"])
                    delta = choice0.get("delta")
                    if isinstance(delta, dict):
                        rc = delta.get("reasoning_content")
                        if rc is None:
                            rc = delta.get("reasoning")
                        if isinstance(rc, str) and rc:
                            if ttft_s is None:
                                ttft_s = time.monotonic() - t_start
                            saw_any_delta = True
                            reasoning_parts.append(rc)
                            if on_delta is not None:
                                on_delta("reasoning", rc)

                        ct = delta.get("content")
                        if isinstance(ct, str) and ct:
                            if ttft_s is None:
                                ttft_s = time.monotonic() - t_start
                            saw_any_delta = True
                            content_parts.append(ct)
                            if on_delta is not None:
                                on_delta("content", ct)

                        tcs = delta.get("tool_calls")
                        if isinstance(tcs, list) and tcs:
                            if ttft_s is None:
                                ttft_s = time.monotonic() - t_start
                            saw_any_delta = True
                            tool_acc.apply_delta(tcs)
                            if on_delta is not None:
                                on_delta("tool_call", json.dumps(tcs, ensure_ascii=False))
                return False

            while True:
                if abort_state["reason"] is not None:
                    raise InterruptedError(abort_state["reason"])
                raw_line = resp.fp.readline()
                if abort_state["reason"] is not None:
                    raise InterruptedError(abort_state["reason"])
                if not raw_line:
                    if data_lines:
                        _process_sse_event(data_lines)
                        data_lines.clear()
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        done = _process_sse_event(data_lines)
                        data_lines.clear()
                        if abort_state["reason"] is not None:
                            raise InterruptedError(abort_state["reason"])
                        if done:
                            break
                    continue
                if line.startswith(":"):
                    # SSE comment ping during long prefill; keep alive
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))

            if abort_state["reason"] is not None:
                raise InterruptedError(abort_state["reason"])

            assembled_content = "".join(content_parts)
            assembled_reasoning = "".join(reasoning_parts)
            assembled_tools = tool_acc.finalize()
            trunc_phase = classify_truncation_phase(
                finish_reason=finish_reason,
                content=assembled_content,
                reasoning_content=assembled_reasoning,
                tool_calls=assembled_tools,
                saw_any_delta=saw_any_delta,
            )

            return CompletionResult(
                status="completed",
                content=assembled_content,
                reasoning_content=assembled_reasoning,
                tool_calls=assembled_tools,
                finish_reason=finish_reason,
                truncation_phase=trunc_phase,
                model=resp_model,
                system_fingerprint=sys_fp,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cache_n=cache_n,
                prompt_ms=prompt_ms,
                predicted_ms=predicted_ms,
                prompt_per_second=prompt_tps,
                predicted_per_second=predicted_tps,
                draft_n=draft_n,
                draft_n_accepted=draft_n_accepted,
                wall_time_seconds=time.monotonic() - t_start,
                ttft_seconds=ttft_s,
                effective_request_settings=effective_settings,
                chunks_received=chunks_received,
            )

        except Exception as exc:
            with abort_lock:
                abort_reason = abort_state["reason"]
            phase = "decode" if saw_any_delta else "prefill"
            if abort_reason == "deadline_exceeded":
                status = "deadline_exceeded"
                err_msg = f"Request exceeded deadline during {phase}"
            elif abort_reason is not None or (cancel_token is not None and cancel_token.is_cancelled()):
                status = "cancelled"
                err_msg = abort_reason or (cancel_token.reason if cancel_token else "cancelled")
            else:
                status = "error"
                err_msg = f"{type(exc).__name__}: {exc}"

            return CompletionResult(
                status=status,
                content="".join(content_parts),
                reasoning_content="".join(reasoning_parts),
                tool_calls=tool_acc.finalize(),
                finish_reason=None,
                truncation_phase=None,
                model=resp_model,
                system_fingerprint=sys_fp,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cache_n=cache_n,
                prompt_ms=prompt_ms,
                predicted_ms=predicted_ms,
                prompt_per_second=prompt_tps,
                predicted_per_second=predicted_tps,
                draft_n=draft_n,
                draft_n_accepted=draft_n_accepted,
                wall_time_seconds=time.monotonic() - t_start,
                ttft_seconds=ttft_s,
                effective_request_settings=effective_settings,
                error=err_msg,
                interrupted_phase=phase if status in ("cancelled", "deadline_exceeded") else None,
                chunks_received=chunks_received,
            )
        finally:
            done_event.set()
            if cancel_token is not None:
                cancel_token.unregister_abort(_on_cancel)
            _force_abort_connection(conn, abort_state["raw_sock"])
            watchdog.join(timeout=1.0)
