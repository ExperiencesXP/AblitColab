#!/usr/bin/env python3
"""Realistic mock llama-server executable for end-to-end V1, V2, V3, and Gateway integration tests."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from typing import Any


HELP_TEXT = """\
usage: llama-server [options]
  -m, --model FNAME
  -md, --spec-draft-model FNAME
  --alias STRING
  --api-key KEY
  -c, --ctx-size N
  -np, --parallel N
  -ngl, --gpu-layers N
  -fa, --flash-attn [on|off|auto]
  -ctk, --cache-type-k TYPE
  -ctv, --cache-type-v TYPE
  --load-mode MODE   (auto, none, mmap, mlock, mmap+mlock, dio)
  --lazy-mode MODE   (auto, on, off)
  --spec-type none,draft-simple,draft-mtp
  --spec-draft-n-max N
  --jinja
  --chat-template-kwargs JSON
  --cache-reuse N
  --slot-prompt-similarity F
  --cache-ram N
  --slots
  --metrics
"""

VERSION_TEXT = "version: 12858 (bf062c601)\nbuilt with GNU 13.3.0 for Linux x86_64"


def _simple_tokenize(text: str) -> list[int]:
    tokens = re.findall(r"\S+", text)
    return [abs(hash(tok)) % 248320 for tok in tokens]


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--version" in argv:
        print(VERSION_TEXT)
        sys.exit(0)
    if "--help" in argv or "-h" in argv:
        if os.environ.get("MOCK_OMIT_HELP_FLAG"):
            print(HELP_TEXT.replace(os.environ["MOCK_OMIT_HELP_FLAG"], ""))
        else:
            print(HELP_TEXT)
        sys.exit(0)

    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("-md", "--spec-draft-model", default=None)
    p.add_argument("--alias", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("-c", "--ctx-size", type=int, default=262144)
    p.add_argument("-np", "--parallel", type=int, default=1)
    p.add_argument("-ngl", default="auto")
    p.add_argument("-fa", default="on")
    p.add_argument("-ctk", default="f16")
    p.add_argument("-ctv", default="f16")
    p.add_argument("--load-mode", default="mmap")
    p.add_argument("--lazy-mode", default="on")
    p.add_argument("--spec-type", default="none")
    p.add_argument("--spec-draft-n-max", type=int, default=2)
    p.add_argument("--jinja", action="store_true")
    p.add_argument("--chat-template-kwargs", default=None)
    p.add_argument("--cache-reuse", type=int, default=None)
    p.add_argument("--slot-prompt-similarity", type=float, default=None)
    p.add_argument("--cache-ram", type=int, default=None)
    p.add_argument("--slots", action="store_true")
    p.add_argument("--metrics", action="store_true")
    args, _unknown = p.parse_known_args(argv)
    return args


class MockServerState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.n_slots = max(1, int(args.parallel))
        per_slot_default = max(1, int(args.ctx_size) // self.n_slots)
        self.effective_ctx = int(os.environ.get("MOCK_FORCE_CTX", str(per_slot_default)))
        self.speculative = bool(args.spec_draft_model and args.spec_type == "draft-mtp")
        self.api_key = args.api_key
        self.lock = threading.Lock()
        self.slot_sem = threading.Semaphore(self.n_slots)
        self.slots_processing: list[bool] = [False] * self.n_slots
        self.stuck_slot = os.environ.get("MOCK_STUCK_SLOT", "0") == "1"
        self.decode_delay = float(os.environ.get("MOCK_DECODE_DELAY", "0.01"))
        if self.speculative and os.environ.get("MOCK_MTP_DECODE_DELAY"):
            self.decode_delay = float(os.environ["MOCK_MTP_DECODE_DELAY"])
        self.prefill_delay = float(os.environ.get("MOCK_PREFILL_DELAY", "0.01"))
        self.long_prefill_delay = float(os.environ.get("MOCK_LONG_PREFILL_DELAY", "0.45"))
        self.mtp_report_draft = os.environ.get("MOCK_MTP_NO_DRAFT_REPORT", "0") != "1"
        self.model_path = args.model
        self.model_alias = args.alias or Path(args.model).name
        self.prompt_tokens_total = 0
        self.predicted_tokens_total = 0
        self.last_system_prefix: str | None = None

    def acquire_slot(self) -> int:
        self.slot_sem.acquire()
        with self.lock:
            for idx in range(self.n_slots):
                if not self.slots_processing[idx]:
                    self.slots_processing[idx] = True
                    return idx
            self.slots_processing[0] = True
            return 0

    def release_slot(self, idx: int, *, stuck: bool = False) -> None:
        if stuck:
            return
        with self.lock:
            if 0 <= idx < self.n_slots:
                self.slots_processing[idx] = False
        self.slot_sem.release()


def _choose_response_plan(body: dict[str, Any], state: MockServerState) -> dict[str, Any]:
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    max_tokens = int(body.get("max_tokens") or 256)
    last_user = ""
    all_text = []
    tool_resp_content = None
    for m in messages:
        role = m.get("role", "")
        c = str(m.get("content") or "")
        all_text.append(c)
        if role == "user":
            last_user = c
        elif role == "tool":
            tool_resp_content = c

    joined = "\n".join(all_text)
    has_pad = "token_pad " in last_user
    base_prefill = state.long_prefill_delay if has_pad else state.prefill_delay

    if "FORCE_TRUNC_THINKING" in last_user:
        return {
            "reasoning": ["Thinking step 1... ", "Thinking step 2... ", "Still reasoning..."],
            "content": [],
            "tool_calls": [],
            "finish_reason": "length",
            "prefill_delay": state.prefill_delay,
        }
    if "FORCE_TRUNC_ANSWER" in last_user:
        return {
            "reasoning": ["Brief thought."],
            "content": ["Partial answer ", "cut off mid-sent"],
            "tool_calls": [],
            "finish_reason": "length",
            "prefill_delay": state.prefill_delay,
        }
    if "FORCE_TRUNC_TOOL" in last_user:
        return {
            "reasoning": ["Need tool call."],
            "content": [],
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_trunc_0",
                    "type": "function",
                    "function": {"name": "lookup_catalog_entry", "arguments": '{"record_id": "REC-'},
                },
            ],
            "finish_reason": "length",
            "prefill_delay": state.prefill_delay,
        }
    if "FORCE_TRUNC_EMPTY" in last_user:
        return {
            "reasoning": [],
            "content": [],
            "tool_calls": [],
            "finish_reason": "length",
            "prefill_delay": state.prefill_delay,
        }

    # Multi-needle recall fixture (supports padded long-prefill too for V2/V3 concurrent tests!)
    if "BEGINNING_VERIFICATION_TOKEN=" in last_user:
        m_b = re.search(r"BEGINNING_VERIFICATION_TOKEN=([^\s]+)", last_user)
        m_m = re.search(r"MIDDLE_VERIFICATION_TOKEN=([^\s]+)", last_user)
        m_e = re.search(r"END_VERIFICATION_TOKEN=([^\s]+)", last_user)
        toks = [
            f"BEGINNING={m_b.group(1) if m_b else 'NA'} ",
            f"MIDDLE={m_m.group(1) if m_m else 'NA'} ",
            f"END={m_e.group(1) if m_e else 'NA'}",
        ]
        return {
            "reasoning": ["Located all three verification tokens across beginning, middle, and end."],
            "content": toks,
            "tool_calls": [],
            "finish_reason": "stop",
            "prefill_delay": base_prefill,
        }

    # V2 Orchestrator structured JSON code-review fixture
    m_rev = re.search(r"Review file `([^`]+)` \(lines 1\.\.(\d+)\):", last_user)
    if m_rev:
        rel_path = m_rev.group(1)
        finding_obj = {
            "findings": [
                {
                    "file": rel_path,
                    "line_start": 1,
                    "line_end": 1,
                    "severity": "low",
                    "category": "review",
                    "title": f"Checked {rel_path}",
                    "detail": f"Verified structure of {rel_path} within supplied snapshot.",
                    "evidence_quote": "line 1",
                }
            ]
        }
        return {
            "reasoning": [f"Reviewing {rel_path} carefully."],
            "content": [json.dumps(finding_obj)],
            "tool_calls": [],
            "finish_reason": "stop",
            "prefill_delay": state.prefill_delay,
        }

    # Long prefill cancellation fixture
    if has_pad:
        return {
            "reasoning": ["Analyzing padded ledger..."],
            "content": ["Analysis complete."],
            "tool_calls": [],
            "finish_reason": "stop",
            "prefill_delay": state.long_prefill_delay,
        }

    # Long decode cancellation / deadline fixture
    if "1500-word" in last_user or "2000-word" in last_user or "5000-word" in last_user:
        chunks = [f"Paragraph {i}: detailed technical explanation segment. " for i in range(1, 200)]
        return {
            "reasoning": ["Planning long treatise... "],
            "content": chunks,
            "tool_calls": [],
            "finish_reason": "stop",
            "prefill_delay": state.prefill_delay,
            "decode_delay": max(0.03, state.decode_delay),
        }

    # Structured tool round-trip fixture
    if tools and "lookup_catalog_entry" in json.dumps(tools):
        if tool_resp_content is None and "REC-4091" in last_user:
            return {
                "reasoning": ["I should call lookup_catalog_entry for REC-4091."],
                "content": [],
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_rec_4091",
                        "type": "function",
                        "function": {"name": "lookup_catalog_entry", "arguments": '{"record'},
                    },
                    {"index": 0, "function": {"arguments": '_id": "REC-4091"}'}},
                ],
                "finish_reason": "tool_calls",
                "prefill_delay": state.prefill_delay,
            }
        if tool_resp_content is not None:
            try:
                parsed = json.loads(tool_resp_content)
                code = parsed.get("checksum_code", "MISSING")
            except Exception:
                code = "PARSE_ERR"
            return {
                "reasoning": [f"Tool returned checksum_code={code}."],
                "content": [f"The verified checksum_code for REC-4091 is {code}."],
                "tool_calls": [],
                "finish_reason": "stop",
                "prefill_delay": state.prefill_delay,
            }

    # Interactive recovery memory recall fixture
    if "exact session code I asked you to remember" in last_user:
        m_code = re.search(r"session code for later turns:\s*([A-Z0-9\-]+)", joined)
        code = m_code.group(1) if m_code else "UNKNOWN"
        return {
            "reasoning": [f"Checking conversation history: found {code}."],
            "content": [f"The exact session code from turn 1 is {code}."],
            "tool_calls": [],
            "finish_reason": "stop",
            "prefill_delay": state.prefill_delay,
        }

    # Smoke / exact echo fixture
    m_echo = re.search(
        r"(?:Reply with(?: this exact token and nothing else| exactly)?:\s*)([A-Za-z0-9_\-]+)",
        last_user,
    )
    if m_echo:
        return {
            "reasoning": ["Straightforward echo request."],
            "content": [m_echo.group(1)],
            "tool_calls": [],
            "finish_reason": "stop",
            "prefill_delay": state.prefill_delay,
        }

    steps = [
        "1. Write payload to a temporary sibling file.\n",
        "2. Flush buffers and call fsync.\n",
        "3. Close file descriptor cleanly.\n",
        "4. Atomically replace target path.\n",
        "5. Read back and verify SHA256 digest.\n",
        "6. Archive input only after confirmation.",
    ]
    return {
        "reasoning": ["Composing concise response."],
        "content": steps[: max(1, min(len(steps), max_tokens // 8))],
        "tool_calls": [],
        "finish_reason": "stop",
        "prefill_delay": state.prefill_delay,
    }


def make_handler(state: MockServerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _check_auth(self) -> bool:
            if not state.api_key:
                return True
            if self.headers.get("Authorization") == f"Bearer {state.api_key}":
                return True
            self._send_json(401, {"error": {"message": "Invalid API key", "type": "authentication_error"}})
            return False

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok"})
            elif self.path == "/props":
                self._send_json(
                    200,
                    {
                        "total_slots": state.n_slots,
                        "model_path": state.model_path,
                        "model_alias": state.model_alias,
                        "build_info": VERSION_TEXT,
                        "default_generation_settings": {
                            "n_ctx": state.effective_ctx,
                            "params": {},
                        },
                        "chat_template_caps": {
                            "reasoning_effort_levels": ["low", "medium", "xhigh"],
                        },
                    },
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": state.model_alias, "object": "model"}],
                    },
                )
            elif self.path == "/slots":
                with state.lock:
                    flags = list(state.slots_processing)
                self._send_json(
                    200,
                    [
                        {
                            "id": idx,
                            "n_ctx": state.effective_ctx,
                            "speculative": state.speculative,
                            "is_processing": flags[idx],
                        }
                        for idx in range(state.n_slots)
                    ],
                )
            elif self.path == "/metrics":
                with state.lock:
                    active = sum(1 for f in state.slots_processing if f)
                    pt = state.prompt_tokens_total
                    gt = state.predicted_tokens_total
                body = (
                    f"llamacpp:prompt_tokens_total {pt}\n"
                    f"llamacpp:tokens_predicted_total {gt}\n"
                    f"llamacpp:requests_processing {active}\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return

            if self.path == "/apply-template":
                body = self._read_json()
                kwargs = body.get("chat_template_kwargs") or {}
                effort = body.get("reasoning_effort") or kwargs.get("reasoning_effort")
                enable_thinking = kwargs.get("enable_thinking", True)
                if enable_thinking and effort is not None and effort not in ("low", "medium", "xhigh"):
                    self._send_json(400, {"error": f"Unsupported reasoning_effort: {effort}"})
                    return
                parts = []
                if body.get("tools"):
                    parts.append("<tools>" + json.dumps(body["tools"]) + "</tools>")
                for m in body.get("messages") or []:
                    parts.append(f"<|im_start|>{m.get('role')}\n{m.get('content', '')}<|im_end|>")
                self._send_json(200, {"prompt": "\n".join(parts)})
                return

            if self.path == "/tokenize":
                body = self._read_json()
                toks = _simple_tokenize(str(body.get("content") or ""))
                self._send_json(200, {"tokens": toks})
                return

            if self.path == "/v1/chat/completions":
                body = self._read_json()
                kwargs = body.get("chat_template_kwargs") or {}
                effort = body.get("reasoning_effort") or kwargs.get("reasoning_effort")
                enable_thinking = kwargs.get("enable_thinking", True)
                if enable_thinking and effort is not None and effort not in ("low", "medium", "xhigh"):
                    self._send_json(
                        400,
                        {"error": {"message": f"Jinja template error: unsupported reasoning_effort={effort!r}"}},
                    )
                    return

                if not body.get("stream"):
                    self._send_json(400, {"error": "V1 mock expects stream=true"})
                    return

                plan = _choose_response_plan(body, state)
                slot_idx = state.acquire_slot()

                messages = body.get("messages") or []
                sys_prefix = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), None)
                prompt_text = json.dumps(messages)
                prompt_n = max(1, len(_simple_tokenize(prompt_text)))

                cache_n = 0
                with state.lock:
                    if sys_prefix and sys_prefix == state.last_system_prefix:
                        cache_n = len(_simple_tokenize(sys_prefix))
                        if state.args.cache_reuse is not None:
                            cache_n = max(cache_n, min(prompt_n, int(state.args.cache_reuse)))
                    if sys_prefix:
                        state.last_system_prefix = sys_prefix

                t0 = time.monotonic()
                cancelled = False
                pred_n = 0
                try:
                    pf_delay = float(plan.get("prefill_delay", state.prefill_delay))
                    if cache_n > 0 and state.args.cache_reuse is not None:
                        pf_delay *= 0.5
                    pf_end = time.monotonic() + pf_delay
                    while time.monotonic() < pf_end:
                        time.sleep(min(0.02, max(0.0, pf_end - time.monotonic())))
                        try:
                            self.connection.setblocking(False)
                            peeked = self.connection.recv(1, 2)  # MSG_PEEK = 2
                            if peeked == b"":
                                cancelled = True
                                return
                        except BlockingIOError:
                            pass
                        except OSError:
                            cancelled = True
                            return
                        finally:
                            try:
                                self.connection.setblocking(True)
                            except OSError:
                                pass

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    prompt_ms = (time.monotonic() - t0) * 1000.0
                    dec_t0 = time.monotonic()
                    dec_delay = float(plan.get("decode_delay", state.decode_delay))

                    def _emit(chunk_obj: dict[str, Any]) -> None:
                        line = f"data: {json.dumps(chunk_obj)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()

                    for r_tok in plan.get("reasoning", []):
                        time.sleep(dec_delay)
                        pred_n += max(1, len(r_tok.split()))
                        _emit(
                            {
                                "id": "chatcmpl-mock",
                                "object": "chat.completion.chunk",
                                "model": state.model_alias,
                                "choices": [{"index": 0, "delta": {"reasoning_content": r_tok}, "finish_reason": None}],
                            }
                        )

                    for c_tok in plan.get("content", []):
                        time.sleep(dec_delay)
                        pred_n += max(1, len(c_tok.split()))
                        _emit(
                            {
                                "id": "chatcmpl-mock",
                                "object": "chat.completion.chunk",
                                "model": state.model_alias,
                                "choices": [{"index": 0, "delta": {"content": c_tok}, "finish_reason": None}],
                            }
                        )

                    for tc_delta in plan.get("tool_calls", []):
                        time.sleep(dec_delay)
                        pred_n += 4
                        _emit(
                            {
                                "id": "chatcmpl-mock",
                                "object": "chat.completion.chunk",
                                "model": state.model_alias,
                                "choices": [{"index": 0, "delta": {"tool_calls": [tc_delta]}, "finish_reason": None}],
                            }
                        )

                    pred_ms = max(1.0, (time.monotonic() - dec_t0) * 1000.0)
                    timings: dict[str, Any] = {
                        "cache_n": cache_n,
                        "prompt_n": prompt_n,
                        "prompt_ms": prompt_ms,
                        "prompt_per_second": prompt_n / max(0.001, prompt_ms / 1000.0),
                        "predicted_n": pred_n,
                        "predicted_ms": pred_ms,
                        "predicted_per_second": pred_n / max(0.001, pred_ms / 1000.0),
                    }
                    if state.speculative and state.mtp_report_draft and pred_n > 0:
                        timings["draft_n"] = max(4, pred_n)
                        timings["draft_n_accepted"] = max(2, int(timings["draft_n"] * 0.75))

                    with state.lock:
                        state.prompt_tokens_total += prompt_n
                        state.predicted_tokens_total += pred_n

                    _emit(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "model": state.model_alias,
                            "system_fingerprint": "b12858-mock",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": plan["finish_reason"]}],
                            "usage": {
                                "prompt_tokens": prompt_n,
                                "completion_tokens": pred_n,
                                "total_tokens": prompt_n + pred_n,
                            },
                            "timings": timings,
                        }
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    cancelled = True
                finally:
                    state.release_slot(slot_idx, stuck=(cancelled and state.stuck_slot))
                return

            self._send_json(404, {"error": "not found"})

    return Handler


def main() -> int:
    args = _parse_args(sys.argv[1:])

    oom_ctx = int(os.environ.get("MOCK_OOM_ABOVE_CTX", "0"))
    oom_f16_ctx = int(os.environ.get("MOCK_OOM_F16_AT_CTX", "0"))
    if oom_ctx > 0 and args.ctx_size > oom_ctx:
        print("llama_context: cudaMalloc failed: out of memory", flush=True)
        return 1
    if oom_f16_ctx > 0 and args.ctx_size >= oom_f16_ctx and args.ctk == "f16":
        print("llama_context: failed to allocate compute buffers: out of memory", flush=True)
        return 1
    if os.environ.get("MOCK_MTP_INIT_FAIL") == "1" and args.spec_draft_model:
        print("common_speculative_init: GGML_ASSERT(buffer) failed", flush=True)
        return 1
    if os.environ.get("MOCK_UNSUPPORTED_SETTING") == "1":
        print("srv: warning: unsupported setting --lazy-mode on", flush=True)

    state = MockServerState(args)

    print("load_tensors: offloaded 49/49 layers to GPU", flush=True)
    print("load_tensors: CUDA0 model buffer size = 56120.50 MiB", flush=True)
    print("load_tensors: CPU_Mapped model buffer size = 36840.25 MiB", flush=True)
    print("llama_kv_cache: CUDA0 KV buffer size = 6144.00 MiB", flush=True)
    print(f"llama_memory_hybrid_idx: creating indexer KV cache, size = {state.effective_ctx} cells", flush=True)
    print("llama_kv_cache: CUDA0 KV buffer size = 512.00 MiB", flush=True)
    print("llama_memory_recurrent: CUDA0 RS buffer size = 256.00 MiB", flush=True)
    print("llama_context: CUDA0 compute buffer size = 1024.00 MiB", flush=True)
    print("llama_context: CUDA0 output buffer size = 947.27 MiB", flush=True)
    if state.speculative:
        print("common_speculative_init: creating MTP draft context against target model", flush=True)
        print("load_tensors: CUDA0 model buffer size = 3944.00 MiB", flush=True)
        print("llama_kv_cache: CUDA0 KV buffer size = 512.00 MiB", flush=True)
        print("adding speculative implementation 'draft-mtp'", flush=True)
    print(
        f"srv load_model: initializing, n_slots = {state.n_slots}, "
        f"n_ctx_slot = {state.effective_ctx}, kv_unified = 'true'",
        flush=True,
    )

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    try:
        httpd.serve_forever(poll_interval=0.1)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
