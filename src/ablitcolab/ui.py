"""Notebook-native ipywidgets interactive chat console for V1 session mode."""

from __future__ import annotations

import html
import threading
import time
from typing import Any, Callable

from ablitcolab.manifest import SUPPORTED_REASONING_EFFORTS, SamplingConfig
from ablitcolab.session import InteractiveSession


def launch_notebook_console(
    session: InteractiveSession,
    *,
    on_exit: Callable[[str], None] | None = None,
) -> Any:
    """Render a Colab/Jupyter ipywidgets console with Send, Cancel, Reset, Save, Exit and idle watchdog."""
    import ipywidgets as widgets
    from IPython.display import display

    stop_watchdog = threading.Event()

    status_html = widgets.HTML()
    transcript_html = widgets.HTML(
        layout=widgets.Layout(
            border="1px solid #d0d7de",
            padding="12px",
            height="420px",
            overflow_y="auto",
            background_color="#ffffff",
        )
    )
    prompt_box = widgets.Textarea(
        placeholder="Enter prompt... (Ctrl+Enter or click Send)",
        layout=widgets.Layout(width="100%", height="96px"),
    )

    effort_dropdown = widgets.Dropdown(
        options=list(SUPPORTED_REASONING_EFFORTS),
        value=session.sampling.reasoning_effort,
        description="Effort:",
        layout=widgets.Layout(width="175px"),
    )
    thinking_toggle = widgets.Checkbox(
        value=session.sampling.enable_thinking,
        description="Thinking",
        indent=False,
        layout=widgets.Layout(width="105px"),
    )
    max_tokens_input = widgets.BoundedIntText(
        value=session.max_tokens,
        min=64,
        max=65536,
        step=256,
        description="Max tok:",
        layout=widgets.Layout(width="180px"),
    )

    existing_sessions = InteractiveSession.list_sessions(session.layout)
    if session.session_id not in existing_sessions:
        existing_sessions.append(session.session_id)
    resume_dropdown = widgets.Dropdown(
        options=sorted(existing_sessions),
        value=session.session_id,
        description="Session:",
        layout=widgets.Layout(width="340px"),
    )
    load_btn = widgets.Button(description="Load", button_style="", layout=widgets.Layout(width="75px"))

    send_btn = widgets.Button(description="Send", button_style="primary", icon="paper-plane")
    cancel_btn = widgets.Button(description="Cancel", button_style="warning", icon="stop", disabled=True)
    reset_btn = widgets.Button(description="Reset", button_style="", icon="refresh")
    save_btn = widgets.Button(description="Save", button_style="success", icon="save")
    exit_btn = widgets.Button(description="Exit", button_style="danger", icon="sign-out")

    live_state = {
        "session": session,
        "streaming_user": "",
        "streaming_reasoning": "",
        "streaming_content": "",
        "notice": "Ready.",
    }

    def _cur() -> InteractiveSession:
        return live_state["session"]

    def _render_status() -> None:
        s = _cur()
        rem_work_m = s.budget.remaining_work_seconds() / 60.0
        idle_rem_m = max(0.0, (s.idle_timeout_seconds - s.idle_seconds()) / 60.0)
        mode_tag = "GENERATING" if s.is_generating else ("EXITED" if s.is_exited else "IDLE")
        mtp_tag = "MTP ON" if s.profile.enable_mtp else "Target-only"
        status_html.value = (
            "<div style='font-family:monospace;font-size:12px;padding:8px;background:#f6f8fa;"
            "border:1px solid #d0d7de;border-radius:6px;'>"
            f"<b>Status:</b> {html.escape(mode_tag)} | "
            f"<b>Session:</b> {html.escape(s.session_id)} | "
            f"<b>Ctx:</b> {s.profile.ctx_size:,} ({s.profile.cache_type_k}/{s.profile.cache_type_v}, {mtp_tag}) | "
            f"<b>Budget left:</b> {rem_work_m:.1f}m | "
            f"<b>Idle left:</b> {idle_rem_m:.1f}m<br>"
            f"<b>Notice:</b> {html.escape(live_state['notice'])}"
            "</div>"
        )

    def _render_transcript() -> None:
        s = _cur()
        blocks: list[str] = []
        for t in s.turns:
            badge = "" if t.status == "completed" else f" <span style='color:#b45309'>[{html.escape(t.status)}]</span>"
            blocks.append(
                f"<div style='margin-bottom:10px;padding:8px;background:#eef6ff;border-radius:6px;'>"
                f"<b>You (Turn {t.turn_id}):</b><br><pre style='white-space:pre-wrap;margin:4px 0 0 0;'>"
                f"{html.escape(t.user_message)}</pre></div>"
            )
            reasoning_html = ""
            if t.assistant_reasoning:
                reasoning_html = (
                    "<details style='margin-bottom:6px;color:#57606a;'><summary>Reasoning</summary>"
                    f"<pre style='white-space:pre-wrap;font-size:12px;'>{html.escape(t.assistant_reasoning)}</pre>"
                    "</details>"
                )
            body = html.escape(t.assistant_content or (f"Error: {t.error}" if t.error else ""))
            tps = t.timing.get("predicted_per_second", "n/a")
            ttft = t.timing.get("ttft_seconds", "n/a")
            draft_f = t.tokens.get("accepted_draft_fraction", "n/a")
            meta_line = (
                f"<div style='font-size:11px;color:#57606a;margin-top:4px;'>"
                f"finish={html.escape(str(t.finish_reason))} | ttft={html.escape(str(ttft))}s | "
                f"gen={html.escape(str(tps))} tok/s | mtp_acc={html.escape(str(draft_f))}</div>"
            )
            blocks.append(
                f"<div style='margin-bottom:14px;padding:8px;background:#f6f8fa;border-radius:6px;'>"
                f"<b>Assistant{badge}:</b>{reasoning_html}"
                f"<pre style='white-space:pre-wrap;margin:4px 0 0 0;'>{body}</pre>{meta_line}</div>"
            )

        if s.is_generating:
            blocks.append(
                f"<div style='margin-bottom:10px;padding:8px;background:#eef6ff;border-radius:6px;'>"
                f"<b>You:</b><br><pre style='white-space:pre-wrap;margin:4px 0 0 0;'>"
                f"{html.escape(live_state['streaming_user'])}</pre></div>"
            )
            r_stream = live_state["streaming_reasoning"]
            c_stream = live_state["streaming_content"]
            r_block = (
                "<details open style='margin-bottom:6px;color:#57606a;'><summary>Reasoning (streaming)...</summary>"
                f"<pre style='white-space:pre-wrap;font-size:12px;'>{html.escape(r_stream)}</pre></details>"
                if r_stream
                else ""
            )
            blocks.append(
                f"<div style='margin-bottom:14px;padding:8px;background:#fff8c5;border-radius:6px;'>"
                f"<b>Assistant (streaming)...</b>{r_block}"
                f"<pre style='white-space:pre-wrap;margin:4px 0 0 0;'>{html.escape(c_stream)}</pre></div>"
            )

        transcript_html.value = "".join(blocks) or "<div style='color:#57606a;'>No turns yet.</div>"

    def _sync_buttons() -> None:
        s = _cur()
        busy = s.is_generating
        dead = s.is_exited
        send_btn.disabled = busy or dead
        cancel_btn.disabled = (not busy) or dead
        reset_btn.disabled = busy or dead
        save_btn.disabled = busy or dead
        load_btn.disabled = busy or dead
        exit_btn.disabled = dead

    def _current_sampling() -> SamplingConfig:
        if thinking_toggle.value:
            return SamplingConfig.thinking_defaults(reasoning_effort=str(effort_dropdown.value))
        return SamplingConfig.instruct_defaults()

    def _on_send(_btn: Any) -> None:
        s = _cur()
        text = prompt_box.value.strip()
        if not text or s.is_generating or s.is_exited:
            return
        prompt_box.value = ""
        cfg = _current_sampling()
        max_tok = int(max_tokens_input.value)
        s.update_settings(sampling=cfg, max_tokens=max_tok)
        live_state["streaming_user"] = text
        live_state["streaming_reasoning"] = ""
        live_state["streaming_content"] = ""
        live_state["notice"] = "Streaming response..."
        _sync_buttons()
        _render_status()
        _render_transcript()

        def _delta_cb(kind: str, chunk: str) -> None:
            if kind == "reasoning":
                live_state["streaming_reasoning"] += chunk
            elif kind == "content":
                live_state["streaming_content"] += chunk
            _render_transcript()

        def _worker() -> None:
            try:
                turn = s.send(
                    text,
                    sampling_override=cfg,
                    max_tokens_override=max_tok,
                    on_delta=_delta_cb,
                )
                live_state["notice"] = (
                    f"Turn {turn.turn_id} {turn.status} (saved to sessions/{s.session_id}/)."
                )
            except Exception as exc:
                live_state["notice"] = f"Error: {exc}"
            finally:
                live_state["streaming_user"] = ""
                live_state["streaming_reasoning"] = ""
                live_state["streaming_content"] = ""
                _sync_buttons()
                _render_status()
                _render_transcript()

        threading.Thread(target=_worker, name="session-send", daemon=True).start()

    def _on_cancel(_btn: Any) -> None:
        s = _cur()
        if s.cancel("user_clicked_cancel"):
            live_state["notice"] = "Cancellation requested; closing stream and checking slot release..."
            _render_status()

    def _on_reset(_btn: Any) -> None:
        s = _cur()
        new_id = s.reset()
        opts = sorted(set(list(resume_dropdown.options) + [new_id]))
        resume_dropdown.options = opts
        resume_dropdown.value = new_id
        live_state["notice"] = f"Started new session {new_id}."
        _render_status()
        _render_transcript()

    def _on_save(_btn: Any) -> None:
        s = _cur()
        res = s.save(export_markdown=True)
        all_ok = all(v.confirmed for v in res.values())
        live_state["notice"] = (
            f"Saved structured transcript & transcript.md (confirmed={all_ok})."
        )
        _render_status()

    def _do_exit(reason: str) -> None:
        stop_watchdog.set()
        s = _cur()
        if not s.is_exited:
            s.exit(reason=reason)
        live_state["notice"] = f"Session exited ({reason})."
        _sync_buttons()
        _render_status()
        _render_transcript()
        if on_exit is not None:
            on_exit(reason)

    def _on_exit(_btn: Any) -> None:
        _do_exit("user_exit")

    def _on_load(_btn: Any) -> None:
        s = _cur()
        target_id = str(resume_dropdown.value)
        if target_id == s.session_id or s.is_generating:
            return
        s.save(export_markdown=True)
        resumed = InteractiveSession.resume(
            session_id=target_id,
            layout=s.layout,
            writer=s.writer,
            server=s.server,
            manifest=s.manifest,
            llama_build_id=s.llama_build_id,
            profile=s.profile,
            budget=s.budget,
            per_turn_timeout_seconds=s.per_turn_timeout_seconds,
            idle_timeout_seconds=s.idle_timeout_seconds,
            slot_grace_seconds=s.slot_grace_seconds,
        )
        live_state["session"] = resumed
        thinking_toggle.value = resumed.sampling.enable_thinking
        if resumed.sampling.reasoning_effort in SUPPORTED_REASONING_EFFORTS:
            effort_dropdown.value = resumed.sampling.reasoning_effort
        max_tokens_input.value = resumed.max_tokens
        live_state["notice"] = f"Resumed session {target_id} ({len(resumed.turns)} saved turns)."
        _sync_buttons()
        _render_status()
        _render_transcript()

    send_btn.on_click(_on_send)
    cancel_btn.on_click(_on_cancel)
    reset_btn.on_click(_on_reset)
    save_btn.on_click(_on_save)
    exit_btn.on_click(_on_exit)
    load_btn.on_click(_on_load)

    def _watchdog() -> None:
        while not stop_watchdog.wait(timeout=5.0):
            s = _cur()
            if s.is_exited:
                return
            if s.budget.work_deadline_expired():
                _do_exit("deadline_exceeded")
                return
            if s.is_idle_expired():
                _do_exit("idle_timeout")
                return
            _render_status()

    threading.Thread(target=_watchdog, name="session-idle-watchdog", daemon=True).start()

    _sync_buttons()
    _render_status()
    _render_transcript()

    controls_top = widgets.HBox([resume_dropdown, load_btn, thinking_toggle, effort_dropdown, max_tokens_input])
    controls_btns = widgets.HBox([send_btn, cancel_btn, reset_btn, save_btn, exit_btn])
    container = widgets.VBox([status_html, controls_top, transcript_html, prompt_box, controls_btns])
    display(container)
    return container


def launch_live_serve_widget(
    supervisor: Any,
    *,
    on_stop: Callable[[str], None] | None = None,
) -> Any:
    """Render a compact Colab status + one-click Stop & Release card for live serve/replica modes."""
    import ipywidgets as widgets
    from IPython.display import display

    status_html = widgets.HTML()
    refresh_btn = widgets.Button(description="Refresh Status", icon="refresh")
    stop_btn = widgets.Button(description="Stop & Release Runtime", button_style="danger", icon="stop")
    stop_ui_poll = threading.Event()

    def _render() -> None:
        snap = supervisor.status_snapshot()
        ep = snap.get("endpoint") or {}
        state_lbl = "STOPPED" if snap.get("stopped") else "LIVE"
        color = "#b91c1c" if snap.get("stopped") else "#15803d"
        idle_rem = max(0.0, (float(snap.get("idle_timeout_seconds") or 0) - float(snap.get("idle_seconds") or 0)) / 60.0)
        bud_rem = float(snap.get("remaining_work_seconds") or 0) / 60.0
        status_html.value = (
            f"<div style='font-family:monospace;font-size:12px;padding:10px;background:#0f172a;color:#e2e8f0;"
            f"border:1px solid #334155;border-radius:8px;'>"
            f"<b style='color:{color}'>● {state_lbl}</b> | "
            f"<b>Preset:</b> {html.escape(str(snap.get('preset')))} | "
            f"<b>URL:</b> <code>{html.escape(str(ep.get('effective_base_url') or ''))}/v1</code> | "
            f"<b>Model:</b> <code>{html.escape(str(ep.get('model_id') or ''))}</code><br>"
            f"<b>Active slots:</b> {snap.get('active_slots')} | "
            f"<b>Idle countdown:</b> {idle_rem:.1f}m | "
            f"<b>Budget left:</b> {bud_rem:.1f}m | "
            f"<b>Stop reason:</b> {html.escape(str(snap.get('stop_reason') or 'running'))}"
            f"</div>"
        )
        if snap.get("stopped"):
            stop_btn.disabled = True
            stop_ui_poll.set()

    def _on_stop(_b: Any) -> None:
        stop_btn.disabled = True
        stop_ui_poll.set()
        supervisor.request_stop("user_widget_stop")
        if on_stop is not None:
            on_stop("user_widget_stop")
        _render()

    refresh_btn.on_click(lambda _b: _render())
    stop_btn.on_click(_on_stop)

    def _bg_refresh() -> None:
        while not stop_ui_poll.wait(timeout=5.0):
            try:
                _render()
            except Exception:
                return

    threading.Thread(target=_bg_refresh, name="live-widget-refresh", daemon=True).start()
    _render()
    box = widgets.VBox([status_html, widgets.HBox([refresh_btn, stop_btn])])
    display(box)
    return box

