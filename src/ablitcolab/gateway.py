"""Local PC AblitColab Gateway: fixed OpenAI proxy + set-and-forget Web Control Panel.

Configure Pi (or any OpenAI-compatible client) ONCE against http://127.0.0.1:8787/v1
with model `ablit-active`. Whenever you spin up a new Colab A100 runtime, either:
  1. Let the Gateway auto-watch Google Drive Desktop's `live_endpoint.json` (zero copy-paste), OR
  2. Paste the 1-line `ablit://...` pairing token into http://127.0.0.1:8787 (takes 2 seconds).

The Gateway handles upstream Bearer auth, streaming SSE pass-through, immediate disconnect abort,
model-ID rewriting (`ablit-active` -> active Colab model), Qwen3.8 reasoning-effort sanitization
(`high` -> `xhigh`, `minimal` -> `low`), and optional multi-upstream least-busy routing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse

from ablitcolab.deadline import utc_now_iso
from ablitcolab.manifest import SUPPORTED_REASONING_EFFORTS
from ablitcolab.presets import (
    DEFAULT_GATEWAY_API_KEY,
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_MODEL_ID,
    DEFAULT_GATEWAY_PORT,
    decode_connect_token,
    default_pi_models_path,
    update_pi_models_json,
)


def default_gateway_state_path() -> Path:
    return Path.home() / ".ablitcolab" / "gateway.json"


_EFFORT_SANITIZE_MAP: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
    "max": "xhigh",
}


@dataclass
class UpstreamTarget:
    """One upstream OpenAI-compatible inference server (Colab tunnel, SSH forward, or V3 replica)."""

    base_url: str
    api_key: str = ""
    model_id: str = "qwen3.8-flash-next"
    display_name: str = "Colab A100"
    context_window: int = 262_144
    preset: str = "live_pi_coding"
    mtp: bool = False

    def normalized_origin(self) -> str:
        raw = self.base_url.strip().rstrip("/")
        if raw.endswith("/v1"):
            raw = raw[:-3].rstrip("/")
        return raw

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "has_api_key": bool(self.api_key),
            "model_id": self.model_id,
            "display_name": self.display_name,
            "context_window": self.context_window,
            "preset": self.preset,
            "mtp": self.mtp,
        }


@dataclass
class GatewayConfig:
    """Persistent local Gateway configuration."""

    upstreams: list[UpstreamTarget] = field(default_factory=list)
    watch_endpoint_file: str | None = None
    gateway_model_alias: str = DEFAULT_GATEWAY_MODEL_ID
    gateway_api_key: str = DEFAULT_GATEWAY_API_KEY
    reasoning_effort_override: str = "passthrough"  # "passthrough" | "low" | "medium" | "xhigh"
    preserve_thinking: bool = True
    sanitize_qwen_effort: bool = True
    pi_models_path: str | None = None

    def to_persisted_dict(self) -> dict[str, Any]:
        return {
            "upstreams": [asdict(u) for u in self.upstreams],
            "watch_endpoint_file": self.watch_endpoint_file,
            "gateway_model_alias": self.gateway_model_alias,
            "gateway_api_key": self.gateway_api_key,
            "reasoning_effort_override": self.reasoning_effort_override,
            "preserve_thinking": self.preserve_thinking,
            "sanitize_qwen_effort": self.sanitize_qwen_effort,
            "pi_models_path": self.pi_models_path,
        }

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "upstreams": [u.to_safe_dict() for u in self.upstreams],
            "watch_endpoint_file": self.watch_endpoint_file,
            "gateway_model_alias": self.gateway_model_alias,
            "reasoning_effort_override": self.reasoning_effort_override,
            "preserve_thinking": self.preserve_thinking,
            "sanitize_qwen_effort": self.sanitize_qwen_effort,
            "pi_models_path": self.pi_models_path or str(default_pi_models_path()),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GatewayConfig":
        raw_ups = data.get("upstreams") or []
        ups: list[UpstreamTarget] = []
        for item in raw_ups:
            if isinstance(item, dict) and item.get("base_url"):
                ups.append(
                    UpstreamTarget(
                        base_url=str(item["base_url"]),
                        api_key=str(item.get("api_key") or ""),
                        model_id=str(item.get("model_id") or "qwen3.8-flash-next"),
                        display_name=str(item.get("display_name") or "Colab A100"),
                        context_window=int(item.get("context_window") or 262_144),
                        preset=str(item.get("preset") or "custom"),
                        mtp=bool(item.get("mtp", False)),
                    )
                )
        return cls(
            upstreams=ups,
            watch_endpoint_file=str(data["watch_endpoint_file"]) if data.get("watch_endpoint_file") else None,
            gateway_model_alias=str(data.get("gateway_model_alias") or DEFAULT_GATEWAY_MODEL_ID),
            gateway_api_key=str(data.get("gateway_api_key") or DEFAULT_GATEWAY_API_KEY),
            reasoning_effort_override=str(data.get("reasoning_effort_override") or "passthrough"),
            preserve_thinking=bool(data.get("preserve_thinking", True)),
            sanitize_qwen_effort=bool(data.get("sanitize_qwen_effort", True)),
            pi_models_path=str(data["pi_models_path"]) if data.get("pi_models_path") else None,
        )


def rewrite_chat_payload(
    payload: dict[str, Any],
    *,
    upstream: UpstreamTarget,
    config: GatewayConfig,
) -> dict[str, Any]:
    """Rewrite model alias and sanitize Qwen3.8 chat_template_kwargs / reasoning_effort."""
    out = dict(payload)
    req_model = str(out.get("model") or "")
    if not req_model or req_model in (config.gateway_model_alias, "default", "auto"):
        out["model"] = upstream.model_id

    kwargs = dict(out.get("chat_template_kwargs") or {})
    if config.preserve_thinking and "preserve_thinking" not in kwargs:
        kwargs["preserve_thinking"] = True

    if config.reasoning_effort_override in SUPPORTED_REASONING_EFFORTS:
        kwargs["reasoning_effort"] = config.reasoning_effort_override
        out.pop("reasoning_effort", None)
    elif config.sanitize_qwen_effort:
        if "reasoning_effort" in out and isinstance(out["reasoning_effort"], str):
            mapped = _EFFORT_SANITIZE_MAP.get(out["reasoning_effort"].strip().lower())
            if mapped:
                kwargs.setdefault("reasoning_effort", mapped)
            out.pop("reasoning_effort", None)
        if "reasoning_effort" in kwargs and isinstance(kwargs["reasoning_effort"], str):
            mapped = _EFFORT_SANITIZE_MAP.get(kwargs["reasoning_effort"].strip().lower())
            if mapped:
                kwargs["reasoning_effort"] = mapped

    if kwargs:
        out["chat_template_kwargs"] = kwargs
    return out


class GatewayState:
    """Thread-safe runtime state, upstream selector, Drive endpoint auto-watcher, and request log."""

    def __init__(
        self,
        config: GatewayConfig | None = None,
        *,
        state_path: Path | None = None,
    ) -> None:
        self.state_path = state_path
        if config is not None:
            self.config = config
        elif state_path is not None and state_path.exists():
            try:
                self.config = GatewayConfig.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
            except Exception:
                self.config = GatewayConfig()
        else:
            self.config = GatewayConfig()

        self._lock = threading.Lock()
        self._inflight: dict[int, int] = {}
        self.recent_requests: deque[dict[str, Any]] = deque(maxlen=40)
        self.total_requests: int = 0
        self.active_requests: int = 0
        self.last_watch_mtime: float | None = None
        self.last_watch_status: str = "inactive"
        self.last_updated_utc: str = utc_now_iso()

    def save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.config.to_persisted_dict(), indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.state_path)

    def set_upstreams(self, targets: list[UpstreamTarget]) -> None:
        with self._lock:
            self.config.upstreams = list(targets)
            self._inflight = {i: 0 for i in range(len(targets))}
            self.last_updated_utc = utc_now_iso()
            self.save()

    def connect_from_token(self, token: str) -> UpstreamTarget:
        decoded = decode_connect_token(token)
        target = UpstreamTarget(
            base_url=str(decoded["base_url"]),
            api_key=str(decoded.get("api_key") or ""),
            model_id=str(decoded.get("model_id") or "qwen3.8-flash-next"),
            display_name=str(decoded.get("display_name") or "Colab A100"),
            context_window=int(decoded.get("context_window") or 262_144),
            preset=str(decoded.get("preset") or "live_pi_coding"),
            mtp=bool(decoded.get("mtp", False)),
        )
        self.set_upstreams([target])
        return target

    def update_settings(
        self,
        *,
        reasoning_effort_override: str | None = None,
        preserve_thinking: bool | None = None,
        sanitize_qwen_effort: bool | None = None,
        watch_endpoint_file: str | None = None,
        clear_watch_file: bool = False,
        gateway_model_alias: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if reasoning_effort_override is not None:
                val = reasoning_effort_override.strip().lower()
                if val not in ("passthrough", *SUPPORTED_REASONING_EFFORTS):
                    raise ValueError(f"Unsupported reasoning_effort_override={val!r}")
                self.config.reasoning_effort_override = val
            if preserve_thinking is not None:
                self.config.preserve_thinking = bool(preserve_thinking)
            if sanitize_qwen_effort is not None:
                self.config.sanitize_qwen_effort = bool(sanitize_qwen_effort)
            if clear_watch_file:
                self.config.watch_endpoint_file = None
                self.last_watch_mtime = None
                self.last_watch_status = "inactive"
            elif watch_endpoint_file is not None:
                self.config.watch_endpoint_file = watch_endpoint_file.strip() or None
                self.last_watch_mtime = None
            if gateway_model_alias is not None and gateway_model_alias.strip():
                self.config.gateway_model_alias = gateway_model_alias.strip()
            self.last_updated_utc = utc_now_iso()
            self.save()
            return self.config.to_safe_dict()

    def poll_watched_endpoint_file(self) -> bool:
        """Hot-reload upstream target whenever a synced Drive `live_endpoint.json` updates."""
        with self._lock:
            watch_path_str = self.config.watch_endpoint_file
        if not watch_path_str:
            return False
        path = Path(watch_path_str)
        if not path.exists():
            with self._lock:
                self.last_watch_status = f"waiting_for_file:{path}"
            return False
        try:
            st = path.stat()
            if self.last_watch_mtime is not None and st.st_mtime == self.last_watch_mtime:
                return False
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            with self._lock:
                self.last_watch_status = f"read_error:{exc}"
            return False

        self.last_watch_mtime = st.st_mtime
        if data.get("status") != "ready" or not data.get("effective_base_url"):
            with self._lock:
                self.last_watch_status = f"remote_{data.get('status', 'stopped')}"
                self.config.upstreams = []
                self._inflight = {}
                self.last_updated_utc = utc_now_iso()
            return True

        target = UpstreamTarget(
            base_url=f"{str(data['effective_base_url']).rstrip('/')}/v1",
            api_key=str(data.get("api_key") or ""),
            model_id=str(data.get("model_id") or "qwen3.8-flash-next"),
            display_name=f"{data.get('model_id', 'Colab')} ({data.get('preset', 'live')})",
            context_window=int(data.get("context_window") or 262_144),
            preset=str(data.get("preset") or "live"),
            mtp=bool(data.get("enable_mtp", False)),
        )
        self.set_upstreams([target])
        with self._lock:
            self.last_watch_status = f"synced:{data.get('run_id', 'live')}"
        return True

    def acquire_upstream(self) -> tuple[int, UpstreamTarget, GatewayConfig]:
        with self._lock:
            if not self.config.upstreams:
                raise RuntimeError("No upstream Colab server configured in Gateway")
            candidates = [(self._inflight.get(i, 0), i) for i in range(len(self.config.upstreams))]
            candidates.sort()
            idx = candidates[0][1]
            self._inflight[idx] = self._inflight.get(idx, 0) + 1
            self.total_requests += 1
            self.active_requests += 1
            return idx, self.config.upstreams[idx], self.config

    def release_upstream(self, idx: int, record: dict[str, Any] | None = None) -> None:
        with self._lock:
            if idx in self._inflight:
                self._inflight[idx] = max(0, self._inflight[idx] - 1)
            self.active_requests = max(0, self.active_requests - 1)
            if record is not None:
                self.recent_requests.appendleft(record)


def _open_upstream_connection(
    upstream: UpstreamTarget,
    *,
    timeout: float = 600.0,
) -> tuple[http.client.HTTPConnection, str]:
    origin = upstream.normalized_origin()
    parsed = urlparse(origin)
    host = parsed.hostname or "127.0.0.1"
    if parsed.scheme == "https":
        port = parsed.port or 443
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, parsed.path.rstrip("/")


def probe_upstream_health(upstream: UpstreamTarget, *, timeout: float = 4.0) -> dict[str, Any]:
    t0 = time.monotonic()
    conn, prefix = _open_upstream_connection(upstream, timeout=timeout)
    try:
        headers = {"Accept": "application/json"}
        if upstream.api_key:
            headers["Authorization"] = f"Bearer {upstream.api_key}"
        conn.request("GET", f"{prefix}/health", headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "ok": resp.status == 200,
            "http_status": resp.status,
            "latency_ms": latency_ms,
            "body": raw[:200],
        }
    except Exception as exc:
        return {
            "ok": False,
            "http_status": None,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "error": str(exc),
        }
    finally:
        conn.close()


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>AblitColab Gateway</title>
<style>
  :root {
    --bg: #0b1020; --card: #121a2f; --border: #233055; --text: #e6ecff;
    --muted: #8fa1cc; --accent: #5b8cff; --ok: #2ecc71; --warn: #f39c12; --err: #e74c3c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  .wrap { max-width: 980px; margin: 28px auto; padding: 0 18px; }
  h1 { margin: 0 0 6px; font-size: 1.5rem; }
  .sub { color: var(--muted); font-size: 0.92rem; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }
  .card h2 { margin: 0 0 12px; font-size: 1.05rem; color: #c7d6ff; }
  .pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
  .pill.ok { background: rgba(46,204,113,0.16); color: var(--ok); }
  .pill.err { background: rgba(231,76,60,0.18); color: var(--err); }
  .pill.warn { background: rgba(243,156,18,0.18); color: var(--warn); }
  label { display: block; font-size: 0.84rem; color: var(--muted); margin: 8px 0 4px; }
  input, select, textarea { width: 100%; background: #0a0f1d; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.86rem; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
  button { background: var(--accent); color: #fff; border: none; border-radius: 8px; padding: 9px 14px; font-weight: 600; cursor: pointer; font-size: 0.88rem; }
  button.sec { background: #1e2a4a; color: var(--text); border: 1px solid var(--border); }
  button:hover { filter: brightness(1.08); }
  code { background: #0a0f1d; padding: 2px 6px; border-radius: 5px; font-size: 0.85rem; }
  pre { background: #0a0f1d; border: 1px solid var(--border); border-radius: 8px; padding: 10px; overflow-x: auto; font-size: 0.82rem; white-space: pre-wrap; }
  table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); }
  .msg { margin-top: 8px; font-size: 0.85rem; color: var(--ok); min-height: 18px; }
  .msg.err { color: var(--err); }
</style>
</head>
<body>
<div class="wrap">
  <h1>AblitColab Gateway</h1>
  <div class="sub">Permanent local OpenAI endpoint for Pi &amp; coding agents: <code id="gw-url"></code> &nbsp;·&nbsp; Model ID: <code id="gw-model">ablit-active</code></div>

  <div class="card">
    <h2>Live Status <span id="status-pill" class="pill warn">Checking...</span></h2>
    <div id="status-details" style="font-size:0.88rem;color:var(--muted)"></div>
    <div class="row">
      <button onclick="syncPi(false)">One-Click Sync Pi (models.json)</button>
      <button class="sec" onclick="syncPi(true)">Sync Pi + /thinking Switcher</button>
      <button class="sec" onclick="runSmokeTest()">Test Chat Completion</button>
      <button class="sec" onclick="refreshStatus()">Refresh</button>
    </div>
    <div id="action-msg" class="msg"></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. Quick Connect (Paste from Colab)</h2>
      <label>1-Line Pairing Token (<code>ablit://...</code>)</label>
      <input id="connect-token" placeholder="ablit://eyJ2IjoxLC..." />
      <div class="row">
        <button onclick="connectToken()">Connect Token</button>
        <button class="sec" onclick="connectLocalSsh()">Use Local SSH (:8081)</button>
      </div>
      <hr style="border-color:var(--border);margin:14px 0" />
      <label>Or Manual Upstream URL</label>
      <input id="manual-url" placeholder="https://xxxx.trycloudflare.com/v1" />
      <label>Upstream API Key</label>
      <input id="manual-key" type="password" placeholder="Bearer token from Colab" />
      <label>Upstream Model ID</label>
      <input id="manual-model" value="qwen3.8-flash-next" />
      <div class="row"><button class="sec" onclick="connectManual()">Save Manual Upstream</button></div>
    </div>

    <div class="card">
      <h2>2. Zero-Copy-Paste Watch &amp; Guardrails</h2>
      <label>Auto-Watch Drive Desktop <code>live_endpoint.json</code> Path (optional)</label>
      <input id="watch-path" placeholder="G:\\My Drive\\colab_llm\\live_endpoint.json" />
      <label>Qwen3.8 Reasoning Effort Policy</label>
      <select id="effort-policy">
        <option value="passthrough">Passthrough (sanitize high→xhigh, minimal→low)</option>
        <option value="low">Force low (fastest)</option>
        <option value="medium">Force medium (balanced coding default)</option>
        <option value="xhigh">Force xhigh (deep reasoning)</option>
      </select>
      <label style="display:flex;align-items:center;gap:8px;margin-top:10px;cursor:pointer">
        <input id="preserve-think" type="checkbox" style="width:auto" checked />
        Preserve &lt;think&gt; blocks in KV cache across tool turns
      </label>
      <div class="row"><button onclick="saveSettings()">Save Settings</button></div>
      <div id="settings-msg" class="msg"></div>
    </div>
  </div>

  <div class="card">
    <h2>Recent Requests</h2>
    <table>
      <thead><tr><th>Time (UTC)</th><th>Model</th><th>Status</th><th>Latency</th><th>Upstream</th></tr></thead>
      <tbody id="req-body"><tr><td colspan="5" style="color:var(--muted)">No requests yet.</td></tr></tbody>
    </table>
  </div>
</div>
<script>
const baseOrigin = window.location.origin;
document.getElementById('gw-url').textContent = baseOrigin + '/v1';

async function api(path, body) {
  const opts = body ? { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  return { status: r.status, data: await r.json() };
}

function setMsg(id, text, isErr) {
  const el = document.getElementById(id);
  el.textContent = text;
  el.className = isErr ? 'msg err' : 'msg';
}

async function refreshStatus() {
  try {
    const { data } = await api('/admin/status');
    document.getElementById('gw-model').textContent = data.config.gateway_model_alias;
    const pill = document.getElementById('status-pill');
    const ups = data.upstreams || [];
    if (!ups.length) {
      pill.textContent = 'No Upstream Connected'; pill.className = 'pill warn';
      document.getElementById('status-details').textContent = 'Paste an ablit:// token from Colab or configure a watched live_endpoint.json file.';
    } else {
      const okCount = ups.filter(u => u.health && u.health.ok).length;
      pill.textContent = okCount > 0 ? `Connected (${okCount}/${ups.length} healthy)` : 'Upstream Unreachable';
      pill.className = okCount > 0 ? 'pill ok' : 'pill err';
      document.getElementById('status-details').innerHTML = ups.map(u =>
        `<div><b>${u.display_name}</b> · <code>${u.base_url}</code> · model <code>${u.model_id}</code> · ctx ${u.context_window.toLocaleString()} · latency ${u.health?.latency_ms ?? '?'} ms</div>`
      ).join('') + `<div style="margin-top:4px">Watch: <code>${data.watch_status}</code> · Active: ${data.active_requests} · Total: ${data.total_requests}</div>`;
    }
    if (document.activeElement.id !== 'watch-path') {
      document.getElementById('watch-path').value = data.config.watch_endpoint_file || '';
    }
    document.getElementById('effort-policy').value = data.config.reasoning_effort_override || 'passthrough';
    document.getElementById('preserve-think').checked = !!data.config.preserve_thinking;
    const tb = document.getElementById('req-body');
    if (data.recent_requests && data.recent_requests.length) {
      tb.innerHTML = data.recent_requests.map(r =>
        `<tr><td>${r.timestamp_utc}</td><td><code>${r.model}</code></td><td>${r.status}</td><td>${r.latency_ms} ms</td><td><code>${r.upstream}</code></td></tr>`
      ).join('');
    }
  } catch (e) {
    setMsg('action-msg', 'Status refresh failed: ' + e, true);
  }
}

async function connectToken() {
  const tok = document.getElementById('connect-token').value.trim();
  const { status, data } = await api('/admin/upstream', { connect_token: tok });
  if (status === 200) {
    document.getElementById('connect-token').value = '';
    setMsg('action-msg', 'Connected to ' + data.upstream.base_url, false);
    refreshStatus();
  } else setMsg('action-msg', data.error || 'Connect failed', true);
}

async function connectManual() {
  const { status, data } = await api('/admin/upstream', {
    base_url: document.getElementById('manual-url').value.trim(),
    api_key: document.getElementById('manual-key').value.trim(),
    model_id: document.getElementById('manual-model').value.trim() || 'qwen3.8-flash-next',
  });
  if (status === 200) { setMsg('action-msg', 'Saved upstream ' + data.upstream.base_url, false); refreshStatus(); }
  else setMsg('action-msg', data.error || 'Failed', true);
}

async function connectLocalSsh() {
  const { status, data } = await api('/admin/upstream', {
    base_url: 'http://127.0.0.1:8081/v1',
    api_key: '',
    model_id: 'qwen3.8-flash-next',
    display_name: 'Local SSH Tunnel (:8081)',
  });
  if (status === 200) { setMsg('action-msg', 'Switched to local SSH tunnel http://127.0.0.1:8081/v1', false); refreshStatus(); }
  else setMsg('action-msg', data.error || 'Failed', true);
}

async function saveSettings() {
  const { status, data } = await api('/admin/settings', {
    watch_endpoint_file: document.getElementById('watch-path').value.trim(),
    reasoning_effort_override: document.getElementById('effort-policy').value,
    preserve_thinking: document.getElementById('preserve-think').checked,
  });
  setMsg('settings-msg', status === 200 ? 'Settings saved.' : (data.error || 'Failed'), status !== 200);
  refreshStatus();
}

async function syncPi(withSwitcher) {
  const { status, data } = await api('/admin/sync-pi', { enable_thinking_switcher: withSwitcher });
  if (status === 200) setMsg('action-msg', 'Updated ' + data.path + ' — run /model in Pi and choose AblitColab Gateway!', false);
  else setMsg('action-msg', data.error || 'Pi sync failed', true);
}

async function runSmokeTest() {
  setMsg('action-msg', 'Sending test completion through Gateway...', false);
  const { status, data } = await api('/admin/test', {});
  if (status === 200) setMsg('action-msg', `Smoke OK (${data.latency_ms} ms): ${data.reply}`, false);
  else setMsg('action-msg', data.error || 'Smoke test failed', true);
}

refreshStatus();
setInterval(refreshStatus, 5000);
</script>
</body>
</html>
"""


class AblitGatewayServer:
    """Loopback OpenAI-compatible proxy + local Web Control Panel for configure-and-forget usage."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_GATEWAY_HOST,
        port: int = DEFAULT_GATEWAY_PORT,
        state: GatewayState | None = None,
        state_path: Path | None = None,
        watch_interval_seconds: float = 2.0,
    ) -> None:
        self.host = host
        self.port = port
        self.state = state or GatewayState(state_path=state_path)
        self.watch_interval_seconds = max(0.2, watch_interval_seconds)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._watch_stop = threading.Event()
        self._watch_thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def sync_pi_config(
        self,
        *,
        enable_thinking_switcher: bool = False,
        models_json_path: str | Path | None = None,
    ) -> Path:
        ctx = 262_144
        if self.state.config.upstreams:
            ctx = max(u.context_window for u in self.state.config.upstreams)
        target_path = models_json_path or self.state.config.pi_models_path
        return update_pi_models_json(
            base_url=f"{self.base_url}/v1",
            api_key=self.state.config.gateway_api_key,
            provider_id="ablit-gateway",
            model_id=self.state.config.gateway_model_alias,
            model_name="AblitColab Gateway (Active Colab Model)",
            context_window=ctx,
            max_tokens=16_384,
            enable_thinking_switcher=enable_thinking_switcher,
            models_json_path=target_path,
        )

    def _watch_loop(self) -> None:
        while not self._watch_stop.is_set():
            try:
                self.state.poll_watched_endpoint_file()
            except Exception:
                pass
            self._watch_stop.wait(timeout=self.watch_interval_seconds)

    def start(self) -> str:
        gw = self

        class _GatewayHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, code: int, obj: Any) -> None:
                self._send_bytes(
                    code,
                    json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object")
                return data

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]

                if path in ("/", "/index.html"):
                    self._send_bytes(200, _DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if path == "/health":
                    ups = list(gw.state.config.upstreams)
                    if not ups:
                        self._send_json(200, {"status": "ok", "upstream_configured": False})
                        return
                    h = probe_upstream_health(ups[0], timeout=3.0)
                    self._send_json(
                        200 if h["ok"] else 503,
                        {"status": "ok" if h["ok"] else "degraded", "upstream_configured": True, "upstream_health": h},
                    )
                    return

                if path == "/admin/status":
                    ups_info = []
                    for u in list(gw.state.config.upstreams):
                        entry = u.to_safe_dict()
                        entry["health"] = probe_upstream_health(u, timeout=2.5)
                        ups_info.append(entry)
                    self._send_json(
                        200,
                        {
                            "gateway_url": gw.base_url,
                            "config": gw.state.config.to_safe_dict(),
                            "upstreams": ups_info,
                            "watch_status": gw.state.last_watch_status,
                            "active_requests": gw.state.active_requests,
                            "total_requests": gw.state.total_requests,
                            "recent_requests": list(gw.state.recent_requests),
                        },
                    )
                    return

                if path == "/v1/models":
                    alias = gw.state.config.gateway_model_alias
                    models_list: list[dict[str, Any]] = [
                        {"id": alias, "object": "model", "owned_by": "ablitcolab-gateway"}
                    ]
                    seen = {alias}
                    for u in list(gw.state.config.upstreams):
                        if u.model_id and u.model_id not in seen:
                            models_list.append({"id": u.model_id, "object": "model", "owned_by": "colab-upstream"})
                            seen.add(u.model_id)
                    self._send_json(200, {"object": "list", "data": models_list})
                    return

                self._send_json(404, {"error": f"Not found: {path}"})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]

                # --- Local Admin Endpoints ---
                if path == "/admin/upstream":
                    try:
                        body = self._read_json_body()
                        if body.get("connect_token"):
                            target = gw.state.connect_from_token(str(body["connect_token"]))
                            self._send_json(200, {"ok": True, "upstream": target.to_safe_dict()})
                            return
                        if isinstance(body.get("upstreams"), list):
                            targets = [
                                UpstreamTarget(
                                    base_url=str(u["base_url"]),
                                    api_key=str(u.get("api_key") or ""),
                                    model_id=str(u.get("model_id") or "qwen3.8-flash-next"),
                                    display_name=str(u.get("display_name") or "Colab A100"),
                                    context_window=int(u.get("context_window") or 262_144),
                                    preset=str(u.get("preset") or "custom"),
                                    mtp=bool(u.get("mtp", False)),
                                )
                                for u in body["upstreams"]
                                if isinstance(u, dict) and u.get("base_url")
                            ]
                            gw.state.set_upstreams(targets)
                            self._send_json(200, {"ok": True, "upstreams": [t.to_safe_dict() for t in targets]})
                            return
                        base_url = str(body.get("base_url") or "").strip()
                        if not base_url:
                            self._send_json(400, {"error": "Provide connect_token or base_url"})
                            return
                        target = UpstreamTarget(
                            base_url=base_url,
                            api_key=str(body.get("api_key") or ""),
                            model_id=str(body.get("model_id") or "qwen3.8-flash-next"),
                            display_name=str(body.get("display_name") or "Manual Upstream"),
                            context_window=int(body.get("context_window") or 262_144),
                            preset=str(body.get("preset") or "manual"),
                            mtp=bool(body.get("mtp", False)),
                        )
                        gw.state.set_upstreams([target])
                        self._send_json(200, {"ok": True, "upstream": target.to_safe_dict()})
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                    return

                if path == "/admin/settings":
                    try:
                        body = self._read_json_body()
                        watch = body.get("watch_endpoint_file")
                        updated = gw.state.update_settings(
                            reasoning_effort_override=body.get("reasoning_effort_override"),
                            preserve_thinking=body.get("preserve_thinking"),
                            sanitize_qwen_effort=body.get("sanitize_qwen_effort"),
                            watch_endpoint_file=watch if watch else None,
                            clear_watch_file=(watch == ""),
                            gateway_model_alias=body.get("gateway_model_alias"),
                        )
                        if watch:
                            gw.state.poll_watched_endpoint_file()
                        self._send_json(200, {"ok": True, "config": updated})
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                    return

                if path == "/admin/sync-pi":
                    try:
                        body = self._read_json_body()
                        p = gw.sync_pi_config(
                            enable_thinking_switcher=bool(body.get("enable_thinking_switcher", False)),
                            models_json_path=body.get("models_json_path"),
                        )
                        self._send_json(200, {"ok": True, "path": str(p)})
                    except Exception as exc:
                        self._send_json(500, {"error": str(exc)})
                    return

                if path == "/admin/test":
                    t0 = time.monotonic()
                    try:
                        from ablitcolab.client import LlamaServerClient
                        from ablitcolab.manifest import SamplingConfig

                        cli = LlamaServerClient(gw.base_url, api_key=gw.state.config.gateway_api_key)
                        res = cli.stream_chat_completion(
                            messages=[{"role": "user", "content": "Reply with: GATEWAY_OK"}],
                            max_tokens=32,
                            sampling=SamplingConfig.thinking_defaults(reasoning_effort="low"),
                            model=gw.state.config.gateway_model_alias,
                            timeout_seconds=30.0,
                        )
                        if res.status == "completed":
                            self._send_json(
                                200,
                                {
                                    "ok": True,
                                    "reply": res.content[:200],
                                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                                },
                            )
                        else:
                            self._send_json(502, {"error": res.error or res.status})
                    except Exception as exc:
                        self._send_json(502, {"error": str(exc)})
                    return

                # --- OpenAI-Compatible Proxy Endpoints ---
                if path in ("/v1/chat/completions", "/v1/completions", "/tokenize", "/apply-template"):
                    self._proxy_post(path)
                    return

                self._send_json(404, {"error": f"Not found: {path}"})

            def _proxy_post(self, path: str) -> None:
                t0 = time.monotonic()
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b""
                try:
                    idx, upstream, cfg = gw.state.acquire_upstream()
                except RuntimeError as exc:
                    self._send_json(
                        503,
                        {
                            "error": {
                                "message": (
                                    f"{exc}. Open {gw.base_url} and paste your Colab ablit:// pairing token."
                                ),
                                "type": "gateway_not_connected",
                            }
                        },
                    )
                    return

                req_model = upstream.model_id
                fwd_body = raw_body
                if path == "/v1/chat/completions" and raw_body:
                    try:
                        parsed_body = json.loads(raw_body.decode("utf-8"))
                        if isinstance(parsed_body, dict):
                            rewritten = rewrite_chat_payload(parsed_body, upstream=upstream, config=cfg)
                            req_model = str(rewritten.get("model") or upstream.model_id)
                            fwd_body = json.dumps(rewritten, ensure_ascii=False).encode("utf-8")
                    except Exception:
                        pass

                conn: http.client.HTTPConnection | None = None
                status_code: int | str = "error"
                try:
                    conn, prefix = _open_upstream_connection(upstream, timeout=600.0)
                    fwd_headers: dict[str, str] = {
                        "Content-Type": "application/json",
                        "Accept": self.headers.get("Accept", "*/*"),
                    }
                    if upstream.api_key:
                        fwd_headers["Authorization"] = f"Bearer {upstream.api_key}"
                    conn.request("POST", f"{prefix}{path}", body=fwd_body, headers=fwd_headers)
                    resp = conn.getresponse()
                    status_code = resp.status
                    content_type = resp.getheader("Content-Type", "application/json")
                    is_stream = "text/event-stream" in content_type.lower()

                    self.send_response(resp.status)
                    self.send_header("Content-Type", content_type)
                    if is_stream:
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.readline()
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    else:
                        data = resp.read()
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    status_code = "client_disconnected"
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                except Exception as exc:
                    status_code = f"502:{type(exc).__name__}"
                    try:
                        self._send_json(502, {"error": {"message": f"Upstream error: {exc}", "type": "bad_gateway"}})
                    except Exception:
                        pass
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    gw.state.release_upstream(
                        idx,
                        record={
                            "timestamp_utc": utc_now_iso(),
                            "path": path,
                            "model": req_model,
                            "status": status_code,
                            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                            "upstream": upstream.base_url,
                        },
                    )

        self._httpd = ThreadingHTTPServer((self.host, self.port), _GatewayHandler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="ablit-gateway-http",
            daemon=True,
        )
        self._thread.start()

        self._watch_stop.clear()
        self.state.poll_watched_endpoint_file()
        self._watch_thread = threading.Thread(
            target=self._watch_loop,
            name="ablit-gateway-watch",
            daemon=True,
        )
        self._watch_thread.start()
        return self.base_url

    def stop(self) -> None:
        self._watch_stop.set()
        if self._watch_thread is not None and self._watch_thread.is_alive():
            self._watch_thread.join(timeout=2.0)
            self._watch_thread = None
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
            self._thread = None


__all__ = [
    "AblitGatewayServer",
    "GatewayConfig",
    "GatewayState",
    "UpstreamTarget",
    "default_gateway_state_path",
    "probe_upstream_health",
    "rewrite_chat_payload",
]
