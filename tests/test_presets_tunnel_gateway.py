"""End-to-end tests for presets, Pi models.json sync, cloudflared live serving, and AblitColab Gateway."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import time
from urllib.parse import urlparse

import pytest

from ablitcolab.cli import main as cli_main
from ablitcolab.client import LlamaServerClient
from ablitcolab.deadline import RuntimeBudget
from ablitcolab.gateway import (
    AblitGatewayServer,
    GatewayState,
    UpstreamTarget,
    rewrite_chat_payload,
)
from ablitcolab.manifest import QWEN27B_MODEL_MANIFEST, SamplingConfig, ServingProfile
from ablitcolab.presets import (
    PRESETS,
    build_pi_powershell_oneliner,
    decode_connect_token,
    encode_connect_token,
    get_preset,
    render_preset_table,
    update_pi_models_json,
)
from ablitcolab.runtime import AblitRunner, ReleaseOutcome, RunConfig
from ablitcolab.server import LlamaServerManager
from ablitcolab.tunnel import (
    LiveEndpointRecord,
    LiveServeSupervisor,
    publish_live_endpoint_file,
)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    parsed = urlparse(url)
    conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 80, timeout=10.0)
    try:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        conn.request(method, parsed.path or "/", body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def test_presets_catalog_and_pi_models_safe_merge(tmp_path: Path, capsys: object) -> None:
    assert "live_pi_coding" in PRESETS
    assert "live_27b_fast" in PRESETS
    assert "live_27b_replicas" in PRESETS
    assert "bench_v3_27b_topology" in PRESETS
    assert QWEN27B_MODEL_MANIFEST.target_total_bytes == 16_547_400_224

    table = render_preset_table()
    assert "live_pi_coding" in table
    assert "live_27b_replicas" in table

    # CLI presets command succeeds
    assert cli_main(["presets"]) == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "live_pi_coding" in out

    # Pairing token round-trip
    tok = encode_connect_token(
        base_url="https://demo.trycloudflare.com/v1",
        api_key="sec_tok_1234567890",
        model_id="qwen3.8-flash-next",
        context_window=262_144,
        preset="live_pi_coding",
        mtp=True,
    )
    assert tok.startswith("ablit://")
    decoded = decode_connect_token(tok)
    assert decoded["base_url"] == "https://demo.trycloudflare.com/v1"
    assert decoded["api_key"] == "sec_tok_1234567890"
    assert decoded["mtp"] is True

    # Safe merge into existing models.json preserves unrelated providers
    pi_file = tmp_path / "models.json"
    pi_file.write_text(
        json.dumps({"providers": {"existing-openai": {"baseUrl": "https://api.openai.com/v1"}}}),
        encoding="utf-8",
    )
    updated = update_pi_models_json(
        base_url="http://127.0.0.1:8787/v1",
        api_key="ablit-local",
        provider_id="ablit-gateway",
        model_id="ablit-active",
        enable_thinking_switcher=True,
        models_json_path=pi_file,
    )
    assert updated == pi_file
    merged = json.loads(pi_file.read_text(encoding="utf-8"))
    assert "existing-openai" in merged["providers"]
    gw_block = merged["providers"]["ablit-gateway"]
    assert gw_block["baseUrl"] == "http://127.0.0.1:8787/v1"
    model_entry = gw_block["models"][0]
    assert model_entry["id"] == "ablit-active"
    assert model_entry["thinkingLevelMap"]["high"] == "xhigh"
    assert model_entry["thinkingLevelMap"]["minimal"] is None
    assert model_entry["compat"]["thinkingFormat"] == "chat-template"

    ps_one = build_pi_powershell_oneliner(
        base_url="https://demo.trycloudflare.com/v1",
        api_key="key123",
    )
    assert "FromBase64String" in ps_one
    assert "Add-Member" in ps_one
    assert "ablit-colab" in ps_one

    # CLI pi-sync merges cleanly
    pi_cli_file = tmp_path / "cli_models.json"
    assert (
        cli_main(
            [
                "pi-sync",
                "--base-url",
                "https://demo.trycloudflare.com/v1",
                "--api-key",
                "cli_key_1",
                "--models-json",
                str(pi_cli_file),
                "--thinking-switcher",
            ]
        )
        == 0
    )
    assert pi_cli_file.exists()

    # Multi-slot + MTP must strictly raise ValueError
    with pytest.raises(ValueError, match="draft-mtp is forbidden with multiple concurrent slots"):
        ServingProfile(n_slots=2, enable_mtp=True)


def test_gateway_sse_proxy_effort_sanitization_and_watched_endpoint(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    upstream_key = "secret_colab_bearer_key_999"
    prof = ServingProfile(
        port=free_port,
        ctx_size=8192,
        model_alias="qwen3.8-flash-next",
        api_key=upstream_key,
        default_reasoning_effort="medium",
    )
    mgr = LlamaServerManager(
        binary_path=mock_llama_binary,
        target_shard1_path=model_dir / manifest.primary_shard.filename,
        profile=prof,
        log_file=tmp_path / "upstream.log",
    )
    gw = AblitGatewayServer(
        host="127.0.0.1",
        port=0,
        state=GatewayState(state_path=tmp_path / "gw_state.json"),
        watch_interval_seconds=0.2,
    )
    try:
        rep = mgr.start()
        assert rep.ready is True
        # Ensure API key was scrubbed from server.log and readiness command!
        assert upstream_key not in " ".join(rep.command)
        assert upstream_key not in (tmp_path / "upstream.log").read_text(encoding="utf-8")

        gw_url = gw.start()

        # 1. Dashboard HTML is served at /
        parsed = urlparse(gw_url)
        conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 80, timeout=5.0)
        conn.request("GET", "/")
        r = conn.getresponse()
        html_body = r.read().decode("utf-8")
        conn.close()
        assert r.status == 200
        assert "AblitColab Gateway" in html_body

        # 2. Pair via 1-line ablit:// token over /admin/upstream
        tok = encode_connect_token(
            base_url=f"{prof.base_url}/v1",
            api_key=upstream_key,
            model_id="qwen3.8-flash-next",
            context_window=8192,
            preset="live_pi_coding",
            mtp=False,
        )
        st, body = _http_json(f"{gw_url}/admin/upstream", "POST", {"connect_token": tok})
        assert st == 200
        assert body["ok"] is True

        # 3. Verify /admin/sync-pi writes models.json cleanly
        pi_path = tmp_path / "pi_models.json"
        st, sync_res = _http_json(
            f"{gw_url}/admin/sync-pi",
            "POST",
            {"enable_thinking_switcher": True, "models_json_path": str(pi_path)},
        )
        assert st == 200 and sync_res["ok"] is True
        assert pi_path.exists()

        # 4. Stream chat completion through Gateway using alias `ablit-active`
        gw_client = LlamaServerClient(gw_url, api_key="ablit-local")
        res = gw_client.stream_chat_completion(
            messages=[{"role": "user", "content": "Reply with: GATEWAY_STREAM_42"}],
            max_tokens=64,
            sampling=SamplingConfig.thinking_defaults(reasoning_effort="low"),
            model="ablit-active",
            timeout_seconds=15.0,
        )
        assert res.status == "completed"
        assert "GATEWAY_STREAM_42" in res.content

        # 5. Qwen3.8 effort sanitization: send unsupported reasoning_effort="high" raw -> Gateway
        # maps it to chat_template_kwargs.reasoning_effort="xhigh" so upstream mock returns HTTP 200!
        rewritten = rewrite_chat_payload(
            {"model": "ablit-active", "reasoning_effort": "high", "messages": []},
            upstream=gw.state.config.upstreams[0],
            config=gw.state.config,
        )
        assert rewritten["model"] == "qwen3.8-flash-next"
        assert "reasoning_effort" not in rewritten
        assert rewritten["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
        assert rewritten["chat_template_kwargs"]["preserve_thinking"] is True

        # Send raw HTTP request with reasoning_effort="high" to prove real end-to-end sanitization
        conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 80, timeout=10.0)
        raw_req = json.dumps(
            {
                "model": "ablit-active",
                "stream": True,
                "reasoning_effort": "high",
                "messages": [{"role": "user", "content": "Reply with: SANITIZED_OK"}],
            }
        ).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body=raw_req, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        sse_data = resp.read().decode("utf-8")
        conn.close()
        assert resp.status == 200
        assert "SANITIZED_OK" in sse_data

        # 6. Auto-watch live_endpoint.json hot-reload & clear on stopped
        ep_file = tmp_path / "live_endpoint.json"
        publish_live_endpoint_file(
            ep_file,
            LiveEndpointRecord(
                status="ready",
                run_id="serve_test_1",
                preset="live_pi_coding",
                exposure="local_ssh",
                local_base_url=prof.base_url,
                public_base_url=None,
                effective_base_url=prof.base_url,
                model_id="qwen3.8-flash-next",
                context_window=8192,
                n_slots=1,
                replica_count=1,
                enable_mtp=False,
                updated_at_utc="2026-11-30T15:00:00+00:00",
                api_key=upstream_key,
            ),
        )
        st, _ = _http_json(f"{gw_url}/admin/settings", "POST", {"watch_endpoint_file": str(ep_file)})
        assert st == 200
        time.sleep(0.35)
        st, st_doc = _http_json(f"{gw_url}/admin/status")
        assert st == 200
        assert st_doc["watch_status"].startswith("synced:serve_test_1")
        assert st_doc["upstreams"][0]["health"]["ok"] is True

        # 7. Built-in /admin/test smoke button works end-to-end
        st, test_doc = _http_json(f"{gw_url}/admin/test", "POST", {})
        assert st == 200
        assert test_doc["ok"] is True
        assert "GATEWAY_OK" in test_doc["reply"]
    finally:
        gw.stop()
        mgr.stop()


def test_live_serve_mode_idle_auto_shutdown_and_endpoint_wipe(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    free_port: int,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    drive_root = tmp_path / "drive_live"
    releases: list[str] = []

    class _FakeTunnel:
        def __init__(self, target_url: str) -> None:
            self.target_url = target_url
            self.stopped = False

        def start(self, *, timeout_seconds: float = 10.0) -> str:
            return "https://fake-unit-test.trycloudflare.com"

        def stop(self, *, timeout_seconds: float = 5.0) -> None:
            self.stopped = True

    created_tunnels: list[_FakeTunnel] = []

    def _tunnel_factory(target_url: str) -> _FakeTunnel:
        t = _FakeTunnel(target_url)
        created_tunnels.append(t)
        return t

    cfg = RunConfig(
        mode="serve",
        preset_name="live_pi_coding",
        exposure="cloudflared",
        drive_root=drive_root,
        model_dir=model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        profile=ServingProfile(
            port=free_port,
            ctx_size=8192,
            model_alias="qwen3.8-flash-next",
            default_reasoning_effort="medium",
        ),
        require_a100_80gb=False,
        min_host_ram_gib=0.0,
        skip_hub_check=True,
        idle_timeout_seconds=0.4,
        auto_release_runtime=True,
        print_connection_banner=False,
    )
    runner = AblitRunner(
        cfg,
        release_hook=lambda: (releases.append("released"), ReleaseOutcome(attempted=True, status="dry_run"))[1],
        tunnel_factory=_tunnel_factory,  # type: ignore[arg-type]
    )
    # Use fast polling so idle auto-shutdown triggers promptly in unit tests
    orig_start = LiveServeSupervisor.start

    def _fast_poll_start(self: LiveServeSupervisor):  # type: ignore[no-untyped-def]
        self.poll_interval_seconds = 0.08
        return orig_start(self)

    LiveServeSupervisor.start = _fast_poll_start  # type: ignore[method-assign]
    try:
        summary = runner.run()
    finally:
        LiveServeSupervisor.start = orig_start  # type: ignore[method-assign]

    assert summary["exit_reason"] == "idle_timeout"
    assert len(releases) == 1
    assert len(created_tunnels) == 1 and created_tunnels[0].stopped is True
    # Verify live_endpoint.json was wiped cleanly on shutdown!
    ep_doc = json.loads((drive_root / "live_endpoint.json").read_text(encoding="utf-8"))
    assert ep_doc["status"] == "stopped"
    assert ep_doc["api_key"] is None
    assert ep_doc["reason"] == "idle_timeout"
