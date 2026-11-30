"""Command-line interface for AblitColab V1-V3, Set-and-Forget Presets, and Local Gateway."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import webbrowser

from ablitcolab.client import LlamaServerClient
from ablitcolab.gateway import (
    AblitGatewayServer,
    GatewayState,
    UpstreamTarget,
    default_gateway_state_path,
)
from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    MODEL_MANIFESTS,
    ServingProfile,
)
from ablitcolab.orchestrator import (
    OrchestratorBudget,
    ReviewOrchestrator,
    SourceSnapshot,
    make_http_worker,
)
from ablitcolab.preflight import build_pinned_llama_server
from ablitcolab.presets import (
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_PORT,
    PRESETS,
    render_preset_table,
    update_pi_models_json,
)
from ablitcolab.runtime import AblitRunner, RunConfig, VALID_MODES
from ablitcolab.storage import StorageLayout
from ablitcolab.subagent import (
    GoogleDriveRestV3Backend,
    LocalFilesystemMailboxBackend,
    MailboxFolders,
    SubagentClient,
)


_OK_EXIT_REASONS = {
    "setup_passed",
    "completed",
    "empty_batch",
    "preflight_passed",
    "qualified",
    "acceptance_passed",
    "experiments_passed",
    "v3_acceptance_passed",
    "user_exit",
    "user_stop",
    "user_widget_stop",
    "user_interrupt",
    "exited",
    "idle_timeout",
    "warm_idle_exit",
    "stop_requested",
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ablitcolab",
        description="AblitColab V1-V3 — Set-and-forget Colab A100 inference engine & local Gateway",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. List presets
    pres_p = sub.add_parser("presets", help="Show goal-oriented presets and when to pick each")
    pres_p.add_argument("--json", action="store_true", dest="as_json", help="Emit preset catalog as JSON")

    # 2. One-command preset launcher
    launch_p = sub.add_parser("launch", help="Launch a set-and-forget workflow preset")
    launch_p.add_argument("--preset", required=True, choices=list(PRESETS.keys()))
    launch_p.add_argument("--drive-root", default="/content/drive/MyDrive/colab_llm")
    launch_p.add_argument("--model-root", default="/content/models")
    launch_p.add_argument("--llama-server", default="/content/bin/llama-server")
    launch_p.add_argument("--exposure", choices=["cloudflared", "local_ssh", "none"], default=None)
    launch_p.add_argument("--reasoning-effort", choices=["preset_default", "low", "medium", "xhigh"], default="preset_default")
    launch_p.add_argument("--port", type=int, default=8081)
    launch_p.add_argument("--router-port", type=int, default=8089)
    launch_p.add_argument("--ctx-size", type=int, default=None)
    launch_p.add_argument("--budget-hours", type=float, default=None)
    launch_p.add_argument("--idle-minutes", type=float, default=None)
    launch_p.add_argument("--no-auto-build", action="store_true")
    launch_p.add_argument("--no-require-a100", action="store_true")
    launch_p.add_argument("--no-auto-release", action="store_true")
    launch_p.add_argument("--api-key", default=None)
    launch_p.add_argument("--v3-ctx-ladder", default="65536", help="Comma-separated per-worker ctx sizes for V3")
    launch_p.add_argument("--source", action="append", default=[], help="Source paths for orchestrator preset")
    launch_p.add_argument("--test-output", default=None, help="Optional test log path for orchestrator preset")

    # 3. Local PC Gateway (permanent fixed endpoint + Web Control Panel for Pi)
    gw_p = sub.add_parser(
        "gateway",
        help="Run the local PC OpenAI Gateway + Web UI (configure Pi once against http://127.0.0.1:8787/v1)",
    )
    gw_p.add_argument("--host", default=DEFAULT_GATEWAY_HOST)
    gw_p.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    gw_p.add_argument("--state-file", default=str(default_gateway_state_path()))
    gw_p.add_argument("--connect", default=None, help="Optional 1-line ablit:// pairing token from Colab")
    gw_p.add_argument("--upstream-url", default=None, help="Optional manual upstream URL (e.g. http://127.0.0.1:8081/v1)")
    gw_p.add_argument("--upstream-api-key", default="")
    gw_p.add_argument("--upstream-model", default="qwen3.8-flash-next")
    gw_p.add_argument("--watch-endpoint-file", default=None, help="Auto-watch synced Drive live_endpoint.json")
    gw_p.add_argument("--effort", choices=["passthrough", "low", "medium", "xhigh"], default=None)
    gw_p.add_argument("--sync-pi", action="store_true", help="Write/update ~/.pi/agent/models.json to point at Gateway")
    gw_p.add_argument("--thinking-switcher", action="store_true", help="Map Pi /thinking levels to Qwen3.8 low/medium/xhigh")
    gw_p.add_argument("--pi-models-path", default=None)
    gw_p.add_argument("--open-browser", action="store_true", help="Open the Gateway Web Control Panel in your browser")

    # 4. Direct Pi models.json updater
    pi_p = sub.add_parser("pi-sync", help="Safely merge an AblitColab provider into ~/.pi/agent/models.json")
    pi_p.add_argument("--base-url", required=True)
    pi_p.add_argument("--api-key", required=True)
    pi_p.add_argument("--provider-id", default="ablit-colab")
    pi_p.add_argument("--model-id", default="qwen3.8-flash-next")
    pi_p.add_argument("--model-name", default="Qwen3.8-Flash-Next (Colab A100)")
    pi_p.add_argument("--context-window", type=int, default=262_144)
    pi_p.add_argument("--max-tokens", type=int, default=16_384)
    pi_p.add_argument("--thinking-switcher", action="store_true")
    pi_p.add_argument("--models-json", default=None)

    # 5. V2 Sub-Agent client (local submission)
    sub_p = sub.add_parser("subagent-submit", help="Submit a read-only V2 sub-agent job and await verified result")
    sub_p.add_argument("--mailbox-dir", default=None, help="Local mailbox root (or omit to use Drive REST v3)")
    sub_p.add_argument("--requests-folder-id", default=None)
    sub_p.add_argument("--results-folder-id", default=None)
    sub_p.add_argument("--heartbeats-folder-id", default=None)
    sub_p.add_argument("--control-folder-id", default=None)
    sub_p.add_argument("--drive-id", default=None)
    sub_p.add_argument("--job-id", required=True)
    sub_p.add_argument("--prompt", required=True)
    sub_p.add_argument("--max-tokens", type=int, default=2048)
    sub_p.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "xhigh"])
    sub_p.add_argument("--timeout-seconds", type=float, default=180.0)
    sub_p.add_argument("--no-require-live-worker", action="store_true")

    # 6. V2 Standalone Checkpointed Review Orchestrator (runs from local PC against Gateway or Colab URL)
    orch_p = sub.add_parser(
        "orchestrate",
        help="Run or resume the V2 checkpointed review orchestrator from your PC against any OpenAI endpoint",
    )
    orch_p.add_argument("--workflow-id", required=True)
    orch_p.add_argument("--checkpoint-dir", required=True)
    orch_p.add_argument("--source", action="append", required=True, help="File or directory path(s) to snapshot & review")
    orch_p.add_argument("--test-output", default=None, help="Optional test log file to correlate against findings")
    orch_p.add_argument("--base-url", default=f"http://{DEFAULT_GATEWAY_HOST}:{DEFAULT_GATEWAY_PORT}/v1")
    orch_p.add_argument("--api-key", default="ablit-local")
    orch_p.add_argument("--model", default="ablit-active")
    orch_p.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "xhigh"])
    orch_p.add_argument("--max-turns", type=int, default=32)
    orch_p.add_argument("--max-wall-seconds", type=float, default=1800.0)

    # 7. Low-level run command (all V1/V2/V3 modes, 100% V1 backward compatible)
    run_p = sub.add_parser("run", help="Run a specific engine mode directly")
    run_p.add_argument("--mode", required=True, choices=list(VALID_MODES))
    run_p.add_argument("--drive-root", default="/content/drive/MyDrive/colab_llm")
    run_p.add_argument("--model-dir", default="/content/models/qwen3.8-flash-next-iq4xs")
    run_p.add_argument("--llama-server", default="/content/bin/llama-server")
    run_p.add_argument("--ctx-size", type=int, default=262_144)
    run_p.add_argument("--n-slots", type=int, default=1)
    run_p.add_argument("--cache-type-k", default="f16")
    run_p.add_argument("--cache-type-v", default="f16")
    run_p.add_argument("--enable-mtp", action="store_true")
    run_p.add_argument("--spec-draft-n-max", type=int, default=2)
    run_p.add_argument("--port", type=int, default=8081)
    run_p.add_argument("--exposure", choices=["cloudflared", "local_ssh", "none"], default="none")
    run_p.add_argument("--budget-hours", type=float, default=2.0)
    run_p.add_argument("--cleanup-reserve-minutes", type=float, default=5.0)
    run_p.add_argument("--auto-build-server", action="store_true")
    run_p.add_argument("--cuda-arch", default="80")
    run_p.add_argument("--no-require-a100", action="store_true")
    run_p.add_argument("--auto-release-runtime", action="store_true")
    run_p.add_argument("--initial-cu", type=float, default=None)
    run_p.add_argument("--cu-rate", type=float, default=None)
    run_p.add_argument("--resume-session", default=None)
    run_p.add_argument("--retry-failed", action="store_true")
    run_p.add_argument("--qual-repeats", type=int, default=3)
    run_p.add_argument("--compare-kv", action="store_true")
    run_p.add_argument("--target-fill-fraction", type=float, default=0.96)

    # 8. Build pinned server command
    bld_p = sub.add_parser("build-server", help="Build & verify pinned CUDA llama-server (b12858 + PR #30592)")
    bld_p.add_argument("--output-dir", default="/content/bin")
    bld_p.add_argument("--drive-cache-dir", default="/content/drive/MyDrive/colab_llm/bin")
    bld_p.add_argument("--cuda-arch", default="80")
    bld_p.add_argument("--jobs", type=int, default=None)

    # 9. Print manifest command
    sub.add_parser("manifest", help="Print pinned V1-V3 model and llama.cpp manifest JSON")

    # 10. Enqueue sample batch job helper
    enq_p = sub.add_parser("enqueue-sample", help="Write a sample nonsensitive batch job into batch/pending/")
    enq_p.add_argument("--drive-root", default="/content/drive/MyDrive/colab_llm")
    enq_p.add_argument("--job-id", default="sample_001")
    enq_p.add_argument("--priority", type=int, default=100)
    enq_p.add_argument("--prompt", default="Summarize the atomic temp-file publish pattern in 3 bullet points.")
    enq_p.add_argument("--max-tokens", type=int, default=1024)
    enq_p.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "xhigh"])

    return p


def _run_cli_session(session: object) -> None:
    from ablitcolab.session import InteractiveSession

    assert isinstance(session, InteractiveSession)
    print(f"Interactive session {session.session_id} ready.")
    print("Commands: /cancel, /reset, /save, /exit (or type a prompt).")
    while not session.is_exited:
        if session.budget.work_deadline_expired():
            print("\n[Deadline reached — exiting session]")
            session.exit(reason="deadline_exceeded")
            break
        if session.is_idle_expired():
            print("\n[Idle timeout reached — exiting session]")
            session.exit(reason="idle_timeout")
            break
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            session.exit(reason="eof_or_interrupt")
            break
        if not line:
            continue
        if line == "/exit":
            session.exit(reason="user_exit")
            break
        if line == "/save":
            res = session.save(export_markdown=True)
            print(f"[saved: { {k: v.status for k, v in res.items()} }]")
            continue
        if line == "/reset":
            new_id = session.reset()
            print(f"[started new session: {new_id}]")
            continue
        if line == "/cancel":
            session.cancel()
            continue

        def _print_delta(kind: str, chunk: str) -> None:
            if kind == "content":
                print(chunk, end="", flush=True)

        print("assistant> ", end="", flush=True)
        turn = session.send(line, on_delta=_print_delta)
        print(f"\n[turn {turn.turn_id}: {turn.status}, finish={turn.finish_reason}]")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "presets":
        if args.as_json:
            print(json.dumps({k: v.to_dict() for k, v in PRESETS.items()}, indent=2))
        else:
            print(render_preset_table())
        return 0

    if args.command == "manifest":
        print(
            json.dumps(
                {
                    "model_manifest": BASELINE_MODEL_MANIFEST.to_dict(include_mtp=True),
                    "models": {k: m.to_dict(include_mtp=True) for k, m in MODEL_MANIFESTS.items()},
                    "llama_cpp_pin": LLAMA_CPP_PIN.to_dict(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "pi-sync":
        out_path = update_pi_models_json(
            base_url=args.base_url,
            api_key=args.api_key,
            provider_id=args.provider_id,
            model_id=args.model_id,
            model_name=args.model_name,
            context_window=args.context_window,
            max_tokens=args.max_tokens,
            enable_thinking_switcher=args.thinking_switcher,
            models_json_path=args.models_json,
        )
        print(json.dumps({"ok": True, "models_json": str(out_path)}, indent=2))
        return 0

    if args.command == "gateway":
        state = GatewayState(state_path=Path(args.state_file))
        if args.connect:
            state.connect_from_token(args.connect)
        elif args.upstream_url:
            state.set_upstreams(
                [
                    UpstreamTarget(
                        base_url=args.upstream_url,
                        api_key=args.upstream_api_key,
                        model_id=args.upstream_model,
                    )
                ]
            )
        if args.watch_endpoint_file or args.effort:
            state.update_settings(
                watch_endpoint_file=args.watch_endpoint_file,
                reasoning_effort_override=args.effort,
            )
        gw = AblitGatewayServer(host=args.host, port=args.port, state=state)
        url = gw.start()
        if args.sync_pi:
            pi_path = gw.sync_pi_config(
                enable_thinking_switcher=args.thinking_switcher,
                models_json_path=args.pi_models_path,
            )
            print(f"Synced Pi models.json at {pi_path} -> {url}/v1 (model={state.config.gateway_model_alias})")
        print(f"AblitColab Gateway running at {url}")
        print(f"  OpenAI Base URL : {url}/v1")
        print(f"  Web Control UI  : {url}/")
        print("Press Ctrl+C to stop.")
        if args.open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            gw.stop()
        return 0

    if args.command == "subagent-submit":
        if args.mailbox_dir:
            mb = LocalFilesystemMailboxBackend(args.mailbox_dir)
            folders = mb.ensure_default_folders()
            backend = mb
        else:
            if not all(
                [
                    args.requests_folder_id,
                    args.results_folder_id,
                    args.heartbeats_folder_id,
                    args.control_folder_id,
                ]
            ):
                parser.error(
                    "Either --mailbox-dir or all four Drive folder IDs (--requests/results/heartbeats/control-folder-id) are required."
                )
            backend = GoogleDriveRestV3Backend.from_secret_or_env(drive_id=args.drive_id)
            folders = MailboxFolders(
                requests_folder_id=args.requests_folder_id,
                results_folder_id=args.results_folder_id,
                heartbeats_folder_id=args.heartbeats_folder_id,
                control_folder_id=args.control_folder_id,
            )
        client = SubagentClient(backend=backend, folders=folders)
        res = client.submit_and_wait(
            job_id=args.job_id,
            messages=[{"role": "user", "content": args.prompt}],
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            timeout_seconds=args.timeout_seconds,
            require_live_worker=not args.no_require_live_worker,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") == "completed" else 1

    if args.command == "orchestrate":
        snap = SourceSnapshot.from_paths(
            source_paths=args.source,
            test_results_path=args.test_output,
        )
        cli = LlamaServerClient(args.base_url, api_key=args.api_key)
        orch = ReviewOrchestrator(
            workflow_id=args.workflow_id,
            checkpoint_dir=args.checkpoint_dir,
            worker=make_http_worker(cli, model=args.model),
            budget=OrchestratorBudget(
                max_turns=args.max_turns,
                max_wall_seconds=args.max_wall_seconds,
            ),
            reasoning_effort=args.reasoning_effort,
        )
        state = orch.run(snap)
        print(json.dumps(state, indent=2))
        return 0 if state.get("status") == "completed" else 1

    if args.command == "build-server":
        path = build_pinned_llama_server(
            args.output_dir,
            cuda_arch=args.cuda_arch,
            drive_cache_dir=args.drive_cache_dir,
            jobs=args.jobs,
        )
        print(json.dumps({"ok": True, "binary_path": str(path)}, indent=2))
        return 0

    if args.command == "enqueue-sample":
        layout = StorageLayout(args.drive_root)
        layout.ensure_dirs()
        job = {
            "job_id": args.job_id,
            "priority": args.priority,
            "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.max_tokens,
            "timeout_seconds": 300.0,
            "reasoning_effort": args.reasoning_effort,
        }
        target = layout.pending_dir / f"{args.job_id}.json"
        target.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote sample batch job to {target}")
        return 0

    if args.command == "launch":
        ladder = tuple(int(x.strip()) for x in str(args.v3_ctx_ladder).split(",") if x.strip())
        cfg = RunConfig.from_preset(
            args.preset,
            drive_root=args.drive_root,
            model_root=args.model_root,
            llama_server_path=args.llama_server,
            port=args.port,
            router_port=args.router_port,
            exposure=args.exposure,
            reasoning_effort=args.reasoning_effort,
            budget_hours=args.budget_hours,
            idle_timeout_minutes=args.idle_minutes,
            auto_build_server=not args.no_auto_build,
            require_a100_80gb=False if args.no_require_a100 else None,
            auto_release_runtime=False if args.no_auto_release else None,
            ctx_size=args.ctx_size,
            api_key=args.api_key,
            v3_context_ladder=ladder,
            orchestrator_source_paths=tuple(args.source),
            orchestrator_test_results_path=args.test_output,
        )
        runner = AblitRunner(cfg)
        result = runner.run(session_callback=_run_cli_session if cfg.mode == "session" else None)
        print(json.dumps(result, indent=2))
        return 0 if result.get("exit_reason") in _OK_EXIT_REASONS else 1

    if args.command == "run":
        profile = ServingProfile(
            port=args.port,
            ctx_size=args.ctx_size,
            n_slots=args.n_slots,
            cache_type_k=args.cache_type_k,
            cache_type_v=args.cache_type_v,
            enable_mtp=args.enable_mtp,
            spec_draft_n_max=args.spec_draft_n_max,
        )
        cfg = RunConfig(
            mode=args.mode,
            drive_root=Path(args.drive_root),
            model_dir=Path(args.model_dir),
            llama_server_path=Path(args.llama_server),
            profile=profile,
            exposure=args.exposure,
            budget_seconds=args.budget_hours * 3600.0,
            cleanup_reserve_seconds=args.cleanup_reserve_minutes * 60.0,
            auto_build_server=args.auto_build_server,
            cuda_arch=args.cuda_arch,
            require_a100_80gb=not args.no_require_a100,
            auto_release_runtime=args.auto_release_runtime,
            initial_compute_units=args.initial_cu,
            displayed_cu_rate_per_hour=args.cu_rate,
            resume_session_id=args.resume_session,
            retry_failed_batch=args.retry_failed,
            qualification_repeats=args.qual_repeats,
            qualification_compare_kv=args.compare_kv,
            target_fill_fraction=args.target_fill_fraction,
        )
        runner = AblitRunner(cfg)
        result = runner.run(session_callback=_run_cli_session if args.mode == "session" else None)
        print(json.dumps(result, indent=2))
        return 0 if result.get("exit_reason") in _OK_EXIT_REASONS else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
