"""Command-line interface for AblitColab V1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ablitcolab.manifest import (
    BASELINE_MODEL_MANIFEST,
    LLAMA_CPP_PIN,
    ServingProfile,
)
from ablitcolab.preflight import build_pinned_llama_server
from ablitcolab.runtime import RunConfig, V1Runner
from ablitcolab.storage import StorageLayout


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ablitcolab",
        description="AblitColab V1 — Colab A100 inference engine for Qwen3.8-Flash-Next",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # Common run command
    run_p = sub.add_parser("run", help="Run a V1 mode (setup, batch, session, qualify, accept, preflight)")
    run_p.add_argument("--mode", required=True, choices=["setup", "batch", "session", "qualify", "accept", "preflight"])
    run_p.add_argument("--drive-root", default="/content/drive/MyDrive/colab_llm")
    run_p.add_argument("--model-dir", default="/content/models/qwen3.8-flash-next-iq4xs")
    run_p.add_argument("--llama-server", default="/content/bin/llama-server")
    run_p.add_argument("--ctx-size", type=int, default=262_144)
    run_p.add_argument("--cache-type-k", default="f16")
    run_p.add_argument("--cache-type-v", default="f16")
    run_p.add_argument("--enable-mtp", action="store_true")
    run_p.add_argument("--spec-draft-n-max", type=int, default=2)
    run_p.add_argument("--port", type=int, default=8080)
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

    # Build pinned server command
    bld_p = sub.add_parser("build-server", help="Build & verify pinned CUDA llama-server (b12858 + PR #30592)")
    bld_p.add_argument("--output-dir", default="/content/bin")
    bld_p.add_argument("--drive-cache-dir", default="/content/drive/MyDrive/colab_llm/bin")
    bld_p.add_argument("--cuda-arch", default="80")
    bld_p.add_argument("--jobs", type=int, default=None)

    # Print manifest command
    sub.add_parser("manifest", help="Print pinned V1 model and llama.cpp manifest JSON")

    # Enqueue sample batch job helper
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

    if args.command == "manifest":
        print(
            json.dumps(
                {
                    "model_manifest": BASELINE_MODEL_MANIFEST.to_dict(include_mtp=True),
                    "llama_cpp_pin": LLAMA_CPP_PIN.to_dict(),
                },
                indent=2,
            )
        )
        return 0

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

    if args.command == "run":
        profile = ServingProfile(
            port=args.port,
            ctx_size=args.ctx_size,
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
        runner = V1Runner(cfg)
        result = runner.run(session_callback=_run_cli_session if args.mode == "session" else None)
        print(json.dumps(result, indent=2))
        ok_exits = {
            "setup_passed",
            "completed",
            "empty_batch",
            "preflight_passed",
            "qualified",
            "acceptance_passed",
            "user_exit",
            "exited",
            "idle_timeout",
        }
        return 0 if result.get("exit_reason") in ok_exits else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
