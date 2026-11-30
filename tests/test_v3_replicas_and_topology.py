"""End-to-end tests for V3 ReplicaPool, ReplicaRouterServer, and 27B multi-worker topology acceptance."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket

from ablitcolab.client import LlamaServerClient
from ablitcolab.deadline import ComputeUnitTracker, RuntimeBudget
from ablitcolab.manifest import SamplingConfig, ServingProfile
from ablitcolab.replicas import (
    ReplicaPool,
    ReplicaRouterServer,
    run_v3_27b_topology_acceptance,
)


def _alloc_consecutive_ports(count: int = 3) -> int:
    # Find a base port where base..base+count-1 are all free on 127.0.0.1
    for candidate in range(28500, 32000, count + 1):
        socks: list[socket.socket] = []
        ok = True
        try:
            for offset in range(count):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.bind(("127.0.0.1", candidate + offset))
                socks.append(s)
        except OSError:
            ok = False
        finally:
            for s in socks:
                s.close()
        if ok:
            return candidate
    raise RuntimeError("Could not allocate consecutive free ports")


def test_v3_replica_pool_router_least_busy_overlap_and_independent_restart(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    model_path = model_dir / manifest.primary_shard.filename
    base_port = _alloc_consecutive_ports(4)
    router_port = base_port + 3
    api_key = "v3_router_secret_key_77"

    base_prof = ServingProfile(
        port=base_port,
        ctx_size=8192,
        n_slots=1,
        enable_mtp=False,
        model_alias="qwen3.8-27b",
        api_key=api_key,
    )
    pool = ReplicaPool.homogeneous(
        binary_path=mock_llama_binary,
        model_path=model_path,
        base_profile=base_prof,
        replica_count=2,
        log_dir=tmp_path,
        extra_env={"MOCK_LONG_PREFILL_DELAY": "0.35"},
    )
    router = ReplicaRouterServer(
        pool,
        host="127.0.0.1",
        port=router_port,
        api_key=api_key,
        model_alias="qwen3.8-27b",
    )
    try:
        readiness = pool.start_all()
        assert set(readiness.keys()) == {"r0", "r1"}
        assert readiness["r0"].effective_n_ctx_slot == 8192
        assert readiness["r1"].effective_n_ctx_slot == 8192
        pid_r0_before = pool.managers["r0"].pid
        pid_r1_before = pool.managers["r1"].pid
        assert pid_r0_before != pid_r1_before

        router_url = router.start()
        cli = LlamaServerClient(router_url, api_key=api_key)
        status_h, h_body = cli.health()
        assert status_h == 200 and h_body["status"] == "ok"
        assert len(h_body["replicas"]) == 2

        # Send 2 overlapping padded requests through the single router URL -> least-busy fans across r0 & r1!
        sampling = SamplingConfig.thinking_defaults(reasoning_effort="low")
        pad = " ".join(["token_pad"] * 40)

        def _req(tok: str) -> str:
            res = cli.stream_chat_completion(
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"BEGINNING_VERIFICATION_TOKEN={tok}_S {pad} "
                            f"MIDDLE_VERIFICATION_TOKEN={tok}_M END_VERIFICATION_TOKEN={tok}_E"
                        ),
                    }
                ],
                max_tokens=64,
                sampling=sampling,
                model="qwen3.8-27b",
                timeout_seconds=15.0,
            )
            assert res.status == "completed"
            return res.content

        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(_req, "REP_ONE")
            f2 = ex.submit(_req, "REP_TWO")
            out1, out2 = f1.result(), f2.result()

        assert "REP_ONE_S" in out1 and "REP_TWO" not in out1
        assert "REP_TWO_S" in out2 and "REP_ONE" not in out2
        assert router.total_requests >= 2

        # Independent restart of r0 leaves r1 PID untouched!
        pool.restart_replica("r0")
        assert pool.managers["r0"].pid != pid_r0_before
        assert pool.managers["r1"].pid == pid_r1_before
    finally:
        router.stop()
        pool.stop_all()


def test_v3_27b_topology_acceptance_compares_1slot_2slot_and_2replicas(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    tmp_path: Path,
) -> None:
    manifest, model_dir = tiny_test_manifest_and_files
    model_path = model_dir / manifest.primary_shard.filename
    base_port = _alloc_consecutive_ports(3)

    report = run_v3_27b_topology_acceptance(
        binary_path=mock_llama_binary,
        model_path=model_path,
        base_profile=ServingProfile(
            port=base_port,
            ctx_size=8192,
            n_slots=1,
            enable_mtp=False,
            model_alias="qwen3.8-27b",
        ),
        budget=RuntimeBudget(total_budget_seconds=180.0, cleanup_reserve_seconds=10.0),
        context_ladder=(8192,),
        log_dir=tmp_path,
        compute_units=ComputeUnitTracker(initial_balance=100.0, displayed_rate_per_hour=11.77),
        short_arrival_delay_seconds=0.1,
        pad_repeats=40,
        extra_env={"MOCK_LONG_PREFILL_DELAY": "0.35"},
    )

    assert report.all_passed is True
    assert report.recommended_topology in ("batched_2slot", "replicas_2proc")
    by_topo = {r.topology: r for r in report.results}
    assert set(by_topo.keys()) == {"sequential_1slot", "batched_2slot", "replicas_2proc"}

    assert by_topo["sequential_1slot"].passed is True
    assert by_topo["batched_2slot"].passed is True
    assert by_topo["batched_2slot"].overlap_confirmed is True
    assert by_topo["batched_2slot"].cross_session_leakage is False
    assert by_topo["batched_2slot"].total_ctx_allocated == 16384  # 2 x 8192 per-worker context!

    assert by_topo["replicas_2proc"].passed is True
    assert by_topo["replicas_2proc"].overlap_confirmed is True
    assert by_topo["replicas_2proc"].cross_session_leakage is False
    assert by_topo["replicas_2proc"].short_job_ttft_seconds is not None
    assert by_topo["replicas_2proc"].jobs_per_cu is not None
    assert report.full_context_capacity_by_topology["batched_2slot"] == 8192
    assert report.full_context_capacity_by_topology["replicas_2proc"] == 8192


def test_ablit_runner_end_to_end_v2_and_v3_modes(
    mock_llama_binary: Path,
    tiny_test_manifest_and_files: tuple,
    tmp_path: Path,
) -> None:
    from ablitcolab.runtime import AblitRunner, ReleaseOutcome, RunConfig

    manifest, model_dir = tiny_test_manifest_and_files
    drive_root = tmp_path / "drive_v2v3"
    src_dir = tmp_path / "sample_src"
    src_dir.mkdir()
    (src_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")

    base_port = _alloc_consecutive_ports(4)
    releases: list[str] = []

    def _rel() -> ReleaseOutcome:
        releases.append("rel")
        return ReleaseOutcome(attempted=True, status="dry_run")

    # 1. Orchestrator mode via AblitRunner
    cfg_orch = RunConfig(
        mode="orchestrator",
        preset_name="orchestrator_review",
        drive_root=drive_root,
        model_dir=model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        profile=ServingProfile(port=base_port, ctx_size=8192),
        require_a100_80gb=False,
        min_host_ram_gib=0.0,
        skip_hub_check=True,
        auto_release_runtime=True,
        orchestrator_source_paths=(str(src_dir),),
        orchestrator_workflow_id="runner_orch_01",
    )
    sum_orch = AblitRunner(cfg_orch, release_hook=_rel).run()
    assert sum_orch["exit_reason"] == "completed"
    assert sum_orch["mode_result"]["findings"]
    assert Path(sum_orch["mode_result"]["report_path"]).exists()

    # 2. V3 27B topology acceptance mode via AblitRunner
    cfg_v3 = RunConfig(
        mode="v3_27b_acceptance",
        preset_name="bench_v3_27b_topology",
        drive_root=drive_root,
        model_dir=model_dir,
        llama_server_path=mock_llama_binary,
        manifest=manifest,
        profile=ServingProfile(port=base_port, ctx_size=8192),
        require_a100_80gb=False,
        min_host_ram_gib=0.0,
        skip_hub_check=True,
        auto_release_runtime=True,
        v3_context_ladder=(8192,),
    )
    sum_v3 = AblitRunner(cfg_v3, release_hook=_rel).run()
    assert sum_v3["exit_reason"] == "v3_acceptance_passed"
    assert sum_v3["mode_result"]["recommended_topology"] in ("batched_2slot", "replicas_2proc")
    assert len(releases) == 2

