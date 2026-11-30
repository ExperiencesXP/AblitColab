"""V2-V3 multi-worker 27B topologies: ReplicaPool, least-busy SSE ReplicaRouterServer, and topology acceptance."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse

from ablitcolab.client import CompletionResult, LlamaServerClient
from ablitcolab.deadline import ComputeUnitTracker, RuntimeBudget, utc_now_iso
from ablitcolab.manifest import QUALIFICATION_REASONING_EFFORT, SamplingConfig, ServingProfile
from ablitcolab.metrics import ResourceMonitor
from ablitcolab.server import LlamaServerManager, ServerReadinessReport


@dataclass(frozen=True)
class ReplicaSpec:
    """Configuration for a single independent server process in a V3 ReplicaPool."""

    replica_id: str
    model_path: Path
    profile: ServingProfile
    draft_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "replica_id": self.replica_id,
            "model_path": str(self.model_path),
            "profile": self.profile.to_dict(),
            "draft_path": str(self.draft_path) if self.draft_path is not None else None,
        }


class ReplicaPool:
    """V3 manager for N independent llama-server processes on separate ports and queues."""

    def __init__(
        self,
        *,
        binary_path: str | Path,
        specs: list[ReplicaSpec],
        log_dir: Path | None = None,
        resource_monitor: ResourceMonitor | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        if not specs:
            raise ValueError("ReplicaPool requires at least one ReplicaSpec")
        ports = [s.profile.port for s in specs]
        if len(set(ports)) != len(ports):
            raise ValueError(f"ReplicaPool ports must be distinct, got {ports}")
        self.binary_path = Path(binary_path)
        self.specs = list(specs)
        self.log_dir = log_dir
        self.resource_monitor = resource_monitor
        self.extra_env = dict(extra_env or {})
        self.managers: dict[str, LlamaServerManager] = {}
        self.readiness: dict[str, ServerReadinessReport] = {}
        self._inflight_lock = threading.Lock()
        self._inflight: dict[str, int] = {s.replica_id: 0 for s in specs}

        for spec in self.specs:
            log_file = (
                self.log_dir / f"replica_{spec.replica_id}.log"
                if self.log_dir is not None
                else None
            )
            self.managers[spec.replica_id] = LlamaServerManager(
                binary_path=self.binary_path,
                target_shard1_path=spec.model_path,
                profile=spec.profile,
                draft_path=spec.draft_path if spec.profile.enable_mtp else None,
                log_file=log_file,
                resource_monitor=self.resource_monitor if len(self.managers) == 0 else None,
                extra_env=self.extra_env,
            )

    @classmethod
    def homogeneous(
        cls,
        *,
        binary_path: str | Path,
        model_path: str | Path,
        base_profile: ServingProfile,
        replica_count: int = 2,
        log_dir: Path | None = None,
        resource_monitor: ResourceMonitor | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> "ReplicaPool":
        if replica_count < 1:
            raise ValueError(f"replica_count must be >= 1, got {replica_count}")
        specs: list[ReplicaSpec] = []
        for idx in range(replica_count):
            prof = base_profile.with_changes(
                port=base_profile.port + idx,
                enable_mtp=False,
                n_slots=1,
            )
            specs.append(
                ReplicaSpec(
                    replica_id=f"r{idx}",
                    model_path=Path(model_path),
                    profile=prof,
                )
            )
        return cls(
            binary_path=binary_path,
            specs=specs,
            log_dir=log_dir,
            resource_monitor=resource_monitor,
            extra_env=extra_env,
        )

    def start_all(self, *, budget: RuntimeBudget | None = None) -> dict[str, ServerReadinessReport]:
        """Start replicas sequentially so GPU memory headroom is measured cleanly per replica."""
        started: list[str] = []
        try:
            for spec in self.specs:
                mgr = self.managers[spec.replica_id]
                rep = mgr.start(budget=budget)
                self.readiness[spec.replica_id] = rep
                started.append(spec.replica_id)
                if self.resource_monitor is not None:
                    self.resource_monitor.record_once()
        except Exception:
            self.stop_all(drain_seconds=5.0)
            raise
        return dict(self.readiness)

    def restart_replica(
        self,
        replica_id: str,
        *,
        budget: RuntimeBudget | None = None,
    ) -> ServerReadinessReport:
        """Independently restart one replica without disturbing peer replicas."""
        mgr = self.managers[replica_id]
        mgr.stop(drain_seconds=5.0)
        rep = mgr.start(budget=budget)
        self.readiness[replica_id] = rep
        return rep

    def stop_all(self, *, drain_seconds: float = 10.0) -> None:
        for mgr in self.managers.values():
            try:
                mgr.stop(drain_seconds=drain_seconds)
            except Exception:
                pass

    def acquire_least_busy(self) -> tuple[str, LlamaServerManager]:
        """Pick the running replica with the lowest active in-flight count and increment its lease."""
        with self._inflight_lock:
            candidates = [
                (self._inflight[rid], rid)
                for rid, mgr in self.managers.items()
                if mgr.is_running()
            ]
            if not candidates:
                raise RuntimeError("No running replicas available in ReplicaPool")
            candidates.sort()
            chosen_id = candidates[0][1]
            self._inflight[chosen_id] += 1
            return chosen_id, self.managers[chosen_id]

    def release(self, replica_id: str) -> None:
        with self._inflight_lock:
            if replica_id in self._inflight:
                self._inflight[replica_id] = max(0, self._inflight[replica_id] - 1)

    def snapshot_status(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._inflight_lock:
            inflight_copy = dict(self._inflight)
        for spec in self.specs:
            mgr = self.managers[spec.replica_id]
            out.append(
                {
                    "replica_id": spec.replica_id,
                    "base_url": spec.profile.base_url,
                    "running": mgr.is_running(),
                    "pid": mgr.pid,
                    "inflight": inflight_copy.get(spec.replica_id, 0),
                    "ctx_size_per_slot": spec.profile.ctx_size,
                    "n_slots": spec.profile.n_slots,
                }
            )
        return out


class ReplicaRouterServer:
    """Lightweight least-busy OpenAI-compatible HTTP/SSE proxy fronting a V3 ReplicaPool."""

    def __init__(
        self,
        pool: ReplicaPool,
        *,
        host: str = "127.0.0.1",
        port: int = 8089,
        api_key: str | None = None,
        model_alias: str | None = None,
    ) -> None:
        self.pool = pool
        self.host = host
        self.port = port
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.model_alias = model_alias
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.active_requests: int = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> str:
        router = self

        class _RouterHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _check_auth(self) -> bool:
                if not router.api_key:
                    return True
                auth = self.headers.get("Authorization", "")
                if auth == f"Bearer {router.api_key}":
                    return True
                payload = json.dumps({"error": {"message": "Unauthorized", "type": "auth_error"}}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                return False

            def _send_json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    if not self._check_auth():
                        return
                    status_list = router.pool.snapshot_status()
                    healthy = any(r["running"] for r in status_list)
                    self._send_json(
                        200 if healthy else 503,
                        {
                            "status": "ok" if healthy else "error",
                            "replicas": status_list,
                            "active_requests": router.active_requests,
                            "total_requests": router.total_requests,
                        },
                    )
                    return

                if not self._check_auth():
                    return

                if path == "/v1/models":
                    models_out: list[dict[str, Any]] = []
                    seen: set[str] = set()
                    if router.model_alias:
                        models_out.append({"id": router.model_alias, "object": "model", "owned_by": "ablitcolab"})
                        seen.add(router.model_alias)
                    for spec in router.pool.specs:
                        mgr = router.pool.managers[spec.replica_id]
                        if not mgr.is_running():
                            continue
                        try:
                            resp = mgr.client.models(timeout=5.0)
                            for entry in resp.get("data") or []:
                                mid = str(entry.get("id", ""))
                                if mid and mid not in seen:
                                    models_out.append(entry)
                                    seen.add(mid)
                        except Exception:
                            pass
                    self._send_json(200, {"object": "list", "data": models_out})
                    return

                if path == "/slots":
                    all_slots: list[dict[str, Any]] = []
                    for spec in router.pool.specs:
                        mgr = router.pool.managers[spec.replica_id]
                        if not mgr.is_running():
                            continue
                        try:
                            for slot in mgr.client.slots(timeout=3.0):
                                tagged = dict(slot)
                                tagged["replica_id"] = spec.replica_id
                                all_slots.append(tagged)
                        except Exception:
                            pass
                    self._send_json(200, all_slots)
                    return

                if path == "/metrics":
                    with router._lock:
                        lines = [
                            f"llamacpp:requests_processing {router.active_requests}",
                            f"ablitcolab:router_requests_total {router.total_requests}",
                        ]
                    payload = ("\n".join(lines) + "\n").encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                self._send_json(404, {"error": f"Not found: {path}"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_auth():
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b""
                replica_id: str | None = None
                conn: http.client.HTTPConnection | None = None
                with router._lock:
                    router.total_requests += 1
                    router.active_requests += 1
                try:
                    replica_id, mgr = router.pool.acquire_least_busy()
                    parsed = urlparse(mgr.profile.base_url)
                    conn = http.client.HTTPConnection(
                        parsed.hostname or "127.0.0.1",
                        parsed.port or 8081,
                        timeout=600.0,
                    )
                    fwd_headers: dict[str, str] = {
                        "Content-Type": self.headers.get("Content-Type", "application/json"),
                        "Accept": self.headers.get("Accept", "*/*"),
                    }
                    if mgr.profile.api_key:
                        fwd_headers["Authorization"] = f"Bearer {mgr.profile.api_key}"
                    conn.request("POST", self.path, body=raw_body, headers=fwd_headers)
                    resp = conn.getresponse()

                    content_type = resp.getheader("Content-Type", "application/json")
                    is_stream = "text/event-stream" in content_type.lower()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("X-Ablit-Replica", replica_id)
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
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                except Exception as exc:
                    try:
                        self._send_json(502, {"error": f"Upstream replica error: {exc}"})
                    except Exception:
                        pass
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    if replica_id is not None:
                        router.pool.release(replica_id)
                    with router._lock:
                        router.active_requests = max(0, router.active_requests - 1)

        self._httpd = ThreadingHTTPServer((self.host, self.port), _RouterHandler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="ablit-replica-router",
            daemon=True,
        )
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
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


@dataclass
class TopologyRunRecord:
    topology: str  # "sequential_1slot" | "batched_2slot" | "replicas_2proc"
    ctx_per_worker: int
    total_ctx_allocated: int
    passed: bool
    overlap_confirmed: bool
    cross_session_leakage: bool
    total_batch_wall_seconds: float
    short_job_ttft_seconds: float | None
    short_job_wall_seconds: float | None
    correct_jobs: int
    total_jobs: int
    jobs_per_cu: float | None
    peak_vram_mib: float | None
    peak_host_ram_mib: float | None
    shared_weights_mib: float | None
    per_request_state_mib: float | None
    jobs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class V3TopologyAcceptanceReport:
    started_at_utc: str
    finished_at_utc: str
    all_passed: bool
    recommended_topology: str | None
    recommendation_reason: str
    context_ladder_tested: list[int]
    results: list[TopologyRunRecord]
    full_context_capacity_by_topology: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "all_passed": self.all_passed,
            "recommended_topology": self.recommended_topology,
            "recommendation_reason": self.recommendation_reason,
            "context_ladder_tested": self.context_ladder_tested,
            "results": [r.to_dict() for r in self.results],
            "full_context_capacity_by_topology": self.full_context_capacity_by_topology,
        }


def _build_review_fixture_messages(
    *,
    fixture_name: str,
    reference_token: str,
    pad_repeats: int = 120,
) -> list[dict[str, Any]]:
    pad = " ".join(["token_pad"] * max(1, pad_repeats))
    return [
        {
            "role": "system",
            "content": "You are a read-only code review worker. Cite exact reference strings faithfully.",
        },
        {
            "role": "user",
            "content": (
                f"Review fixture {fixture_name}.\n"
                f"BEGINNING_VERIFICATION_TOKEN={reference_token}_START\n"
                f"{pad}\n"
                f"MIDDLE_VERIFICATION_TOKEN={reference_token}_MID\n"
                f"{pad}\n"
                f"END_VERIFICATION_TOKEN={reference_token}_END\n"
                "Return BEGINNING, MIDDLE, and END tokens verbatim."
            ),
        },
    ]


def _extract_weight_and_state_mib(readiness_list: list[ServerReadinessReport]) -> tuple[float | None, float | None]:
    weight_total = 0.0
    state_total = 0.0
    saw_weight = False
    saw_state = False
    for rep in readiness_list:
        pl = rep.parsed_logs or {}
        for v in (pl.get("model_buffers_mib") or {}).values():
            if isinstance(v, (int, float)):
                weight_total += float(v)
                saw_weight = True
        for bucket_key in ("attention_kv_buffers_mib", "indexer_kv_buffers_mib", "recurrent_buffers_mib"):
            for v in (pl.get(bucket_key) or {}).values():
                if isinstance(v, (int, float)):
                    state_total += float(v)
                    saw_state = True
    return (round(weight_total, 2) if saw_weight else None, round(state_total, 2) if saw_state else None)


def _execute_mixed_arrival_schedule(
    *,
    clients: list[LlamaServerClient],
    sequential: bool,
    ctx_per_worker: int,
    short_arrival_delay_seconds: float,
    pad_repeats: int,
    budget: RuntimeBudget,
) -> tuple[list[dict[str, Any]], float, bool, bool]:
    """Run 2 independent review fixtures + 1 short job arriving mid-prefill under identical schedules."""
    ref_a = "REF_ALPHA_27B"
    ref_b = "REF_BETA_27B"
    short_tok = "SHORT_ARRIVAL_OK_27B"

    jobs_spec = [
        {
            "job_id": "review_A",
            "delay": 0.0,
            "messages": _build_review_fixture_messages(
                fixture_name="A", reference_token=ref_a, pad_repeats=pad_repeats
            ),
            "expected": [f"{ref_a}_START", f"{ref_a}_MID", f"{ref_a}_END"],
            "forbidden": [ref_b, short_tok],
            "max_tokens": 128,
        },
        {
            "job_id": "review_B",
            "delay": 0.02,
            "messages": _build_review_fixture_messages(
                fixture_name="B", reference_token=ref_b, pad_repeats=pad_repeats
            ),
            "expected": [f"{ref_b}_START", f"{ref_b}_MID", f"{ref_b}_END"],
            "forbidden": [ref_a, short_tok],
            "max_tokens": 128,
        },
        {
            "job_id": "short_interrupt",
            "delay": short_arrival_delay_seconds,
            "messages": [{"role": "user", "content": f"Reply with: {short_tok}"}],
            "expected": [short_tok],
            "forbidden": [ref_a, ref_b],
            "max_tokens": 64,
        },
    ]

    sampling = SamplingConfig.thinking_defaults(reasoning_effort=QUALIFICATION_REASONING_EFFORT)
    t_batch_start = time.monotonic()

    def _run_one(idx: int, spec: dict[str, Any]) -> dict[str, Any]:
        if not sequential and spec["delay"] > 0:
            time.sleep(spec["delay"])
        client = clients[idx % len(clients)]
        t_submit = time.monotonic()
        res: CompletionResult = client.stream_chat_completion(
            messages=spec["messages"],
            max_tokens=int(spec["max_tokens"]),
            sampling=sampling,
            timeout_seconds=min(180.0, max(10.0, budget.remaining_work_seconds())),
            slot_n_ctx=ctx_per_worker,
            validate_prompt_fit=False,
        )
        t_end = time.monotonic()
        text = res.content
        expected_ok = res.status == "completed" and all(tok in text for tok in spec["expected"])
        leaked = any(bad in text or bad in res.reasoning_content for bad in spec["forbidden"])
        return {
            "job_id": spec["job_id"],
            "client_base_url": client.base_url,
            "started_offset_s": round(t_submit - t_batch_start, 4),
            "ended_offset_s": round(t_end - t_batch_start, 4),
            "wall_seconds": round(res.wall_time_seconds, 4),
            "ttft_seconds": round(res.ttft_seconds, 4) if res.ttft_seconds is not None else None,
            "status": res.status,
            "correct": expected_ok and not leaked,
            "leaked": leaked,
            "error": res.error,
        }

    records: list[dict[str, Any]] = []
    if sequential:
        for idx, spec in enumerate(jobs_spec):
            records.append(_run_one(idx, spec))
    else:
        with ThreadPoolExecutor(max_workers=len(jobs_spec)) as pool:
            futs = [pool.submit(_run_one, idx, spec) for idx, spec in enumerate(jobs_spec)]
            for fut in futs:
                records.append(fut.result())

    total_wall = time.monotonic() - t_batch_start
    by_id = {r["job_id"]: r for r in records}
    ra, rb = by_id["review_A"], by_id["review_B"]
    overlap = (
        max(ra["started_offset_s"], rb["started_offset_s"])
        < min(ra["ended_offset_s"], rb["ended_offset_s"])
    )
    any_leak = any(r["leaked"] for r in records)
    return records, total_wall, overlap, any_leak


def run_v3_27b_topology_acceptance(
    *,
    binary_path: str | Path,
    model_path: str | Path,
    base_profile: ServingProfile,
    budget: RuntimeBudget,
    context_ladder: tuple[int, ...] = (65_536,),
    log_dir: Path | None = None,
    resource_monitor: ResourceMonitor | None = None,
    compute_units: ComputeUnitTracker | None = None,
    short_arrival_delay_seconds: float = 0.12,
    pad_repeats: int = 80,
    extra_env: dict[str, str] | None = None,
) -> V3TopologyAcceptanceReport:
    """Compare Qwen3.8-27B sequential 1-slot vs 2-slot continuous batching vs 2 independent replicas.

    MTP is explicitly disabled across all three topologies per Colab-Inference-Design.md.
    """
    started_at = utc_now_iso()
    results: list[TopologyRunRecord] = []
    full_cap: dict[str, int] = {}

    for ctx_per_worker in context_ladder:
        if budget.work_deadline_expired():
            break

        # 1. Sequential 1-slot baseline (MTP disabled)
        for topo_name in ("sequential_1slot", "batched_2slot", "replicas_2proc"):
            if budget.work_deadline_expired():
                break
            mon = resource_monitor or ResourceMonitor(interval_seconds=0.5)
            own_mon = resource_monitor is None
            if own_mon:
                mon.start()
            mgr: LlamaServerManager | None = None
            pool: ReplicaPool | None = None
            try:
                if topo_name == "sequential_1slot":
                    prof = base_profile.with_changes(
                        ctx_size=ctx_per_worker,
                        n_slots=1,
                        enable_mtp=False,
                    )
                    mgr = LlamaServerManager(
                        binary_path=binary_path,
                        target_shard1_path=model_path,
                        profile=prof,
                        log_file=(log_dir / f"v3_{topo_name}_{ctx_per_worker}.log") if log_dir else None,
                        resource_monitor=mon,
                        extra_env=extra_env,
                    )
                    rep = mgr.start(budget=budget)
                    readiness_list = [rep]
                    clients = [mgr.client]
                    total_ctx_alloc = prof.total_ctx_size
                elif topo_name == "batched_2slot":
                    prof = base_profile.with_changes(
                        ctx_size=ctx_per_worker,
                        n_slots=2,
                        enable_mtp=False,
                    )
                    mgr = LlamaServerManager(
                        binary_path=binary_path,
                        target_shard1_path=model_path,
                        profile=prof,
                        log_file=(log_dir / f"v3_{topo_name}_{ctx_per_worker}.log") if log_dir else None,
                        resource_monitor=mon,
                        extra_env=extra_env,
                    )
                    rep = mgr.start(budget=budget)
                    readiness_list = [rep]
                    clients = [mgr.client]
                    total_ctx_alloc = prof.total_ctx_size
                else:
                    pool = ReplicaPool.homogeneous(
                        binary_path=binary_path,
                        model_path=model_path,
                        base_profile=base_profile.with_changes(
                            ctx_size=ctx_per_worker,
                            n_slots=1,
                            enable_mtp=False,
                        ),
                        replica_count=2,
                        log_dir=log_dir,
                        resource_monitor=mon,
                        extra_env=extra_env,
                    )
                    rep_map = pool.start_all(budget=budget)
                    readiness_list = list(rep_map.values())
                    clients = [pool.managers[s.replica_id].client for s in pool.specs]
                    total_ctx_alloc = ctx_per_worker * 2

                jobs, wall_s, overlap, leaked = _execute_mixed_arrival_schedule(
                    clients=clients,
                    sequential=(topo_name == "sequential_1slot"),
                    ctx_per_worker=ctx_per_worker,
                    short_arrival_delay_seconds=short_arrival_delay_seconds,
                    pad_repeats=pad_repeats,
                    budget=budget,
                )
                mon.record_once()
                hwm = mon.summary()
                correct = sum(1 for j in jobs if j["correct"])
                by_id = {j["job_id"]: j for j in jobs}
                short_rec = by_id.get("short_interrupt", {})
                shared_w, state_mib = _extract_weight_and_state_mib(readiness_list)

                jobs_per_cu: float | None = None
                if compute_units is not None and compute_units.displayed_rate_per_hour and wall_s > 0:
                    est_cu = (wall_s / 3600.0) * compute_units.displayed_rate_per_hour
                    if est_cu > 0:
                        jobs_per_cu = round(correct / est_cu, 3)

                need_overlap = topo_name in ("batched_2slot", "replicas_2proc")
                passed = (
                    correct == len(jobs)
                    and not leaked
                    and (overlap if need_overlap else True)
                )
                if passed:
                    full_cap[topo_name] = max(full_cap.get(topo_name, 0), ctx_per_worker)

                results.append(
                    TopologyRunRecord(
                        topology=topo_name,
                        ctx_per_worker=ctx_per_worker,
                        total_ctx_allocated=total_ctx_alloc,
                        passed=passed,
                        overlap_confirmed=overlap,
                        cross_session_leakage=leaked,
                        total_batch_wall_seconds=round(wall_s, 4),
                        short_job_ttft_seconds=short_rec.get("ttft_seconds"),
                        short_job_wall_seconds=short_rec.get("wall_seconds"),
                        correct_jobs=correct,
                        total_jobs=len(jobs),
                        jobs_per_cu=jobs_per_cu,
                        peak_vram_mib=(
                            hwm.get("peak_vram_used_mib")
                            if isinstance(hwm.get("peak_vram_used_mib"), (int, float))
                            else None
                        ),
                        peak_host_ram_mib=(
                            hwm.get("peak_host_ram_used_mib")
                            if isinstance(hwm.get("peak_host_ram_used_mib"), (int, float))
                            else None
                        ),
                        shared_weights_mib=shared_w,
                        per_request_state_mib=state_mib,
                        jobs=jobs,
                    )
                )
            except Exception as exc:
                results.append(
                    TopologyRunRecord(
                        topology=topo_name,
                        ctx_per_worker=ctx_per_worker,
                        total_ctx_allocated=ctx_per_worker * (2 if topo_name != "sequential_1slot" else 1),
                        passed=False,
                        overlap_confirmed=False,
                        cross_session_leakage=False,
                        total_batch_wall_seconds=0.0,
                        short_job_ttft_seconds=None,
                        short_job_wall_seconds=None,
                        correct_jobs=0,
                        total_jobs=3,
                        jobs_per_cu=None,
                        peak_vram_mib=None,
                        peak_host_ram_mib=None,
                        shared_weights_mib=None,
                        per_request_state_mib=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            finally:
                if mgr is not None:
                    mgr.stop(drain_seconds=5.0)
                if pool is not None:
                    pool.stop_all(drain_seconds=5.0)
                if own_mon:
                    mon.stop()

    # Select simplest passing topology at highest tested context (prefer 2-slot shared weights over
    # 2 replicas unless 2-replica substantially improves short-job latency or batched_2slot failed).
    passing = [r for r in results if r.passed]
    recommended: str | None = None
    reason = "No topology passed all correctness and overlap checks."
    if passing:
        max_ctx = max(r.ctx_per_worker for r in passing)
        top_passing = {r.topology: r for r in passing if r.ctx_per_worker == max_ctx}
        if "batched_2slot" in top_passing and "replicas_2proc" in top_passing:
            b = top_passing["batched_2slot"]
            rep_r = top_passing["replicas_2proc"]
            b_ttft = b.short_job_ttft_seconds or b.total_batch_wall_seconds
            r_ttft = rep_r.short_job_ttft_seconds or rep_r.total_batch_wall_seconds
            if r_ttft < b_ttft * 0.75:
                recommended = "replicas_2proc"
                reason = (
                    f"replicas_2proc cut short-job TTFT from {b_ttft:.3f}s to {r_ttft:.3f}s "
                    f"at {max_ctx} tokens/worker (>25% gain justifies duplicated 27B weights)."
                )
            else:
                recommended = "batched_2slot"
                reason = (
                    f"batched_2slot passed with overlap and zero leakage at {max_ctx} tokens/worker "
                    "while sharing one 27B weight copy (simplest passing concurrent topology)."
                )
        elif "batched_2slot" in top_passing:
            recommended = "batched_2slot"
            reason = f"batched_2slot passed at {max_ctx} tokens/worker with shared weights."
        elif "replicas_2proc" in top_passing:
            recommended = "replicas_2proc"
            reason = f"replicas_2proc was the only passing concurrent topology at {max_ctx} tokens/worker."
        else:
            recommended = "sequential_1slot"
            reason = f"Only sequential_1slot passed at {max_ctx} tokens/worker."

    all_passed = all(r.passed for r in results) and bool(results)
    return V3TopologyAcceptanceReport(
        started_at_utc=started_at,
        finished_at_utc=utc_now_iso(),
        all_passed=all_passed,
        recommended_topology=recommended,
        recommendation_reason=reason,
        context_ladder_tested=list(context_ladder),
        results=results,
        full_context_capacity_by_topology=full_cap,
    )


__all__ = [
    "ReplicaPool",
    "ReplicaRouterServer",
    "ReplicaSpec",
    "TopologyRunRecord",
    "V3TopologyAcceptanceReport",
    "run_v3_27b_topology_acceptance",
]
