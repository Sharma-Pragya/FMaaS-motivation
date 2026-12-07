"""Trace-driven inference client.

Generates requests and sends them directly to device gRPC servers at their
scheduled wall-clock timestamps. No MQTT, no pre-stored trace buffer, no
priority queue needed.

Key design:
  - Trace is generated once upfront (just req_id, task, req_time).
  - warmup() pre-establishes all gRPC connections before the clock starts,
    eliminating the cold-start latency spike at t=0.
  - run(start_epoch) dispatches each request when wall_time >= start_epoch + req_time.
    Routing is resolved lazily via live_plan at dispatch time, so add_task()
    updates are picked up automatically without re-generating trace.
  - Results are returned as a list of tuples (same format as runtime_executor)
    alongside a req_metadata dict for CSV writing.

Usage:
    runner = TraceRunner(live_plan, trace, output_dir)
    await runner.warmup()
    results, req_metadata = await runner.run()
"""

import asyncio
import gc
import json
import os
import statistics
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from torch.utils.data import DataLoader

from site_manager.grpc_client import EdgeRuntimeClient, encode_infer_request
from orchestrator.router import parse_plan

_rng = np.random.default_rng(42)


# ── Dataset / dataloader cache ─────────────────────────────────────────────

_DATA: dict = {}


def _percentile(values: list, q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if q >= 100:
        return float(s[-1])
    k = (len(s) - 1) * (q / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return float(s[f])
    return float(s[f] + (s[c] - s[f]) * (k - f))


def _initialize_data():
    """Load one batch per task into _DATA. Called once before run()."""
    global _DATA
    if _DATA:
        return
    from fmtk.datasetloaders.etth1 import ETTh1Dataset
    from fmtk.datasetloaders.weather import WeatherDataset
    from fmtk.datasetloaders.exchange import ExchangeDataset
    from fmtk.datasetloaders.ecg5000 import ECG5000Dataset
    from fmtk.datasetloaders.uwavegesture import UWaveGestureLibraryALLDataset
    from fmtk.datasetloaders.ppg import PPGDataset
    from fmtk.datasetloaders.ecl import ECLDataset
    from fmtk.datasetloaders.traffic import TrafficDataset
    from fmtk.datasetloaders.vlm_dataset import VLMDataset, vlm_collate_fn
    from fmtk.datasetloaders.nyudepthv2 import NYUDepthV2Dataset
    from fmtk.datasetloaders.voc12 import VOC12Dataset
    from fmtk.datasetloaders.cifar10 import CIFAR10Dataset
    from fmtk.datasetloaders.EuroSAT import EuroSATDataset
    from fmtk.datasetloaders.ShanghaiTech import ShanghaiTechDataset
    from fmtk.tasks.vlm_utils import get_vlm_dataset_config
    from site_manager.config import DATASET_DIR, DEFAULT_BATCH_SIZE

    d = DATASET_DIR
    print(DATASET_DIR)
    cfg = {"batch_size": DEFAULT_BATCH_SIZE, "shuffle": False}
    loaders = {
        "nyudepth":     DataLoader(NYUDepthV2Dataset({"dataset_path": f"{d}/nyu-depth-v2"}, {"task_type": "regression"}, "test"), **cfg),
        "vocseg":       DataLoader(VOC12Dataset({"dataset_path": f"{d}/PASCAL-VOC", "target_size": 224}, {"task_type": "segmentation"}, "test"), **cfg),
        "imgclass10":   DataLoader(CIFAR10Dataset({"dataset_path": f"{d}/CIFAR10", "target_size": 224}, {"task_type": "classification"}, "test"), **cfg),
        "eurosatclass":   DataLoader(EuroSATDataset({"dataset_path": f"{d}/EuroSAT", "target_size": 224}, {"task_type": "classification"}, "test"), **cfg),
        # "crowdcount":     DataLoader(ShanghaiTechDataset({"dataset_path": f"{d}/ShanghaiTech", "part": "A", "target_size": 224}, {"task_type": "regression"}, "test"), **cfg),
        "ecgclass":     DataLoader(ECG5000Dataset({"dataset_path": f"{d}/ECG5000","seq_len": 512}, {"task_type": "classification"}, "test"), **cfg),
        "heartrate":    DataLoader(PPGDataset({"dataset_path": f"{d}/PPG-data","seq_len": 512,"num_channels":1}, {"task_type": "regression", "label": "hr"}, "test"), **cfg),
        "diasbp":       DataLoader(PPGDataset({"dataset_path": f"{d}/PPG-data","seq_len": 512,"num_channels":1}, {"task_type": "regression", "label": "diasbp"}, "test"), **cfg),
        "sysbp":        DataLoader(PPGDataset({"dataset_path": f"{d}/PPG-data","seq_len": 512,"num_channels":1}, {"task_type": "regression", "label": "sysbp"}, "test"), **cfg),
        "gestureclass": DataLoader(UWaveGestureLibraryALLDataset({"dataset_path": f"{d}/UWaveGestureLibraryAll", "seq_len": 512}, {"task_type": "classification"}, "test"), **cfg),
        "etth1fore":    DataLoader(ETTh1Dataset({"dataset_path": f"{d}/ETTh1", "seq_len": 512}, {"task_type": "forecasting"}, "test"), **cfg),
        "weatherfore":  DataLoader(WeatherDataset({"dataset_path": f"{d}/Weather","seq_len": 512}, {"task_type": "forecasting"}, "test"), **cfg),
        "trafficfore":  DataLoader(TrafficDataset({"dataset_path": f"{d}/Traffic","seq_len": 512}, {"task_type": "forecasting"}, "test"), **cfg),
        "eclfore":      DataLoader(ECLDataset({"dataset_path": f"{d}/ElectricityLoad-data","seq_len": 512}, {"task_type": "forecasting"}, "test"), **cfg),
        "exchangefore": DataLoader(ExchangeDataset({"dataset_path": f"{d}/Exchange","seq_len": 512}, {"task_type": "forecasting"}, "test"), **cfg),
    }
    #shape of different datasets:
    print("Dataset shapes:")
    for task, loader in loaders.items():
        batch = next(iter(loader))
        print(f"  {task}: " + ", ".join(f"{k}={v.shape if hasattr(v, 'shape') else type(v)}" for k, v in batch.items()))
        
    # # VLM tasks use a separate dataset loader and collate function
    # # Task name prefix "vlm_" maps to the sub-task name in TASK_REGISTRY
    # _VLM_TASK_MAP = {
    #     "vlm_ocr":     "ocr",
    #     "vlm_traffic": "traffic",
    #     "vlm_vqa":     "vqa",
    # }
    _VLM_TASK_MAP={}
    for task_key, sub_task in _VLM_TASK_MAP.items():
        try:
            dataset_cfg, task_cfg = get_vlm_dataset_config(sub_task)
            ds = VLMDataset(dataset_cfg, task_cfg, split="test")
            loaders[task_key] = DataLoader(ds, batch_size=DEFAULT_BATCH_SIZE, shuffle=False, collate_fn=vlm_collate_fn)
        except Exception as e:
            print(f"[TraceRunner] WARNING: could not load VLM dataset for '{task_key}': {e}")

    # _LLM_TASK_MAP = {
    #     "llm_sst2": ("sst2", "SST2Dataset"),
    #     "llm_ag_news": ("ag_news", "AGNewsDataset"),
    #     "llm_conll2003": ("conll2003", "CoNLL2003Dataset"),
    # }
    _LLM_TASK_MAP={}
    for task_key, (module_name, cls_name) in _LLM_TASK_MAP.items():
        try:
            mod = __import__("fmtk.datasetloaders." + module_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
            ds = cls({}, {}, split='test')
            loaders[task_key] = DataLoader(ds, batch_size=DEFAULT_BATCH_SIZE, shuffle=False)
        except Exception as e:
            print('[TraceRunner] WARNING: could not load LLM dataset for ' + repr(task_key) + ': ' + str(e))
    _DATA = {task: next(iter(loader)) for task, loader in loaders.items()}

    # Load repeated-task aliases from client/repeated_task.py (optional).
    # File contents: a dict literal {pattern: base_task}, where a trailing '*'
    # in pattern means "match any synthetic task with this prefix". Examples:
    #   "ecgclass*": "ecgclass"   ->   ecgclass_a, ecgclass_b, ... reuse ecgclass data
    # Entries without '*' are treated as exact-name aliases.
    _load_repeated_task_aliases()

    print(f"[TraceRunner] Initialized {len(_DATA)} dataloaders.")


# ── Repeated-task aliases ──────────────────────────────────────────────────

# Set of (prefix, base_task) for patterns ending in '*', and exact aliases.
_REPEAT_PREFIX_RULES: list = []
_REPEAT_EXACT_ALIASES: dict = {}


def _load_repeated_task_aliases() -> None:
    """Read client/repeated_task.py as a dict literal and register aliases.

    Missing / empty file is fine. Silently skips unparsable content but logs.
    """
    global _REPEAT_PREFIX_RULES, _REPEAT_EXACT_ALIASES
    import ast
    path = os.path.join(os.path.dirname(__file__), "repeated_task.py")
    if not os.path.isfile(path):
        return
    try:
        with open(path) as f:
            raw = f.read().strip()
        if not raw:
            return
        mapping = ast.literal_eval(raw)
        if not isinstance(mapping, dict):
            print(f"[TraceRunner] repeated_task.py: expected dict, got {type(mapping).__name__}")
            return
    except Exception as e:
        print(f"[TraceRunner] Failed to parse repeated_task.py: {e}")
        return

    prefix_rules: list = []
    exact: dict = {}
    for pat, base in mapping.items():
        if not isinstance(pat, str) or not isinstance(base, str):
            continue
        if pat.endswith("*"):
            prefix_rules.append((pat[:-1], base))
        else:
            exact[pat] = base
    _REPEAT_PREFIX_RULES = prefix_rules
    _REPEAT_EXACT_ALIASES = exact
    if prefix_rules or exact:
        print(f"[TraceRunner] Loaded repeated_task aliases: "
              f"exact={list(exact.keys())} prefixes={[p for p, _ in prefix_rules]}")


def _resolve_data_task(task: str) -> str:
    """Map a (possibly synthetic) task name to a base task present in _DATA."""
    if task in _DATA:
        return task
    if task in _REPEAT_EXACT_ALIASES:
        return _REPEAT_EXACT_ALIASES[task]
    for prefix, base in _REPEAT_PREFIX_RULES:
        if task.startswith(prefix) and base in _DATA:
            return base
    return task


# ── gRPC client cache (per-runner asyncio loop) ────────────────────────────

_CLIENT_CACHE: dict = {}


async def _get_client(url: str, client_key: str = "default") -> Optional[EdgeRuntimeClient]:
    cache_key = (url, client_key)
    if cache_key not in _CLIENT_CACHE:
        client = EdgeRuntimeClient(url)
        try:
            await client.wait_ready()
            _CLIENT_CACHE[cache_key] = client
            print(f"[TraceRunner] Connected to {url} (client_key={client_key})")
        except Exception as e:
            print(f"[TraceRunner] Failed to connect to {url}: {e}")
            return None
    return _CLIENT_CACHE[cache_key]


async def _close_clients():
    for (_, _), client in list(_CLIENT_CACHE.items()):
        try:
            await client.close()
        except Exception:
            pass
    _CLIENT_CACHE.clear()


# ── Per-request send ───────────────────────────────────────────────────────

async def _send_request(req_id, device_url, proto, stub):
    """Send one pre-encoded inference request and return a result tuple.

    proto must already be encoded (encode_infer_request); only req_id is mutated
    here. Timing wraps only the stub.Infer() RPC — encoding is excluded.
    stub is the raw gRPC stub (client._stub) obtained during warmup.
    """
    proto.req_id = req_id
    send_time = time.time()
    try:
        response = await stub.Infer(proto)
    except Exception as e:
        print(f"[TraceRunner] Inference error req {req_id}: {e}")
        return None
    recv_time = time.time()

    if response.status and response.status != "ok":
        return None

    dev_start   = response.start_time_ns   / 1e9
    dev_end     = response.end_time_ns     / 1e9
    proc_time   = response.proc_time_ns    / 1e9
    swap_time   = response.swap_time_ns    / 1e9
    dec_time    = response.decoder_time_ns / 1e9
    gpu_peak_mb = float(response.gpu_alloc_peak_mb or 0.0)

    return (
        req_id, device_url,
        send_time, send_time, dev_start, dev_end, recv_time,
        recv_time - send_time,   # e2e (pure RPC round-trip)
        proc_time, swap_time, dec_time,
        None, None,
        gpu_peak_mb,
    )


# ── TraceRunner ────────────────────────────────────────────────────────────

class TraceRunner:
    """Drives a pre-generated trace against live device servers.

    Args:
        live_plan:  Deployment plan dict (same structure as deployment_plan.json).
                    Updated in-place by add_task() — routing picks up changes automatically.
        trace:      List of request objects or dicts with req_id, task, req_time fields.
        output_dir: Where to write request_latency_results.csv and serving_timing_summary.json.
    """

    def __init__(self, live_plan: dict, trace: list, output_dir: str,
                 pretrace_warmup_secs: float = 0.0, warmup_burst_secs: float = 0.0,
                 warmup_max_batch: int = 0):
        self.live_plan = live_plan
        self.output_dir = output_dir
        self._warmup_max_batch = int(warmup_max_batch)
        self._pretrace_warmup_secs = max(0.0, float(pretrace_warmup_secs))
        self._warmup_burst_secs    = max(0.0, float(warmup_burst_secs))

        # Normalise trace to plain dicts
        self._trace = [
            {"req_id": r.req_id, "task": r.task, "req_time": r.req_time}
            if hasattr(r, "req_id") else dict(r)
            for r in trace
        ]
        # Sort once upfront — no priority queue needed
        self._trace.sort(key=lambda r: r["req_time"])

        self._results: list = []
        self._req_metadata: dict = {}   # req_id → enriched req dict
        self.activation_ready: dict = {}  # task → {t_arrive, t_ready, latency_s}
        self._plan_version: int = 0          # bump when live_plan changes
        self._plan_cache: tuple = (-1, None, None) # (version, task_routes, route_table)
        self._proto_cache: dict = {}         # (task, device_url) → pre-encoded InferRequest proto
        self._stub_cache: dict = {}          # (task, device_url) → raw gRPC stub
        self._dispatch_lag_ms: list = []     # scheduling delay vs target send timestamp

    async def _ensure_proto_stub(self, task: str, device_url: str) -> bool:
        """Build (proto, stub) for a (task, device) pair if missing. Returns True on success.

        Used both in warmup() (eager, all known pairs) and in run() (lazy, when a new
        backbone is added at runtime via add_task and dispatch encounters an unknown pair).
        """
        key = (task, device_url)
        if key in self._proto_cache and key in self._stub_cache:
            return True
        batch = _DATA.get(_resolve_data_task(task))
        if batch is None:
            return False
        if key not in self._proto_cache:
            x    = None if "x" not in batch else (batch["x"] if isinstance(batch["x"], (list, str)) else batch["x"].numpy().astype(np.float32))
            mask = None if "mask" not in batch else batch["mask"].numpy().astype(np.float32)
            q    = batch.get("question")
            self._proto_cache[key] = encode_infer_request(task=task, x=x, mask=mask, question=q)
        if key not in self._stub_cache:
            client = _CLIENT_CACHE.get((device_url, task))
            if client is None:
                client = await _get_client(device_url, client_key=task)
            if client is None:
                return False
            self._stub_cache[key] = client._stub
        return True

    def _refresh_route_cache_if_needed(self):
        if self._plan_version != self._plan_cache[0]:
            task_routes, task_totals = parse_plan(self.live_plan)
            route_table = {}
            for task_name, routes in task_routes.items():
                total = task_totals[task_name]
                probs = np.array([r[3] for r in routes]) / total
                route_table[task_name] = (routes, probs)
            self._plan_cache = (self._plan_version, task_routes, route_table)

    async def _run_pretrace_warmup(self):
        """Replay an initial prefix of the trace before t=0 to warm real traffic paths."""
        if self._pretrace_warmup_secs <= 0:
            return

        warm_reqs = [r for r in self._trace if r["req_time"] <= self._pretrace_warmup_secs]
        if not warm_reqs:
            return

        print(
            f"[TraceRunner] Running pre-trace warmup for {self._pretrace_warmup_secs:.1f}s "
            f"({len(warm_reqs)} requests)..."
        )
        start_epoch = time.time()
        inflight = set()
        max_inflight = 500
        routed_rng = np.random.default_rng(2026)
        warmup_req_id = -1_000_000
        successful = 0

        def _collect_done(task: asyncio.Task):
            nonlocal successful
            inflight.discard(task)
            try:
                result = task.result()
                if result is not None:
                    successful += 1
            except Exception as e:
                print(f"[TraceRunner] Pre-trace warmup task error: {e}")

        self._refresh_route_cache_if_needed()
        route_table = self._plan_cache[2]

        for req in warm_reqs:
            target = start_epoch + req["req_time"]
            now = time.time()
            if target > now:
                await asyncio.sleep(target - now)

            entry = route_table.get(req["task"])
            if entry is None:
                continue
            routes, probs = entry
            idx = int(routed_rng.choice(len(routes), p=probs))
            _, device_url, _, _ = routes[idx]

            key = (req["task"], device_url)
            proto = self._proto_cache.get(key)
            stub  = self._stub_cache.get(key)
            if proto is None or stub is None:
                continue

            while len(inflight) >= max_inflight:
                await asyncio.wait(inflight, return_when=asyncio.FIRST_COMPLETED)

            t = asyncio.create_task(
                _send_request(warmup_req_id, device_url, proto, stub)
            )
            warmup_req_id -= 1
            t.add_done_callback(_collect_done)
            inflight.add(t)

        if inflight:
            await asyncio.wait(inflight)
        print(f"[TraceRunner] Pre-trace warmup complete. {successful}/{len(warm_reqs)} succeeded.")

    # ── add_requests ──────────────────────────────────────────────────────

    def invalidate_plan_cache(self):
        """Call after live_plan is updated (add_task / add_workload) to force
        route_single and parse_plan to re-read the updated plan."""
        self._plan_version += 1

    def add_requests(self, new_trace: list):
        """Add new requests to the trace at runtime (called by add_task / add_workload).

        Thread-safe: appends to _trace and re-sorts. The run() loop will pick
        up the new entries naturally since it iterates over _trace in timestamp order.

        Note: only effective if called before run() has dispatched those timestamps.
        For requests with req_time >= current elapsed, they will be dispatched on time.
        """
        new_reqs = [
            {"req_id": r.req_id, "task": r.task, "req_time": r.req_time}
            if hasattr(r, "req_id") else dict(r)
            for r in new_trace
        ]
        self._trace.extend(new_reqs)
        self._trace.sort(key=lambda r: r["req_time"])
        print(f"[TraceRunner] Added {len(new_reqs)} requests. Total trace: {len(self._trace)}")

    # ── burst warmup ──────────────────────────────────────────────────────

    async def _run_burst_warmup(self):
        """Closed-loop burst to heat GPU clocks and CUDA caches before the trace.

        Runs one concurrent closed-loop sender per (task, device) pair for
        _warmup_burst_secs seconds. Each sender fires the next request immediately
        after the previous one returns, keeping every device maximally busy.

        Uses the same _proto_cache / _stub_cache built in warmup(), so the open-loop
        dispatch reuses the exact same warm gRPC connections — no reconnect overhead.
        """
        if self._warmup_burst_secs <= 0:
            return

        print(f"[TraceRunner] Closed-loop burst warmup for {self._warmup_burst_secs:.1f}s ...")
        t_end = time.time() + self._warmup_burst_secs
        total_reqs = 0

        async def _slot_loop(key: tuple) -> None:
            nonlocal total_reqs
            proto = self._proto_cache[key]
            stub  = self._stub_cache[key]
            req_id = -2_000_000
            while time.time() < t_end:
                try:
                    proto.req_id = req_id
                    await stub.Infer(proto)
                    total_reqs += 1
                except Exception:
                    pass
                req_id -= 1

        await asyncio.gather(*[_slot_loop(k) for k in self._stub_cache], return_exceptions=True)
        print(f"[TraceRunner] Burst warmup done ({total_reqs} requests sent).")

    # ── batch-size warmup ─────────────────────────────────────────────────

    async def _run_batch_size_warmup(self):
        """Run every batch size 1.._warmup_max_batch once on every device.

        cudnn.benchmark autotunes each new input shape on first sight, which
        costs 0.5-2 s on a small TPC partition. A closed-loop warmup only ever
        produces batch 1, so without this the first batch of each larger size
        lands inside the timed trace. Per size b: one request to occupy the
        device, then b at once, so those b queue behind it and run as one batch.
        Tasks sharing a device take turns inside each batch.
        """
        max_b = self._warmup_max_batch
        if max_b <= 1:
            return
        by_dev: Dict[str, list] = {}
        for key in self._stub_cache:
            by_dev.setdefault(key[1], []).append(key)

        def _copy(key, rid):
            p = type(self._proto_cache[key])()
            p.CopyFrom(self._proto_cache[key])
            p.req_id = rid
            return p

        async def _one(key, rid):
            try:
                await self._stub_cache[key].Infer(_copy(key, rid))
            except Exception:
                pass

        async def _device(keys):
            rid = -3_000_000 - 100_000 * list(by_dev).index(keys[0][1])
            for b in range(1, max_b + 1):
                blocker = asyncio.ensure_future(_one(keys[0], rid))
                rid -= 1
                await asyncio.sleep(0)   # let the blocker reach the device first
                jobs = []
                for i in range(b):
                    jobs.append(_one(keys[i % len(keys)], rid))
                    rid -= 1
                await asyncio.gather(blocker, *jobs)

        print(f"[TraceRunner] Batch-size warmup 1..{max_b} on {len(by_dev)} device(s) ...")
        t0 = time.time()
        await asyncio.gather(*[_device(k) for k in by_dev.values()])
        print(f"[TraceRunner] Batch-size warmup done in {time.time() - t0:.1f}s.")

    # ── warmup ────────────────────────────────────────────────────────────

    async def warmup(self):
        """Load datasets and pre-establish gRPC connections to all devices in live_plan.

        Call this before run() so the clock starts with warm channels and data
        already loaded. Both operations happen here so start_epoch is set only
        after all slow one-time work is complete.
        """
        # Load dataloaders first — this can take 1-3 minutes and must complete
        # before start_epoch is set, otherwise all requests arrive "in the past"
        # and the entire trace is dispatched as an instant burst.
        await asyncio.get_event_loop().run_in_executor(None, _initialize_data)

        await _close_clients()

        task_routes, _ = parse_plan(self.live_plan)
        devices = {dev for routes in task_routes.values() for _, dev, _, _ in routes}

        if not devices:
            print("[TraceRunner] WARNING: no devices found in live_plan for warmup.")
            return

        print(f"[TraceRunner] Warming up gRPC connections to {len(devices)} device(s): {sorted(devices)}")
        try:
            trace_tasks = {req["task"] for req in self._trace}
            connect_jobs = []
            for task_name, routes in task_routes.items():
                if task_name not in trace_tasks:
                    continue
                for _, dev, _, _ in routes:
                    connect_jobs.append(_get_client(dev, client_key=task_name))
            await asyncio.wait_for(
                asyncio.gather(*connect_jobs),
                timeout=60.0,
            )
        except asyncio.TimeoutError:
            missing = []
            for task_name, routes in task_routes.items():
                if task_name not in trace_tasks:
                    continue
                for _, dev, _, _ in routes:
                    if (dev, task_name) not in _CLIENT_CACHE:
                        missing.append(f"{dev}[{task_name}]")
            raise RuntimeError(
                f"[TraceRunner] Warmup timed out after 60s. "
                f"These devices did not respond: {missing}. "
                f"Check that device servers started successfully."
            )
        print("[TraceRunner] All gRPC connections ready.")

        # Build proto + stub caches — one encoded InferRequest proto per (task, device).
        # Each (task, device) pair gets its own proto object so concurrent coroutines
        # can safely mutate req_id without sharing state.
        self._proto_cache = {}
        self._stub_cache = {}
        trace_tasks = {req["task"] for req in self._trace}
        task_routes, _ = parse_plan(self.live_plan)
        for task, routes in task_routes.items():
            if task not in trace_tasks:
                continue
            for _, dev, _, _ in routes:
                await self._ensure_proto_stub(task, dev)

        # Model warmup — send one dummy inference per (task, device) to trigger
        # GPU kernel JIT compilation and warm CUDA caches before the clock starts.
        warmup_jobs = []
        warmup_id = -1
        for key, proto in self._proto_cache.items():
            stub = self._stub_cache.get(key)
            if stub is None:
                continue
            warmup_jobs.append(_send_request(warmup_id, key[1], proto, stub))
            warmup_id -= 1

        if warmup_jobs:
            print(f"[TraceRunner] Running model warmup ({len(warmup_jobs)} inferences)...")
            await asyncio.gather(*warmup_jobs, return_exceptions=True)
            print("[TraceRunner] Model warmup complete.")

        await self._run_batch_size_warmup()
        await self._run_burst_warmup()

    # ── run ───────────────────────────────────────────────────────────────

    async def run(self, start_epoch: float = None, duration: float = None) -> tuple:
        """Dispatch all trace requests at their scheduled times.

        Args:
            start_epoch: Wall-clock time for t=0. Defaults to now.
                         Pass a future time to allow a buffer after warmup.
            duration:    Experiment length in seconds. When set, the run loop
                         stays alive until start_epoch+duration even if the
                         trace is temporarily empty (e.g. all tasks are dynamic
                         and add_requests() has not fired yet).

        Returns:
            (results, req_metadata) — same format as runtime_executor.
        """
        if start_epoch is None:
            start_epoch = time.time()
        t_end = (start_epoch + duration) if duration is not None else None

        inflight = set()
        completed: list = []
        req_metadata: dict = {}
        dispatched_idx = 0   # how many requests from _trace we have dispatched
        max_inflight = 500
        self._dispatch_lag_ms = []

        def _collect_done(task: asyncio.Task):
            inflight.discard(task)
            try:
                completed.append(task.result())
            except Exception as e:
                print(f"[TraceRunner] Task error: {e}")
                completed.append(None)

        self._refresh_route_cache_if_needed()

        print(f"[TraceRunner] Starting trace dispatch at epoch={start_epoch:.3f} "
              f"({len(self._trace)} requests)")

        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()

        try:
            while True:
                # Check if there are undispatched requests (add_requests may have added more)
                if dispatched_idx >= len(self._trace):
                    # Nothing left — but wait briefly in case add_requests() adds more.
                    # If duration was given, stay alive until the experiment clock expires.
                    if t_end is not None and time.time() < t_end:
                        await asyncio.sleep(0.05)
                        continue
                    await asyncio.sleep(0.05)
                    if dispatched_idx >= len(self._trace):
                        break   # truly done
                    continue

                # Sleep until the next request is due
                next_req = self._trace[dispatched_idx]
                target = start_epoch + next_req["req_time"]
                now = time.time()
                if target > now:
                    await asyncio.sleep(target - now)

                # Snapshot time once, then collect ALL requests that are due
                dispatch_now = time.time()

                # Refresh routing cache once per dispatch round
                self._refresh_route_cache_if_needed()
                route_table = self._plan_cache[2]

                # Gather all due requests before firing any (open-loop batch dispatch)
                to_fire = []
                while dispatched_idx < len(self._trace):
                    req = self._trace[dispatched_idx]
                    req_target = start_epoch + req["req_time"]
                    if dispatch_now < req_target:
                        break

                    dispatched_idx += 1
                    self._dispatch_lag_ms.append(max(0.0, (dispatch_now - req_target) * 1000.0))

                    entry = route_table.get(req["task"])
                    if entry is None:
                        print(f"[TraceRunner] Skipping req {req['req_id']}: no route for '{req['task']}'")
                        continue
                    routes, probs = entry
                    idx = int(_rng.choice(len(routes), p=probs))
                    site_mgr, device_url, backbone, _ = routes[idx]

                    req_metadata[req["req_id"]] = {
                        **req,
                        "backbone": backbone,
                        "site_manager": site_mgr,
                    }

                    key = (req["task"], device_url)
                    proto = self._proto_cache.get(key)
                    stub  = self._stub_cache.get(key)
                    if proto is None or stub is None:
                        ok = await self._ensure_proto_stub(req["task"], device_url)
                        if not ok:
                            print(f"[TraceRunner] WARNING: no proto/stub for '{req['task']}' @ {device_url}, skipping.")
                            continue
                        proto = self._proto_cache[key]
                        stub  = self._stub_cache[key]
                        print(f"[TraceRunner] Lazy-bound proto/stub for '{req['task']}' @ {device_url}.")
                    to_fire.append((req["req_id"], device_url, proto, stub))

                # Fire all due requests at once (no event-loop yields between them)
                for req_id, device_url, proto, stub in to_fire:
                    while len(inflight) >= max_inflight:
                        await asyncio.wait(inflight, return_when=asyncio.FIRST_COMPLETED)

                    t = asyncio.create_task(
                        _send_request(req_id, device_url, proto, stub)
                    )
                    t.add_done_callback(_collect_done)
                    inflight.add(t)
        finally:
            if gc_was_enabled:
                gc.enable()

        # Wait for all remaining in-flight requests
        if inflight:
            print(f"[TraceRunner] Waiting for {len(inflight)} in-flight requests...")
            await asyncio.wait(inflight)

        self._results = completed
        self._req_metadata = req_metadata
        if self._dispatch_lag_ms:
            print(
                "[TraceRunner] Dispatch lag ms "
                f"p50={_percentile(self._dispatch_lag_ms,50):.2f} "
                f"p95={_percentile(self._dispatch_lag_ms,95):.2f} "
                f"p99={_percentile(self._dispatch_lag_ms,99):.2f} "
                f"max={_percentile(self._dispatch_lag_ms,100):.2f}"
            )
        print(f"[TraceRunner] Done. {len([r for r in completed if r])} successful / "
              f"{len(completed)} total requests.")
        return completed, req_metadata

    # ── save_results ──────────────────────────────────────────────────────

    def save_results(self):
        """Write request_latency_results.csv and serving_timing_summary.json."""
        if self.activation_ready:
            import json as _json
            ar_path = os.path.join(self.output_dir, "activation_ready.json")
            with open(ar_path, "w") as f:
                _json.dump(self.activation_ready, f, indent=2)
            print(f"[TraceRunner] Saved activation_ready → {ar_path}")

        if not self._results:
            print("[TraceRunner] No results to save.")
            return

        _write_csv(self._results, self._req_metadata, self.output_dir)


# ── CSV / summary writer ───────────────────────────────────────────────────

def _write_csv(reqs_latency: list, req_metadata: dict, output_dir: str):
    """Write latency CSV and timing summary — identical columns to MQTT _save_results."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path     = os.path.join(output_dir, "request_latency_results.csv")
    summary_path = os.path.join(output_dir, "serving_timing_summary.json")

    valid = [e for e in reqs_latency if e is not None]
    per_device = defaultdict(list)
    for entry in valid:
        per_device[entry[1]].append(entry)

    # Correct cross-host clock skew for mixed timestamps:
    # client_submit_time (client clock) vs device_start/end_time (server clock).
    # We estimate one offset per device from median(device_start - client_submit).
    device_clock_offset = {}
    for device_url, entries in per_device.items():
        offsets = [e[4] - e[3] for e in entries]
        device_clock_offset[device_url] = statistics.median(offsets) if offsets else 0.0

    timing_summary = {"devices": {}}
    for device_url, entries in per_device.items():
        entries.sort(key=lambda x: x[4])  # sort by device_start_time
        count = len(entries)
        prep_ms           = sum((e[3] - e[2]) * 1000 for e in entries) / count
        offset = device_clock_offset.get(device_url, 0.0)
        submit_to_back_ms = sum((e[4] - e[3] - offset) * 1000 for e in entries) / count
        backend_exec_ms   = sum((e[5] - e[4]) * 1000 for e in entries) / count
        back_to_client_ms = sum((e[6] - e[5] + offset) * 1000 for e in entries) / count
        e2e_ms            = sum(e[7] * 1000           for e in entries) / count

        start_to_start_ms, idle_gap_ms, overlap_count = None, None, 0
        if count > 1:
            s2s, gaps = [], []
            prev_s, prev_e = entries[0][4], entries[0][5]
            for e in entries[1:]:
                s2s.append((e[4] - prev_s) * 1000)
                gap = (e[4] - prev_e) * 1000
                if gap < 0:
                    overlap_count += 1
                    gap = 0.0
                gaps.append(gap)
                prev_s, prev_e = e[4], e[5]
            start_to_start_ms = sum(s2s) / len(s2s)
            idle_gap_ms       = sum(gaps) / len(gaps)

        timing_summary["devices"][device_url] = {
            "request_count": count,
            "avg_client_prep_ms": prep_ms,
            "avg_client_submit_to_backend_start_ms": submit_to_back_ms,
            "avg_backend_exec_ms": backend_exec_ms,
            "avg_backend_to_client_return_ms": back_to_client_ms,
            "avg_end_to_end_ms": e2e_ms,
            "avg_backend_start_to_start_ms": start_to_start_ms,
            "avg_backend_idle_gap_ms": idle_gap_ms,
            "backend_overlap_pairs": overlap_count,
        }

    with open(csv_path, "w") as f:
        f.write(
            "req_id,req_time,site_manager,device,backbone,task,"
            "site_manager_send_time,client_infer_submit_time,"
            "device_start_time,device_end_time,client_receive_time,"
            "client_prep_time(ms),client_submit_to_backend_start(ms),"
            "backend_exec_time(ms),backend_to_client_return(ms),"
            "end_to_end_latency(ms),proc_time(ms),swap_time(ms),decoder_time(ms),"
            "gpu_alloc_peak_mb\n"
        )
        for entry in valid:
            (req_id, device_url, send_t, submit_t, dev_start, dev_end,
             recv_t, e2e, proc, swap, dec, _pred, _true_val, gpu_peak_mb) = entry
            req       = req_metadata.get(req_id, {})
            req_time  = req.get("req_time", -1)
            task      = req.get("task", "unknown")
            backbone  = req.get("backbone", "unknown")
            site_mgr  = req.get("site_manager", "local")
            prep      = (submit_t - send_t) * 1000
            offset    = device_clock_offset.get(device_url, 0.0)
            sub_ms    = (dev_start - submit_t - offset) * 1000
            exec_ms   = (dev_end - dev_start) * 1000
            ret_ms    = (recv_t - dev_end + offset) * 1000
            f.write(
                f"{req_id},{req_time},{site_mgr},{device_url},{backbone},{task},"
                f"{send_t},{submit_t},{dev_start},{dev_end},{recv_t},"
                f"{prep},{sub_ms},{exec_ms},{ret_ms},{e2e*1000},"
                f"{proc*1000},{swap*1000},{dec*1000},{gpu_peak_mb}\n"
            )

    with open(summary_path, "w") as f:
        json.dump(timing_summary, f, indent=2)

    print(f"[TraceRunner] Saved {len(valid)} results → {csv_path}")
