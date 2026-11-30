#!/usr/bin/env python3
"""fair_share/llm_policies — client for the LLM weighted fair-share experiment.

LLM counterpart of fair_share/tsfm/run.py. Two tasks are LoRA adapters over
one Qwen2.5 backbone (default qwenA = victim, qwenB = aggressor). Requests are
RTVSntask/llm's: its 8 fixed prompts, cycled by request id; the server fixes
the output length (run.sh: --max-new-tokens 32 --ignore-eos), so every
request of either task costs the same.

Open-loop, phased Poisson arrivals replayed from one trace shared by every
arm (same generator as fair_share/tsfm), after a closed-loop warmup burst.
Results use fair_share/tsfm's schema (latencies.csv, <task>_timeseries.csv,
task_results.csv, meta.json), so its plot scripts read them unchanged.

--probe-secs N instead measures the server's capacity: a closed loop with
--probe-concurrency requests in flight (split over the two tasks) for N s,
written to <exp-dir>/capacity.json. run.sh uses it to set the phase rates.

Usage (called by run.sh, from serving/):
    python experiments/fair_share/llm_policies/run.py \
        --device-url localhost:8000 --condition FMVisor-BFQ \
        --victim-rps-phases 2,14,2 --aggressor-rps-phases 14,14,14 \
        --phase-durations 60,60,60 --trace-file <base>/trace.json \
        --exp-dir <base>/fmvisor_3_1
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

SERVING_DIR = Path(__file__).resolve().parents[3]
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))

from site_manager.grpc_client import EdgeRuntimeClient, encode_infer_request  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Trace generation and result files: fair_share/tsfm's, so the schema and the
# arrival process are the same as the TSFM experiment.
_tsfm = _load_module("_fair_share_tsfm_run", SERVING_DIR / "experiments/fair_share/tsfm/run.py")
# Prompts: RTVSntask/llm's.
_rtvs = _load_module("_rtvs_llm_run", SERVING_DIR / "experiments/RTVSntask/llm/run.py")
DEFAULT_PROMPTS: List[str] = list(_rtvs.DEFAULT_PROMPTS)
Record = _tsfm.Record


# ---------------------------------------------------------------------------
# Deploy
# ---------------------------------------------------------------------------

async def deploy(url: str, backbone: str, tasks: List[str], timeout_s: float) -> None:
    """Load the backbone with one LoRA per task (adapter dir = task name).
    A vLLM engine build can take minutes, so the control deadline is long;
    the server reports a failed build in the status, which is checked."""
    decoders = [{"task": t, "adapter": "lora", "path": t} for t in tasks]
    client = EdgeRuntimeClient(url)
    try:
        await client.wait_ready()
        print(f"[Deploy] {url} backbone={backbone} tasks={tasks}")
        t0 = time.time()
        resp = await client.control("load", json.dumps({"backbone": backbone, "decoders": decoders}),
                                    timeout_s=timeout_s)
        status = str(resp.get("status", ""))
        print(f"[Deploy] {url} status={status} ({time.time() - t0:.1f}s)")
        if not status.startswith("loaded"):
            raise RuntimeError(f"{url} did not load: status={status}")
    finally:
        await client.close()


def _proto(task: str, req_id: int):
    proto = encode_infer_request(task=task, x=None,
                                 question=DEFAULT_PROMPTS[req_id % len(DEFAULT_PROMPTS)])
    proto.req_id = req_id
    return proto


async def _connect(task_urls: Dict[str, str]) -> Dict[str, EdgeRuntimeClient]:
    clients = {}
    for t, url in task_urls.items():
        c = EdgeRuntimeClient(url)
        await c.wait_ready()
        clients[t] = c
    return clients


# ---------------------------------------------------------------------------
# Closed loops: warmup burst and capacity probe
# ---------------------------------------------------------------------------

async def closed_loop(clients: Dict[str, EdgeRuntimeClient], duration_s: float,
                      per_task: int, req_timeout: float, id_base: int) -> Dict[str, int]:
    """per_task requests in flight per task for duration_s; completions per task."""
    t_end = time.time() + duration_s
    done = {t: 0 for t in clients}
    errors: Dict[str, str] = {}

    async def _worker(t: str, w: int) -> None:
        rid = id_base + list(clients).index(t) * 1_000_000 + w * 10_000
        while time.time() < t_end:
            try:
                resp = await asyncio.wait_for(clients[t]._stub.Infer(_proto(t, rid)),
                                              timeout=req_timeout)
                if not resp.status or resp.status == "ok":
                    done[t] += 1
                else:
                    errors[t] = resp.status
            except Exception as exc:
                errors[t] = f"{type(exc).__name__}: {str(exc)[:100]}"
            rid += 1

    await asyncio.gather(*[_worker(t, w) for t in clients for w in range(per_task)])
    for t, e in errors.items():
        print(f"[ClosedLoop] {t}: last error {e}")
    return done


# ---------------------------------------------------------------------------
# Open loop
# ---------------------------------------------------------------------------

async def run_open_loop(clients: Dict[str, EdgeRuntimeClient], trace: Dict[str, List[float]],
                        req_timeout: float, failures: Dict[str, int]) -> Dict[str, List[Record]]:
    records: Dict[str, List[Record]] = {t: [] for t in clients}

    async def _fire(task: str, req_id: int, t_scheduled: float, t_start: float) -> None:
        try:
            t_send = time.time()
            resp = await asyncio.wait_for(clients[task]._stub.Infer(_proto(task, req_id)),
                                          timeout=req_timeout)
            t_done = time.time()
            if resp.status and resp.status != "ok":
                key = f"{task}: status={resp.status}"
                failures[key] = failures.get(key, 0) + 1
                return
            exec_ms = (resp.end_time_ns - resp.start_time_ns) / 1e6 if resp.end_time_ns else 0.0
            queue_ms = (max(0.0, (resp.start_time_ns / 1e9 - t_send) * 1000)
                        if resp.start_time_ns else 0.0)
            records[task].append((
                t_scheduled - t_start, (t_done - t_send) * 1000, exec_ms,
                resp.proc_time_ns / 1e6, resp.swap_time_ns / 1e6, resp.decoder_time_ns / 1e6,
                queue_ms, 0.0, resp.start_time_ns,
            ))
        except Exception as exc:
            key = f"{task}: {type(exc).__name__}"
            failures[key] = failures.get(key, 0) + 1

    async def _sender(task: str, times: List[float], offset: int, t_start: float) -> None:
        in_flight = []
        for i, rel in enumerate(times):
            target = t_start + rel
            wait = target - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            in_flight.append(asyncio.create_task(_fire(task, offset + i, target, t_start)))
        if in_flight:
            await asyncio.gather(*in_flight, return_exceptions=True)

    t_start = time.time()
    await asyncio.gather(*[_sender(t, trace[t], i * 1_000_000, t_start)
                           for i, t in enumerate(clients)])
    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _floats(s: str) -> List[float]:
    return [float(v) for v in s.split(",")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device-url", default="localhost:8000")
    ap.add_argument("--victim-url", default=None)
    ap.add_argument("--aggressor-url", default=None)
    ap.add_argument("--backbone", default="qwen2.5-3b")
    ap.add_argument("--victim-task", default="qwenA")
    ap.add_argument("--aggressor-task", default="qwenB")
    ap.add_argument("--victim-rps-phases", default="2,14,2")
    ap.add_argument("--aggressor-rps-phases", default="14,14,14")
    ap.add_argument("--phase-durations", default="60,60,60")
    ap.add_argument("--condition", default="", help="Arm label written to the CSVs.")
    ap.add_argument("--warmup-burst-secs", type=float, default=15.0)
    ap.add_argument("--warmup-secs", type=float, default=10.0,
                    help="Leading seconds dropped from task_results.csv.")
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--trace-file", default=None)
    ap.add_argument("--deploy-timeout", type=float, default=float(os.environ.get("DEPLOY_TIMEOUT", 1800)))
    ap.add_argument("--req-timeout", type=float, default=None,
                    help="Per-request deadline (default: 2 x the trace length, at least 120 s).")
    ap.add_argument("--probe-secs", type=float, default=0.0,
                    help="Measure capacity instead: closed loop for this many seconds.")
    ap.add_argument("--probe-concurrency", type=int, default=256,
                    help="Requests in flight in the capacity probe, split over the two tasks.")
    args = ap.parse_args()

    vurl = args.victim_url or args.device_url
    aurl = args.aggressor_url or args.device_url
    task_urls = {args.victim_task: vurl, args.aggressor_task: aurl}
    tasks = list(task_urls)
    out_dir = (SERVING_DIR / args.exp_dir).resolve()

    # Deploy: one server with both adapters, or one server per task.
    try:
        if vurl == aurl:
            asyncio.run(deploy(vurl, args.backbone, tasks, args.deploy_timeout))
        else:
            for t, url in task_urls.items():
                asyncio.run(deploy(url, args.backbone, [t], args.deploy_timeout))
    except Exception as exc:
        print(f"ERROR: deploy failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.probe_secs > 0:
        per_task = max(1, args.probe_concurrency // len(tasks))

        async def _probe():
            clients = await _connect(task_urls)
            await closed_loop(clients, args.warmup_burst_secs, 1, 120.0, 8_000_000)
            done = await closed_loop(clients, args.probe_secs, per_task, 300.0, 9_000_000)
            for c in clients.values():
                await c.close()
            return done

        done = asyncio.run(_probe())
        cap = sum(done.values()) / args.probe_secs
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "capacity.json").open("w") as f:
            json.dump({"capacity_rps": cap, "completed": done, "probe_secs": args.probe_secs,
                       "concurrency": per_task * len(tasks)}, f, indent=2)
        print(f"[Probe] capacity {cap:.2f} rps ({done}) -> {out_dir / 'capacity.json'}")
        return 0 if cap > 0 else 1

    agg = _floats(args.aggressor_rps_phases)
    vic = _floats(args.victim_rps_phases)
    durs = _floats(args.phase_durations)
    if len(durs) == 1:
        durs = durs * len(agg)
    if not (len(agg) == len(vic) == len(durs)):
        raise ValueError("victim/aggressor rps phases and durations must have the same length")
    bounds, t = [], 0.0
    for d in durs:
        t += d
        bounds.append(t)
    schedules = {args.victim_task: list(zip(bounds, vic)),
                 args.aggressor_task: list(zip(bounds, agg))}

    trace_path = (SERVING_DIR / args.trace_file).resolve() if args.trace_file \
        else out_dir.parent / "trace.json"
    if trace_path.exists():
        trace = _tsfm.load_trace(trace_path)
    else:
        trace = _tsfm.generate_trace(schedules)
        _tsfm.save_trace(trace, trace_path)
    missing = [t for t in tasks if t not in trace]
    if missing:
        print(f"ERROR: trace {trace_path} has no send times for {missing}", file=sys.stderr)
        return 1

    req_timeout = args.req_timeout or max(120.0, 2 * bounds[-1])
    failures: Dict[str, int] = {}

    async def _warmup_then_run():
        clients = await _connect(task_urls)
        if args.warmup_burst_secs > 0:
            print(f"[Warmup] closed loop {args.warmup_burst_secs:.0f}s, 1 request in flight per task")
            done = await closed_loop(clients, args.warmup_burst_secs, 1, 120.0, 8_000_000)
            print(f"[Warmup] done {done}")
            dead = [t for t, n in done.items() if n == 0]
            if dead:
                raise RuntimeError(f"warmup: task(s) served nothing: {dead}")
        print(f"[Run] open loop, {bounds[-1]:.0f}s trace")
        recs = await run_open_loop(clients, {t: trace[t] for t in tasks}, req_timeout, failures)
        for c in clients.values():
            await c.close()
        return recs

    try:
        records = asyncio.run(_warmup_then_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    _tsfm.save_records(records, out_dir, bounds, agg, scheduler_policy=args.condition,
                       warmup_secs=args.warmup_secs,
                       meta_extra={"victim_rps_phases": vic, "victim_task": args.victim_task,
                                   "aggressor_task": args.aggressor_task,
                                   "backbone": args.backbone,
                                   "warmup_burst_secs": args.warmup_burst_secs},
                       failures=failures)
    for t, recs in records.items():
        print(f"  [{t}] {len(recs)} requests recorded")
    if failures:
        print("  Failures: " + ", ".join(f"{k} x{v}" for k, v in sorted(failures.items())))
    if not any(records.values()):
        print("ERROR: no request succeeded", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
