#!/usr/bin/env python3
"""RTVSntask/llm_real/run.py — response time vs. number of tasks, on vLLM multi-LoRA,
with real request sizes (a copy of RTVSntask/llm/run.py; that one is unchanged).

LLM analog of RTVSntask/vision/run.py. Each "task" is a LoRA adapter over a
shared Qwen2.5 backbone. Conditions:

  single_{task}    — 1 vLLM server, that LoRA only, driven at the *aggregate*
                     rate (rps * ntasks) so total arrivals match the other arms
  no_sharing       — N vLLM servers, each a full backbone copy + 1 LoRA,
                     gpu_memory_utilization split N ways
  no_sharing_tpc   — same, each server pinned to a TPC partition (needs libsmctrl)
  sharing          — 1 vLLM server, all N LoRAs (Punica multi-LoRA)

Workload (--workload): "default" = the 8 fixed prompts below, the server's
output length. "conversation" / "code" / "mixed" = real request sizes from the
Azure LLM inference trace (fair_share/llm_real): each task draws (prompt
tokens, output tokens) from that service ("mixed": tasks alternate code,
conversation), a filler prompt of that length, and the output length sent per
request (the server forces it with --ignore-eos). The sizes drawn are saved
next to the trace (sizes.json) so every condition replays the same requests,
and requests.csv records each request's sizes and latency.

When ntasks exceeds the adapter pool, run.sh repeats base adapters with a
``__appN`` suffix so every slot is a distinct task ID served by its own LoRA
slot. ``base_task()`` strips that suffix to resolve the on-disk adapter dir.

Driven by run.sh, which sets up the device servers and passes URLs in.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SERVING_DIR = Path(__file__).resolve().parents[3]
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))

import numpy as np

from site_manager.grpc_client import EdgeRuntimeClient, encode_infer_request


DEFAULT_PROMPTS: List[str] = [
    "Summarize the impact of LoRA on serving cost in one sentence.",
    "Explain continuous batching to a junior engineer.",
    "Give three reasons to share a foundation model backbone across tasks.",
    "Why does GPU memory dominate the cost of LLM inference?",
    "Describe the difference between prefill and decode in vLLM.",
    "List two challenges of multi-tenant LLM serving.",
    "What is PagedAttention and why does it matter?",
    "Name a benefit of weighted fair queueing in a serving system.",
]


def base_task(t: str) -> str:
    """Strip the __appN suffix used when the same base adapter is repeated
    across multiple task slots (e.g. 'qwenA__app2' -> 'qwenA'). Task IDs stay
    unique for results keying; only the on-disk adapter path is stripped."""
    return t.split("__app", 1)[0]


class Workload:
    """What each request asks for: the default prompts, or real sizes."""

    def __init__(self, kind: str, tasks: List[str], backbone: str,
                 max_prompt: int, max_output: int, seed: int, sizes_path: Path,
                 send_times: Dict[str, List[float]], order: List[str] | None = None):
        """order: the run's full task list (all conditions see the same one);
        "mixed" alternates services along it, code first."""
        import importlib.util
        import zlib
        self.kind = kind
        self.sizes: Dict[str, List[List[int]]] = {}
        self.side: Dict[str, List[List[int]]] = {}
        if kind == "default":
            self.prompts = build_prompts(tasks)
            return
        spec = importlib.util.spec_from_file_location(
            "_llm_real_run", SERVING_DIR / "experiments/fair_share/llm_real/run.py")
        lr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lr)
        self.pb = lr.PromptBuilder(lr.TOKENIZERS.get(backbone, backbone), max_prompt)
        order = list(order or tasks)

        def service(t: str) -> str:
            if kind != "mixed":
                return kind
            return "code" if order.index(t) % 2 == 0 else "conversation"

        self.service = {t: service(t) for t in tasks}
        pools = {svc: lr.load_service(svc, max_prompt, max_output)
                 for svc in set(self.service.values())}
        saved = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
        changed = False
        for t in tasks:
            # Seeded by the task's name, so adding tasks leaves the others alone.
            tseed = seed + zlib.crc32(t.encode()) % 100_000
            n = len(send_times[t])
            if len(saved.get(t, [])) < n:
                saved[t] = lr.draw_sizes(pools[self.service[t]], n, tseed)
                changed = True
            self.sizes[t] = saved[t]
            self.side[t] = lr.draw_sizes(pools[self.service[t]], 4096, tseed + 1)
        if changed:
            sizes_path.parent.mkdir(parents=True, exist_ok=True)
            sizes_path.write_text(json.dumps(saved))
            print(f"[Sizes] saved {sizes_path}")
        print(f"[Workload] {kind}: " + ", ".join(f"{t}={self.service[t]}" for t in tasks)
              + f" (prompt template adds {self.pb.overhead} tokens)")

    def request(self, task: str, idx: int, req_id: int, warmup: bool = False):
        """(proto, prompt_tokens, output_tokens) for the task's idx-th request."""
        if self.kind == "default":
            pool = self.prompts[task]
            proto = encode_infer_request(task=task, x=None, question=pool[idx % len(pool)])
            proto.req_id = req_id
            return proto, None, None
        src = self.side[task] if warmup else self.sizes[task]
        p, o = src[idx % len(src)]
        proto = encode_infer_request(task=task, x=None, question=self.pb.text(p),
                                     max_new_tokens=o)
        proto.req_id = req_id
        return proto, p, o


def build_prompts(tasks: List[str]) -> Dict[str, List[str]]:
    return {t: list(DEFAULT_PROMPTS) for t in tasks}


# ---------------------------------------------------------------------------
# Trace generation (open-loop Poisson, per task)
# ---------------------------------------------------------------------------

def generate_traces(tasks: List[str], rps: float, duration: float,
                    seed_base: int = 42) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    for i, task in enumerate(tasks):
        rng = np.random.default_rng(seed_base + i)
        times, t = [], 0.0
        while t < duration:
            times.append(t)
            t += rng.exponential(1.0 / rps)
        out[task] = times
    return out


def save_trace(trace: Dict[str, List[float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(trace, f)
    print(f"[Trace] Saved {sum(len(v) for v in trace.values())} send times -> {path}")


def load_trace(path: Path) -> Dict[str, List[float]]:
    with path.open() as f:
        trace = json.load(f)
    print(f"[Trace] Loaded {sum(len(v) for v in trace.values())} send times <- {path}")
    return trace


# ---------------------------------------------------------------------------
# Deploy
# ---------------------------------------------------------------------------

async def deploy(device_url: str, backbone: str, tasks: List[str],
                 adapter_paths: Dict[str, str],
                 timeout_s: float = 1800.0) -> None:
    """Load the backbone + LoRAs on one device server.

    The default gRPC control deadline (120s) is far too short here: building
    the vLLM engine reads the backbone weights off disk, which on a slow or
    networked filesystem takes many minutes. Pass a deadline sized to the
    load, not to a normal control call.
    """
    decoders = [
        {"task": t, "adapter": "lora", "path": adapter_paths.get(t, base_task(t))}
        for t in tasks
    ]
    client = EdgeRuntimeClient(device_url)
    try:
        await client.wait_ready()
        payload = json.dumps({"backbone": backbone, "decoders": decoders})
        print(f"[Deploy] {device_url}  backbone={backbone}  tasks={tasks}")
        t0 = time.time()
        resp = await client.control("load", payload, timeout_s=timeout_s)
        status = str(resp.get("status", ""))
        print(f"[Deploy] {device_url}  status={status}  "
              f"({time.time() - t0:.1f}s)")
        # The load is where the vLLM engine is actually built, and the server
        # reports a failure in the status rather than as an RPC error (e.g.
        # "error_Engine core initialization failed"). Unchecked, the run goes
        # on against a server that answers vllm_model_not_loaded for every
        # request, and the task disappears from task_results.csv instead of
        # being reported -- so a partly-dead arm reads as a valid measurement.
        if not status.startswith("loaded"):
            raise RuntimeError(f"{device_url} did not load: status={status}")
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Warmup burst
# ---------------------------------------------------------------------------


async def run_warmup_burst(
    task_urls: Dict[str, str],
    workload: "Workload",
    duration_s: float = 10.0,
    req_timeout: float = 60.0,
) -> Dict[str, "EdgeRuntimeClient"]:
    """Send closed-loop requests for duration_s seconds to heat up the GPU.

    As RTVSntask/vision/run.py does. Each task gets its own concurrent
    closed-loop sender -- the next request fires as soon as the previous one
    returns -- so every server (and TPC partition, or MIG slice) is kept busy.

    Without this the measured open-loop phase starts against a cold engine:
    GPU clocks are at idle and the allocator, the LoRA paths and the first
    prefills are all unprimed. save_results() discards the first warmup_secs
    of records afterwards, but that only hides the cold start from
    task_results.csv -- it does not stop it skewing the early measurement, and
    it does not hide it from latencies.csv at all. The cold start is also *not*
    symmetric across arms: one shared engine admitting N LoRAs at once pays
    more than N separate single-task servers, so leaving it in flatters the
    isolated arms.

    Returns the warm clients (keyed by URL) so run_open_loop can reuse the same
    gRPC connections instead of paying cold-connection RPC cost on its first
    requests.
    """
    unique_urls = list(set(task_urls.values()))
    clients: Dict[str, EdgeRuntimeClient] = {}
    for url in unique_urls:
        c = EdgeRuntimeClient(url)
        await c.wait_ready()
        clients[url] = c
    task_stub = {task: clients[url]._stub for task, url in task_urls.items()}

    print(f"[Warmup] Closed-loop burst for {duration_s}s to heat up GPU ...")
    t_end = time.time() + duration_s
    total = 0
    sent: Dict[str, int] = {t: 0 for t in task_urls}
    last_err: Dict[str, str] = {}

    async def _task_loop(task: str) -> None:
        nonlocal total
        req_id = 0
        while time.time() < t_end:
            proto, _, _ = workload.request(task, req_id, req_id, warmup=True)
            try:
                await asyncio.wait_for(task_stub[task].Infer(proto),
                                       timeout=req_timeout)
                total += 1
                sent[task] += 1
            except Exception as exc:
                # Keep only the latest error per task: enough to say why it
                # never came up, without flooding stdout for 10s.
                last_err[task] = f"{type(exc).__name__}: {exc}"
            req_id += 1

    await asyncio.gather(*[_task_loop(t) for t in task_urls])
    print(f"[Warmup] Done ({total} requests sent): "
          + ", ".join(f"{t}={n}" for t, n in sorted(sent.items())))

    # A task that completed nothing at all in the whole burst is not slow, it
    # is broken -- and the open-loop phase would then write a CSV that looks
    # valid while silently missing that task. Refuse to start it.
    dead = sorted(t for t, n in sent.items() if n == 0)
    if dead:
        detail = "; ".join(f"{t}: {last_err.get(t, 'no requests completed')}"
                           for t in dead)
        raise RuntimeError(f"warmup: task(s) served nothing -- {detail}")
    return clients


# ---------------------------------------------------------------------------
# Open-loop sender
# ---------------------------------------------------------------------------

Record = Tuple[float, float, float, float, float, float, float, float, int]


async def run_open_loop(
    task_urls: Dict[str, str],
    send_times: Dict[str, List[float]],
    workload: "Workload",
    req_timeout: float = 120.0,
    warm_clients: Optional[Dict[str, "EdgeRuntimeClient"]] = None,
    per_request: Optional[List[dict]] = None,
) -> Dict[str, List[Record]]:
    unique_urls = list(set(task_urls.values()))
    clients: Dict[str, EdgeRuntimeClient] = dict(warm_clients or {})
    for url in unique_urls:
        if url in clients:          # already warm, keep the open connection
            continue
        c = EdgeRuntimeClient(url)
        await c.wait_ready()
        clients[url] = c

    task_stub = {task: clients[url]._stub for task, url in task_urls.items()}
    records: Dict[str, List[Record]] = {t: [] for t in task_urls}
    # Requests can fail en masse when the engine dies on its background loop
    # (OOM, bad adapter). Count them so an all-failed run is loud, not silent.
    errors: Dict[str, int] = {}

    async def _fire(task: str, idx: int, req_id: int, t_start: float) -> None:
        proto, p_tok, o_tok = workload.request(task, idx, req_id)
        row = {"task": task, "idx": idx, "prompt_tokens": p_tok, "output_tokens": o_tok,
               "send_s": "", "latency_ms": "", "status": "error"}
        if per_request is not None:
            per_request.append(row)
        try:
            t_send_abs = time.time()
            response = await asyncio.wait_for(task_stub[task].Infer(proto), timeout=req_timeout)
            t_done_abs = time.time()
            row["send_s"] = round(t_send_abs - t_start, 4)
            if response.status and response.status != "ok":
                errors[f"status:{response.status}"] = \
                    errors.get(f"status:{response.status}", 0) + 1
                row["status"] = response.status
                return
            client_lat_ms     = (t_done_abs - t_send_abs) * 1000
            row["latency_ms"] = round(client_lat_ms, 3)
            row["status"] = "ok"
            server_exec_ms    = (response.end_time_ns - response.start_time_ns) / 1e6 \
                                if response.end_time_ns else 0.0
            server_proc_ms    = response.proc_time_ns / 1e6
            server_swap_ms    = response.swap_time_ns / 1e6
            server_decoder_ms = response.decoder_time_ns / 1e6
            queue_wait_plus_rpc_ms = max(0.0, (response.start_time_ns / 1e9 - t_send_abs) * 1000) \
                                     if response.start_time_ns else 0.0
            records[task].append((
                t_send_abs - t_start,
                client_lat_ms,
                server_exec_ms,
                server_proc_ms,
                server_swap_ms,
                server_decoder_ms,
                queue_wait_plus_rpc_ms,
                0.0,
                response.start_time_ns,
            ))
        except Exception as exc:
            key = type(exc).__name__
            msg = str(exc).split("\n", 1)[0][:120]
            errors[f"{key}: {msg}"] = errors.get(f"{key}: {msg}", 0) + 1

    async def _sender(task: str, times: List[float], req_id_offset: int, t_start: float) -> None:
        in_flight = []
        for req_id, rel_t in enumerate(times):
            target = t_start + rel_t
            wait = target - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            in_flight.append(asyncio.create_task(
                _fire(task, req_id, req_id_offset + req_id, t_start)
            ))
        if in_flight:
            await asyncio.gather(*in_flight, return_exceptions=True)

    t_start = time.time()
    senders = [
        _sender(t, send_times[t], i * 1_000_000, t_start)
        for i, t in enumerate(task_urls)
    ]
    await asyncio.gather(*senders, return_exceptions=True)

    for c in clients.values():
        await c.close()
    if errors:
        total = sum(errors.values())
        print(f"\n[Run] {total} request(s) failed:")
        for k, v in sorted(errors.items(), key=lambda kv: -kv[1])[:5]:
            print(f"        {v:6d} x  {k}")
    return records


# ---------------------------------------------------------------------------
# Save results (schema matches sharing_benefit/tpc/run.py)
# ---------------------------------------------------------------------------

def save_results(records: Dict[str, List[Record]], out_dir: Path, condition: str,
                 duration: float, warmup_secs: float = 10.0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "latencies.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "task", "condition", "elapsed_sec", "latency_ms",
            "server_exec_ms", "server_proc_ms", "server_swap_ms",
            "server_decoder_ms", "queue_wait_plus_rpc_ms",
            "client_pre_rpc_ms", "non_server_exec_overhead_ms", "server_start_ns",
        ])
        for task, recs in records.items():
            for rel_t, lat, exec_ms, proc_ms, swap_ms, dec_ms, queue_ms, pre_rpc_ms, start_ns in recs:
                w.writerow([
                    task, condition,
                    round(rel_t, 4), round(lat, 4),
                    round(exec_ms, 4), round(proc_ms, 4), round(swap_ms, 4),
                    round(dec_ms, 4), round(queue_ms, 4), round(pre_rpc_ms, 4),
                    round(max(0.0, lat - exec_ms), 4),
                    start_ns,
                ])

    with (out_dir / "task_results.csv").open("w", newline="") as f:
        fields = [
            "task", "condition", "n_requests", "throughput_rps",
            "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms",
            "avg_server_exec_ms", "avg_server_proc_ms", "avg_server_swap_ms",
            "avg_server_decoder_ms", "avg_queue_wait_plus_rpc_ms",
            "avg_client_pre_rpc_ms", "avg_non_server_exec_overhead_ms",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for task, recs in records.items():
            trimmed = [rec for rec in recs if rec[0] > warmup_secs]
            lats = [rec[1] for rec in trimmed]
            n = len(lats)
            if n == 0:
                continue
            w.writerow({
                "task":           task,
                "condition":      condition,
                "n_requests":     n,
                "throughput_rps": round(n / max(duration - warmup_secs, 1.0), 4),
                "avg_latency_ms": round(float(np.mean(lats)), 3),
                "p50_latency_ms": round(float(np.percentile(lats, 50)), 3),
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 3),
                "p99_latency_ms": round(float(np.percentile(lats, 99)), 3),
                "avg_server_exec_ms":    round(float(np.mean([r[2] for r in trimmed])), 3),
                "avg_server_proc_ms":    round(float(np.mean([r[3] for r in trimmed])), 3),
                "avg_server_swap_ms":    round(float(np.mean([r[4] for r in trimmed])), 3),
                "avg_server_decoder_ms": round(float(np.mean([r[5] for r in trimmed])), 3),
                "avg_queue_wait_plus_rpc_ms": round(float(np.mean([r[6] for r in trimmed])), 3),
                "avg_client_pre_rpc_ms": round(float(np.mean([r[7] for r in trimmed])), 3),
                "avg_non_server_exec_overhead_ms": round(
                    float(np.mean([max(0.0, r[1] - r[2]) for r in trimmed])), 3),
            })

    for task, recs in records.items():
        print(f"[Save] {task}: {len(recs)} total requests -> {out_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True,
                        help="Comma-separated task slots (e.g. qwenA,qwenB,qwenA__app2)")
    parser.add_argument("--condition", required=True,
                        help="single_{task} | no_sharing | no_sharing_mps | no_sharing_tpc | sharing | fmvisor")
    parser.add_argument("--device-urls", required=True,
                        help="Comma-separated device URLs (one per task for no_sharing*, "
                             "one for single/sharing)")
    parser.add_argument("--backbone",      default=os.environ.get("BACKBONE", "qwen2.5-1.5b"))
    parser.add_argument("--rps",           type=float, default=2.0,
                        help="Per-task arrival rate (Poisson).")
    parser.add_argument("--duration",      type=float, default=120.0)
    parser.add_argument("--warmup-secs",   type=float, default=10.0,
                        help="seconds of records discarded from task_results.csv")
    parser.add_argument("--warmup-burst-secs", type=float, default=10.0,
                        help="closed-loop GPU warmup before the open-loop run "
                             "(0 disables); as vision's --warmup-burst-secs")
    parser.add_argument("--exp-dir",       required=True)
    parser.add_argument("--trace-file",    default=None,
                        help="Shared trace path (so all conditions see identical arrivals).")
    parser.add_argument("--deploy-timeout", type=float,
                        default=float(os.environ.get("DEPLOY_TIMEOUT", 1800)),
                        help="gRPC deadline for the 'load' control call. vLLM engine "
                             "build + weight read can take many minutes on slow disks.")
    parser.add_argument("--workload", default="conversation",
                        choices=["default", "conversation", "code", "mixed"],
                        help="default: the 8 fixed prompts; else real request sizes from "
                             "the Azure LLM trace (mixed: tasks alternate code/conversation)")
    parser.add_argument("--max-prompt", type=int, default=4096,
                        help="real workloads: drop trace requests with longer prompts")
    parser.add_argument("--max-output", type=int, default=1024,
                        help="real workloads: drop trace requests with longer outputs")
    parser.add_argument("--size-seed", type=int, default=7)
    parser.add_argument("--adapter-paths", default=None,
                        help="Optional 'task1=dir1,task2=dir2' override; defaults to the task name with any __appN suffix stripped.")
    args = parser.parse_args()

    all_tasks   = [t.strip() for t in args.tasks.split(",") if t.strip()]
    device_urls = [u.strip() for u in args.device_urls.split(",") if u.strip()]

    adapter_paths: Dict[str, str] = {t: base_task(t) for t in all_tasks}
    if args.adapter_paths:
        for pair in args.adapter_paths.split(","):
            k, v = pair.split("=", 1)
            adapter_paths[k.strip()] = v.strip()

    # Resolve active tasks + url mapping
    if args.condition.startswith("single_"):
        task = args.condition[len("single_"):]
        if task not in all_tasks:
            print(f"ERROR: task '{task}' not in tasks list {all_tasks}", file=sys.stderr)
            return 1
        tasks = [task]
        task_urls = {task: device_urls[0]}
    elif args.condition in ("no_sharing", "no_sharing_mps", "no_sharing_tpc"):
        if len(device_urls) < len(all_tasks):
            print(f"ERROR: need {len(all_tasks)} URLs for {args.condition}, got {len(device_urls)}",
                  file=sys.stderr)
            return 1
        tasks = all_tasks
        task_urls = {t: device_urls[i] for i, t in enumerate(all_tasks)}
    elif args.condition in ("sharing", "sharing_inline", "fmvisor"):
        tasks = all_tasks
        task_urls = {t: device_urls[0] for t in all_tasks}
    else:
        print(f"ERROR: unknown condition '{args.condition}'", file=sys.stderr)
        return 1

    out_dir = (SERVING_DIR / args.exp_dir).resolve()

    print("=" * 65)
    print(f"  RTVSntask/llm_real — condition={args.condition}")
    print(f"  Backbone   : {args.backbone}")
    print(f"  Tasks      : {tasks}")
    rate_label = "Aggregate" if args.condition.startswith("single_") else "Per-task"
    print(f"  {rate_label:<10} : {args.rps} rps  ({args.duration}s, warmup={args.warmup_secs}s)")
    print(f"  Results    : {out_dir}")
    print("=" * 65)

    # Trace: per-task Poisson arrivals at args.rps; shared across conditions
    if args.trace_file:
        trace_path = Path(args.trace_file)
        if not trace_path.is_absolute():
            trace_path = (SERVING_DIR / trace_path).resolve()
    else:
        trace_path = out_dir.parent / "trace.json"

    if trace_path.exists():
        send_times = load_trace(trace_path)
        missing = [t for t in tasks if t not in send_times]
        if missing:
            print(f"[Trace] Generating missing tasks: {missing}")
            extra = generate_traces(missing, args.rps, args.duration)
            send_times.update(extra)
            save_trace(send_times, trace_path)
    else:
        print(f"[Trace] Generating -> {trace_path}")
        send_times = generate_traces(tasks, args.rps, args.duration)
        save_trace(send_times, trace_path)

    send_times = {t: send_times[t] for t in tasks}
    workload = Workload(args.workload, tasks, args.backbone, args.max_prompt,
                        args.max_output, args.size_seed,
                        trace_path.with_name("sizes.json"), send_times, order=all_tasks)

    # Deploy: per-server for no_sharing*, single shared backbone for sharing/single
    try:
        if args.condition in ("no_sharing", "no_sharing_mps", "no_sharing_tpc"):
            for t, url in task_urls.items():
                asyncio.run(deploy(url, args.backbone, [t], adapter_paths,
                                   timeout_s=args.deploy_timeout))
        else:
            asyncio.run(deploy(device_urls[0], args.backbone, tasks, adapter_paths,
                               timeout_s=args.deploy_timeout))
    except Exception as exc:
        print(f"ERROR: deploy failed after {args.deploy_timeout}s: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        print("       If this is DEADLINE_EXCEEDED the server was probably still "
              "loading weights — raise DEPLOY_TIMEOUT and retry.", file=sys.stderr)
        return 1

    asyncio.run(asyncio.sleep(1))

    req_timeout = max(120.0, args.duration * 2)

    async def _warmup_then_run() -> Dict[str, List[Record]]:
        # One event loop for both, so the warm gRPC connections stay usable.
        warm_clients = None
        if args.warmup_burst_secs > 0:
            warm_clients = await run_warmup_burst(
                task_urls=task_urls,
                workload=workload,
                duration_s=args.warmup_burst_secs,
            )
        print(f"\n[Run] Open-loop send for {args.duration}s ...")
        return await run_open_loop(task_urls, send_times, workload,
                                   req_timeout=req_timeout,
                                   warm_clients=warm_clients,
                                   per_request=per_request)

    per_request: List[dict] = []

    try:
        records = asyncio.run(_warmup_then_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    save_results(records, out_dir, args.condition, args.duration, args.warmup_secs)
    if args.workload != "default":
        # Each request's sizes and latency (latency per output token, TTFT-heavy
        # vs decode-heavy workloads).
        with (out_dir / "requests.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["task", "idx", "send_s", "prompt_tokens",
                                              "output_tokens", "latency_ms", "status"])
            w.writeheader()
            w.writerows(sorted(per_request, key=lambda r: (r["task"], r["idx"])))
    for task, recs in records.items():
        print(f"  [{task}] {len(recs)} requests recorded")

    # Zero successful requests means the condition did not actually run —
    # typically the vLLM engine died on its background loop (OOM / bad adapter)
    # after the server had already started. Report it as a failure so run.sh
    # records a failure.json instead of leaving an empty, silently-dropped point.
    total_records = sum(len(r) for r in records.values())
    if total_records == 0:
        print(f"ERROR: {args.condition} recorded 0 requests across {len(tasks)} task(s) "
              f"in {args.duration}s — treating as a failed condition. Check the device "
              f"log for the engine error.", file=sys.stderr)
        return 2
    empty = [t for t, r in records.items() if not r]
    if empty:
        print(f"WARNING: {len(empty)} of {len(tasks)} task(s) recorded no requests: "
              f"{empty}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
