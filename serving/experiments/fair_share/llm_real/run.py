#!/usr/bin/env python3
"""fair_share/llm_real — LLM weighted fair share with real request sizes.

Like fair_share/llm/run.py, but every request's size comes from the Azure LLM
inference trace (2023): each tenant draws (prompt tokens, output tokens) from
one service ("conversation" or "code", data/azure2023/), with length caps and
a fixed seed. Arrivals stay Poisson at the rate asked for (one phase), as in
vLLM's benchmarks: the trace's own rates (2.6 / 5.5 rps) are far below what an
L40S serves.

  prompt    filler text cut to the request's prompt length, less the tokens
            the server's chat template adds (measured with the backbone's
            tokenizer); prefix caching is off, so the text does not matter
  output    the request's output length, sent per request (InferRequest
            max_new_tokens; the server forces it with --ignore-eos)

The sizes drawn are saved next to the arrival trace (sizes.json) and both are
replayed by every arm. Results: fair_share/tsfm's files (latencies.csv, ...)
plus requests.csv, one row per request with its sizes, for token and GPU-time
fairness.

Modes:
  default           both tenants, open loop
  --only-task T     one tenant alone (same trace and sizes): its throughput
                    alone, the baseline of GPU-time fairness
  --probe-secs N    capacity: closed loop with --probe-concurrency requests in
                    flight, real sizes; writes <exp-dir>/capacity.json

Usage (called by run.sh, from serving/).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
SERVING_DIR = EXP_DIR.parents[2]
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))

from site_manager.grpc_client import EdgeRuntimeClient, encode_infer_request  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Arrival traces and result files: fair_share/tsfm's (same generator, same schema).
_tsfm = _load_module("_fair_share_tsfm_run", SERVING_DIR / "experiments/fair_share/tsfm/run.py")

AZURE = EXP_DIR / "data" / "azure2023"
SERVICES = {"conversation": "AzureLLMInferenceTrace_conv.csv",
            "code": "AzureLLMInferenceTrace_code.csv"}
TOKENIZERS = {"qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",   # what the server loads (fmtk qwen_vllm)
              "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
              "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct"}

# Filler for prompts: plain English, cut to length.
_FILLER = (
    "Summarize the impact of LoRA on serving cost in one sentence. "
    "Explain continuous batching to a junior engineer. "
    "Give three reasons to share a foundation model backbone across tasks. "
    "Why does GPU memory dominate the cost of LLM inference? "
    "Describe the difference between prefill and decode in vLLM. "
    "List two challenges of multi-tenant LLM serving. "
    "What is PagedAttention and why does it matter? "
    "Name a benefit of weighted fair queueing in a serving system. "
)


# ---------------------------------------------------------------------------
# Request sizes
# ---------------------------------------------------------------------------

def load_service(service: str, max_prompt: int, max_output: int) -> np.ndarray:
    """[(prompt_tokens, output_tokens)] of one Azure service, within the caps."""
    rows = []
    with (AZURE / SERVICES[service]).open() as f:
        for r in csv.DictReader(f):
            p, o = int(r["ContextTokens"]), int(r["GeneratedTokens"])
            if 0 < p <= max_prompt and 0 < o <= max_output:
                rows.append((p, o))
    if not rows:
        raise SystemExit(f"[Error] no {service} requests within prompt<={max_prompt}, "
                         f"output<={max_output}")
    return np.array(rows, dtype=np.int64)


def draw_sizes(pool: np.ndarray, n: int, seed: int) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    return pool[rng.integers(0, len(pool), size=n)].tolist()


class PromptBuilder:
    """Prompt text whose chat-templated form has about the target token count."""

    def __init__(self, tokenizer_id: str, max_tokens: int):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(tokenizer_id)
        templ = self.tok.apply_chat_template([{"role": "user", "content": "x"}],
                                             tokenize=True, add_generation_prompt=True)
        self.overhead = len(templ) - len(self.tok("x", add_special_tokens=False)["input_ids"])
        corpus = _FILLER
        ids = self.tok(corpus, add_special_tokens=False)["input_ids"]
        while len(ids) < max_tokens + 64:
            corpus += _FILLER
            ids = self.tok(corpus, add_special_tokens=False)["input_ids"]
        self.ids = ids
        self._cache: Dict[int, str] = {}

    def text(self, prompt_tokens: int) -> str:
        body = max(1, prompt_tokens - self.overhead)
        if body not in self._cache:
            self._cache[body] = self.tok.decode(self.ids[:body])
        return self._cache[body]


# ---------------------------------------------------------------------------
# Deploy
# ---------------------------------------------------------------------------

async def deploy(url: str, backbone: str, tasks: List[str], adapters: Dict[str, str],
                 timeout_s: float) -> None:
    """One spec per task: its LoRA (adapter dir name), or the plain model."""
    decoders = []
    for t in tasks:
        a = adapters.get(t, t)
        decoders.append({"task": t, "path": ""} if a in ("", "none", "plain")
                        else {"task": t, "adapter": "lora", "path": a})
    client = EdgeRuntimeClient(url)
    try:
        await client.wait_ready()
        print(f"[Deploy] {url} backbone={backbone} specs={decoders}")
        t0 = time.time()
        resp = await client.control("load", json.dumps({"backbone": backbone, "decoders": decoders}),
                                    timeout_s=timeout_s)
        status = str(resp.get("status", ""))
        print(f"[Deploy] {url} status={status} ({time.time() - t0:.1f}s)")
        if not status.startswith("loaded"):
            raise RuntimeError(f"{url} did not load: status={status}")
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Senders
# ---------------------------------------------------------------------------

def _proto(task: str, req_id: int, size: List[int], pb: PromptBuilder):
    p, o = size
    proto = encode_infer_request(task=task, x=None, question=pb.text(p), max_new_tokens=o)
    proto.req_id = req_id
    return proto


async def _connect(task_urls: Dict[str, str]) -> Dict[str, EdgeRuntimeClient]:
    clients = {}
    for t, url in task_urls.items():
        c = EdgeRuntimeClient(url)
        await c.wait_ready()
        clients[t] = c
    return clients


async def closed_loop(clients, sizes: Dict[str, List[List[int]]], pb: PromptBuilder,
                      duration_s: float, per_task: int, req_timeout: float, id_base: int):
    """per_task requests in flight per task; returns completed requests and tokens per task."""
    t_end = time.time() + duration_s
    done = {t: 0 for t in clients}
    tokens = {t: [0, 0] for t in clients}
    err: Dict[str, str] = {}

    async def _worker(t: str, w: int) -> None:
        k = w
        rid = id_base + list(clients).index(t) * 1_000_000 + w * 10_000
        pool = sizes[t]
        while time.time() < t_end:
            size = pool[k % len(pool)]
            try:
                resp = await asyncio.wait_for(clients[t]._stub.Infer(_proto(t, rid, size, pb)),
                                              timeout=req_timeout)
                if not resp.status or resp.status == "ok":
                    done[t] += 1
                    tokens[t][0] += size[0]
                    tokens[t][1] += size[1]
                else:
                    err[t] = resp.status
            except Exception as exc:
                err[t] = f"{type(exc).__name__}: {str(exc)[:100]}"
            rid += 1
            k += per_task

    await asyncio.gather(*[_worker(t, w) for t in clients for w in range(per_task)])
    for t, e in err.items():
        print(f"[ClosedLoop] {t}: last error {e}")
    return done, tokens


async def open_loop(clients, trace, sizes, pb: PromptBuilder, req_timeout: float,
                    failures: Dict[str, int]):
    records = {t: [] for t in clients}
    per_req: List[dict] = []

    async def _fire(task: str, idx: int, req_id: int, t_sched: float, t_start: float) -> None:
        size = sizes[task][idx]
        row = {"task": task, "idx": idx, "send_s": round(t_sched - t_start, 4),
               "prompt_tokens": size[0], "output_tokens": size[1], "latency_ms": "",
               "status": ""}
        try:
            t_send = time.time()
            resp = await asyncio.wait_for(clients[task]._stub.Infer(_proto(task, req_id, size, pb)),
                                          timeout=req_timeout)
            t_done = time.time()
            if resp.status and resp.status != "ok":
                key = f"{task}: status={resp.status}"
                failures[key] = failures.get(key, 0) + 1
                row["status"] = resp.status
                return
            lat = (t_done - t_send) * 1000
            exec_ms = (resp.end_time_ns - resp.start_time_ns) / 1e6 if resp.end_time_ns else 0.0
            queue_ms = (max(0.0, (resp.start_time_ns / 1e9 - t_send) * 1000)
                        if resp.start_time_ns else 0.0)
            records[task].append((t_sched - t_start, lat, exec_ms, resp.proc_time_ns / 1e6,
                                  resp.swap_time_ns / 1e6, resp.decoder_time_ns / 1e6,
                                  queue_ms, 0.0, resp.start_time_ns))
            row["latency_ms"] = round(lat, 3)
            row["status"] = "ok"
        except Exception as exc:
            key = f"{task}: {type(exc).__name__}"
            failures[key] = failures.get(key, 0) + 1
            row["status"] = type(exc).__name__
        finally:
            per_req.append(row)

    async def _sender(task: str, times: List[float], offset: int, t_start: float) -> None:
        in_flight = []
        for i, rel in enumerate(times):
            target = t_start + rel
            wait = target - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            in_flight.append(asyncio.create_task(_fire(task, i, offset + i, target, t_start)))
        if in_flight:
            await asyncio.gather(*in_flight, return_exceptions=True)

    t_start = time.time()
    await asyncio.gather(*[_sender(t, trace[t], i * 1_000_000, t_start)
                           for i, t in enumerate(clients)])
    return records, per_req


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _pairs(spec: str, cast=str) -> Dict[str, object]:
    """'a=x,b=y' -> {a: x, b: y}."""
    out = {}
    for item in (s.strip() for s in spec.split(",") if s.strip()):
        k, v = item.split("=", 1)
        out[k.strip()] = cast(v.strip())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device-url", default="localhost:8000")
    ap.add_argument("--backbone", default="qwen2.5-3b")
    ap.add_argument("--tokenizer", default=None, help="default: the backbone's (TOKENIZERS)")
    ap.add_argument("--tasks", default="qwenA,qwenB")
    ap.add_argument("--services", default="qwenA=conversation,qwenB=conversation",
                    help="task=conversation|code")
    ap.add_argument("--adapters", default="qwenA=qwenA,qwenB=qwenB",
                    help="task=<adapter dir> or task=none (plain model)")
    ap.add_argument("--rps", default="qwenA=2,qwenB=2", help="task=rps (Poisson)")
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--max-prompt", type=int, default=4096)
    ap.add_argument("--max-output", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only-task", default=None, help="send this task only (its run alone)")
    ap.add_argument("--condition", default="")
    ap.add_argument("--warmup-burst-secs", type=float, default=15.0)
    ap.add_argument("--warmup-secs", type=float, default=10.0)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--trace-file", default=None, help="default: <exp-dir>/../trace.json")
    ap.add_argument("--deploy-timeout", type=float, default=float(os.environ.get("DEPLOY_TIMEOUT", 1800)))
    ap.add_argument("--req-timeout", type=float, default=None)
    ap.add_argument("--probe-secs", type=float, default=0.0)
    ap.add_argument("--probe-concurrency", type=int, default=256)
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    services = _pairs(args.services)
    adapters = _pairs(args.adapters)
    rps = _pairs(args.rps, float)
    for t in tasks:
        if services.get(t) not in SERVICES:
            raise SystemExit(f"[Error] --services: {t} needs one of {list(SERVICES)}")
    send = [args.only_task] if args.only_task else tasks
    out_dir = (SERVING_DIR / args.exp_dir).resolve()
    trace_path = ((SERVING_DIR / args.trace_file).resolve() if args.trace_file
                  else out_dir.parent / "trace.json")
    sizes_path = trace_path.with_name("sizes.json")

    pb = PromptBuilder(args.tokenizer or TOKENIZERS.get(args.backbone, args.backbone),
                       args.max_prompt)
    print(f"[Prompt] chat template adds {pb.overhead} tokens")
    pools = {t: load_service(services[t], args.max_prompt, args.max_output) for t in tasks}

    try:
        asyncio.run(deploy(args.device_url, args.backbone, send, adapters, args.deploy_timeout))
    except Exception as exc:
        print(f"ERROR: deploy failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    task_urls = {t: args.device_url for t in send}

    # Warmup/probe draw their own sizes (not the measured requests).
    side = {t: draw_sizes(pools[t], 4096, args.seed + 1000 + i) for i, t in enumerate(tasks)}

    if args.probe_secs > 0:
        per_task = max(1, args.probe_concurrency // len(send))

        async def _probe():
            clients = await _connect(task_urls)
            await closed_loop(clients, side, pb, args.warmup_burst_secs, 1, 300.0, 8_000_000)
            res = await closed_loop(clients, side, pb, args.probe_secs, per_task, 600.0, 9_000_000)
            for c in clients.values():
                await c.close()
            return res

        done, tokens = asyncio.run(_probe())
        cap = sum(done.values()) / args.probe_secs
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "capacity.json").open("w") as f:
            json.dump({"capacity_rps": cap, "completed": done, "tokens_in_out": tokens,
                       "probe_secs": args.probe_secs, "concurrency": per_task * len(send),
                       "services": {t: services[t] for t in send}}, f, indent=2)
        print(f"[Probe] capacity {cap:.2f} rps {done} -> {out_dir / 'capacity.json'}")
        return 0 if cap > 0 else 1

    # Arrivals and sizes: made once, replayed by every arm.
    schedules = {t: [(args.duration, rps[t])] for t in tasks}
    if trace_path.exists():
        trace = _tsfm.load_trace(trace_path)
    else:
        trace = _tsfm.generate_trace(schedules)
        _tsfm.save_trace(trace, trace_path)
    if sizes_path.exists():
        sizes = json.loads(sizes_path.read_text())
    else:
        sizes = {t: draw_sizes(pools[t], len(trace[t]), args.seed + i) for i, t in enumerate(tasks)}
        sizes_path.write_text(json.dumps(sizes))
        print(f"[Sizes] saved {sizes_path}")
    for t in send:
        if t not in trace or len(sizes.get(t, [])) < len(trace[t]):
            print(f"ERROR: {trace_path} / {sizes_path} do not cover task {t}", file=sys.stderr)
            return 1

    req_timeout = args.req_timeout or max(120.0, 2 * args.duration)
    failures: Dict[str, int] = {}

    async def _run():
        clients = await _connect(task_urls)
        if args.warmup_burst_secs > 0:
            done, _ = await closed_loop(clients, side, pb, args.warmup_burst_secs, 1, 300.0,
                                        8_000_000)
            print(f"[Warmup] done {done}")
            if any(n == 0 for n in done.values()):
                raise RuntimeError(f"warmup: a task served nothing: {done}")
        print(f"[Run] open loop {args.duration:.0f}s, tasks {send}")
        res = await open_loop(clients, {t: trace[t] for t in send}, sizes, pb, req_timeout,
                              failures)
        for c in clients.values():
            await c.close()
        return res

    try:
        records, per_req = asyncio.run(_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    _tsfm.save_records(records, out_dir, [args.duration], [rps.get(send[-1], 0.0)],
                       scheduler_policy=args.condition, warmup_secs=args.warmup_secs,
                       meta_extra={"tasks": send, "services": {t: services[t] for t in send},
                                   "adapters": {t: adapters.get(t, t) for t in send},
                                   "rps": {t: rps[t] for t in send},
                                   "victim_task": tasks[0], "aggressor_task": tasks[-1],
                                   "victim_rps_phases": [rps.get(tasks[0], 0.0)],
                                   "max_prompt": args.max_prompt, "max_output": args.max_output,
                                   "backbone": args.backbone,
                                   "warmup_burst_secs": args.warmup_burst_secs},
                       failures=failures)
    with (out_dir / "requests.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "idx", "send_s", "prompt_tokens",
                                          "output_tokens", "latency_ms", "status"])
        w.writeheader()
        w.writerows(sorted(per_req, key=lambda r: (r["task"], r["idx"])))
    for t, recs in records.items():
        print(f"  [{t}] {len(recs)} requests recorded")
    if failures:
        print("  Failures: " + ", ".join(f"{k} x{v}" for k, v in sorted(failures.items())))
    return 0 if any(records.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
