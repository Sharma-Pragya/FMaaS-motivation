#!/usr/bin/env python3
"""memory_isolation/llm/run.py — does a surging app take the victim's KV cache?

One mode per call, against the device server(s) run.sh started
(device/main.py, vLLM step driver). Deploys both apps (each with its LoRA),
warms up, then for --duration s:

    A (victim)    closed loop: --victim-conc requests in flight, a new one
                  sent as soon as one finishes, so it always wants the same
                  KV; with --victim-conc 0, open loop: Poisson --rate-a req/s
    B (surging)   open loop: Poisson --rate-b req/s, from --ramp-at s a
                  linear ramp to --rate-b-max over --ramp-s s, held to the end

Request sizes: the Azure LLM inference trace's conversation service, as
fair_share/llm_real (prompt <= --max-prompt, output <= --max-output tokens;
the server forces the output length with --ignore-eos). Each app draws its
sizes with a fixed seed and B's arrival times are seeded, so every mode sends
the same requests. Every server's Control("stats") is polled every
--stats-period s (StatsPoller, as memory_isolation/vision's): GPU memory,
the engine's weights and KV pool, and per app the KV its requests hold
(device/llm_loop.py kv_snapshot). At --duration the requests still open are
cancelled (status cancelled_at_end).

Output, in --exp-dir:
    events_<mode>.csv   one row per request: task, idx, times (s after t0),
                        sizes, latency, status
    mem_<mode>.jsonl    the stats rows ({"t", "round", "url", **stats})
    summary.jsonl       one line per run (the last line of a mode wins)
--probe-kv: deploy, print "KV_POOL_MB=<MB>" (the first server's vLLM KV
pool) and exit; run.sh sizes FMvisor's per-app budgets from it.

Usage (from serving/; run.sh does this):
    python experiments/memory_isolation/llm/run.py --mode shared \\
        --task-urls A=localhost:8100,B=localhost:8100 \\
        --exp-dir experiments/memory_isolation/llm/results
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
SERVING_DIR = EXP_DIR.parents[2]
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, SERVING_DIR / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Request sizes, prompts, deploy, warm-up: fair_share/llm_real's.
LLM = _load("_llm_real_run", "experiments/fair_share/llm_real/run.py")


# ---------------------------------------------------------------------------
# Arrival times and the stats poller (as memory_isolation/vision/run.py)
# ---------------------------------------------------------------------------

def poisson_times(seed: int, duration: float, rate_fn) -> list:
    """Arrival times of a Poisson process with rate rate_fn(t), by thinning."""
    import numpy as np
    rng = np.random.default_rng(seed)
    r_max = max(rate_fn(t) for t in np.linspace(0, duration, 1000))
    out, t = [], 0.0
    while True:
        t += rng.exponential(1.0 / r_max)
        if t >= duration:
            return out
        if rng.random() * r_max <= rate_fn(t):
            out.append(t)


def rate_fn_for(task: str, a):
    """--rate-a for the victim; for B, --rate-b, from --ramp-at a linear ramp
    over --ramp-s s to --rate-b-max, then held."""
    if task != a.surging:
        return lambda t: a.rate_a

    def f(t: float) -> float:
        if t < a.ramp_at:
            return a.rate_b
        if a.ramp_s <= 0 or t >= a.ramp_at + a.ramp_s:
            return a.rate_b_max
        return a.rate_b + (a.rate_b_max - a.rate_b) * (t - a.ramp_at) / a.ramp_s
    return f


class StatsPoller:
    """Polls Control("stats") on every server every period_s, in a thread
    while the senders run, so it goes on when no request completes.
    Rows: {"t": s after t0, "round": k, "url": ..., **stats}."""

    def __init__(self, urls, t0: float, period_s: float = 0.5):
        import threading
        self.urls, self.t0, self.period_s = sorted(set(urls)), t0, period_s
        self.rows: list = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name="stats", daemon=True)

    def _loop(self) -> None:
        import grpc
        from device.proto import edge_runtime_pb2 as pb, edge_runtime_pb2_grpc as pbg
        stubs = {u: pbg.EdgeRuntimeStub(grpc.insecure_channel(u)) for u in self.urls}
        req = pb.ControlRequest(command="stats", payload_json="")
        k, nxt = 0, time.time()
        while not self._stop.is_set():
            for u, stub in stubs.items():
                try:
                    r = stub.Control(req, timeout=2.0)
                    self.rows.append({"t": round(time.time() - self.t0, 3), "round": k,
                                      "url": u, **json.loads(r.logger_summary)})
                except Exception:
                    pass                # server down or busy: no sample
            k += 1
            nxt += self.period_s
            self._stop.wait(max(0.0, nxt - time.time()))

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=5)


def parse_urls(spec: str) -> dict:
    return {k: str(v) for k, v in LLM._pairs(spec).items()}


async def read_stats(url: str) -> dict:
    c = LLM.EdgeRuntimeClient(url)
    try:
        await c.wait_ready()
        r = await c.control("stats", "", timeout_s=10.0)
        return json.loads(r["logger_summary"])
    finally:
        await c.close()


# ---------------------------------------------------------------------------
# Senders
# ---------------------------------------------------------------------------

async def send_all(a, clients: dict, pb, sizes: dict, times: dict, t0: float) -> list:
    """A and B for --duration s from t0; returns one row per request."""
    import grpc
    rows: list = []
    open_calls: list = []
    stop_at = t0 + a.duration

    async def one(task: str, idx: int, rid: int, size, t_sched: float) -> str:
        row = {"task": task, "idx": idx, "t_sched": round(t_sched - t0, 4),
               "prompt_tokens": size[0], "output_tokens": size[1],
               "t_send": "", "t_done": "", "latency_ms": "", "status": "", "detail": ""}
        try:
            t_send = time.time()
            row["t_send"] = round(t_send - t0, 4)
            resp = await asyncio.wait_for(clients[task]._stub.Infer(LLM._proto(task, rid, size, pb)),
                                          timeout=a.req_timeout)
            t_done = time.time()
            row["t_done"] = round(t_done - t0, 4)
            row["latency_ms"] = round((t_done - t_send) * 1e3, 1)
            row["status"] = resp.status if resp.status and resp.status != "ok" else "ok"
        except asyncio.CancelledError:
            row["status"] = "cancelled_at_end"
            raise
        except grpc.aio.AioRpcError as exc:
            row["status"] = exc.code().name
            row["detail"] = str(exc.details() or "")[:80]
        except Exception as exc:
            row["status"] = type(exc).__name__
            row["detail"] = str(exc)[:80]
        finally:
            rows.append(row)
        return row["status"]

    async def closed_worker(task: str, w: int, base: int) -> None:
        pool = sizes[task]
        k = w
        await asyncio.sleep(max(0.0, t0 - time.time()))
        while time.time() < stop_at:
            if await one(task, k, base + k, pool[k % len(pool)], time.time()) != "ok":
                await asyncio.sleep(0.1)          # a refused / failed request: do not spin
            k += a.victim_conc

    async def open_sender(task: str, base: int) -> None:
        for i, rel in enumerate(times[task]):
            wait = t0 + rel - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            open_calls.append(asyncio.create_task(one(task, i, base + i, sizes[task][i], t0 + rel)))

    senders = [asyncio.create_task(open_sender(a.surging, 2_000_000))]
    if a.victim_conc > 0:
        senders += [asyncio.create_task(closed_worker(a.victim, w, 1_000_000))
                    for w in range(a.victim_conc)]
    else:
        senders.append(asyncio.create_task(open_sender(a.victim, 1_000_000)))
    await asyncio.sleep(max(0.0, stop_at - time.time()))
    # End of the run: whatever is still open is cancelled (the servers are
    # stopped after this; draining B's backlog would take minutes).
    pending = [t for t in senders + open_calls if not t.done()]
    for t in pending:
        t.cancel()
    await asyncio.gather(*senders, *open_calls, return_exceptions=True)
    return rows


async def run_mode(a, task_urls: dict, pb, sizes: dict, times: dict, side: dict) -> tuple:
    """Warm up, then send for --duration s while polling stats: (rows, stats rows)."""
    clients = await LLM._connect(task_urls)
    try:
        if a.warmup_burst_secs > 0:
            done, _ = await LLM.closed_loop(clients, side, pb, a.warmup_burst_secs,
                                            a.warmup_conc, 300.0, 8_000_000)
            print(f"[Warmup] done {done}", flush=True)
            if any(n == 0 for n in done.values()):
                raise RuntimeError(f"warm-up: an app was served nothing: {done}")
        t0 = time.time() + 1.0
        with StatsPoller(set(task_urls.values()), t0, a.stats_period) as poller:
            print(f"[Run] {a.mode}: {a.duration:.0f} s", flush=True)
            rows = await send_all(a, clients, pb, sizes, times, t0)
        return rows, poller.rows
    finally:
        for c in clients.values():
            await c.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, help="shared | fmvisor | partitioned (a label)")
    ap.add_argument("--task-urls", required=True, help="A=host:port,B=host:port")
    ap.add_argument("--victim", default="A")
    ap.add_argument("--surging", default="B")
    ap.add_argument("--backbone", default="qwen2.5-3b")
    ap.add_argument("--tokenizer", default=None, help="default: the backbone's (llm_real TOKENIZERS)")
    ap.add_argument("--adapters", default="A=qwenA,B=qwenB",
                    help="task=<adapter dir> or task=none (the plain model)")
    ap.add_argument("--service", default="conversation", choices=sorted(LLM.SERVICES))
    ap.add_argument("--max-prompt", type=int, default=4096)
    ap.add_argument("--max-output", type=int, default=1024)
    ap.add_argument("--victim-conc", type=int, default=64,
                    help="A's requests in flight (closed loop); 0: open loop at --rate-a")
    ap.add_argument("--rate-a", type=float, default=4.0, help="A, req/s (only with --victim-conc 0)")
    ap.add_argument("--rate-b", type=float, default=1.0, help="B before the ramp, req/s")
    ap.add_argument("--rate-b-max", type=float, default=30.0, help="B after the ramp, req/s")
    ap.add_argument("--ramp-at", type=float, default=60.0, help="s after t0")
    ap.add_argument("--ramp-s", type=float, default=30.0, help="ramp length, s")
    ap.add_argument("--duration", type=float, default=240.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--warmup-burst-secs", type=float, default=15.0)
    ap.add_argument("--warmup-conc", type=int, default=4, help="per app, during warm-up")
    ap.add_argument("--stats-period", type=float, default=0.5)
    ap.add_argument("--req-timeout", type=float, default=None, help="default: 2 x --duration")
    ap.add_argument("--deploy-timeout", type=float, default=1800.0)
    ap.add_argument("--extra", default="{}", help="JSON merged into the summary line")
    ap.add_argument("--probe-kv", action="store_true")
    ap.add_argument("--exp-dir", type=Path, default=EXP_DIR / "results")
    a = ap.parse_args()
    a.req_timeout = a.req_timeout or 2 * a.duration

    task_urls = parse_urls(a.task_urls)
    if set(task_urls) != {a.victim, a.surging}:
        sys.exit(f"--task-urls must name {a.victim} and {a.surging}: {task_urls}")
    adapters = LLM._pairs(a.adapters)
    by_url: dict = {}
    for t, u in task_urls.items():
        by_url.setdefault(u, []).append(t)
    for url, ts in by_url.items():
        asyncio.run(LLM.deploy(url, a.backbone, ts, adapters, a.deploy_timeout))

    if a.probe_kv:
        time.sleep(2.0)                       # the backbone writes its numbers every 0.25 s
        st = asyncio.run(read_stats(next(iter(by_url))))
        kv = (st.get("llm") or {}).get("kv_pool_mb") or 0
        print(f"KV_POOL_MB={kv:.0f}", flush=True)
        return 0 if kv > 0 else 1

    pb = LLM.PromptBuilder(a.tokenizer or LLM.TOKENIZERS.get(a.backbone, a.backbone), a.max_prompt)
    print(f"[Prompt] chat template adds {pb.overhead} tokens", flush=True)
    pool = LLM.load_service(a.service, a.max_prompt, a.max_output)
    times = {a.surging: poisson_times(a.seed + 1, a.duration, rate_fn_for(a.surging, a))}
    if a.victim_conc <= 0:
        times[a.victim] = poisson_times(a.seed, a.duration, lambda t: a.rate_a)
    n_victim = len(times.get(a.victim, [])) or 100_000
    sizes = {a.victim: LLM.draw_sizes(pool, n_victim, a.seed),
             a.surging: LLM.draw_sizes(pool, len(times[a.surging]), a.seed + 1)}
    side = {t: LLM.draw_sizes(pool, 4096, a.seed + 1000 + i) for i, t in enumerate((a.victim, a.surging))}

    try:
        rows, stats = asyncio.run(run_mode(a, task_urls, pb, sizes, times, side))
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    a.exp_dir.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["task"], r["idx"]))
    with (a.exp_dir / f"events_{a.mode}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["task"])
        w.writeheader()
        w.writerows(rows)
    with (a.exp_dir / f"mem_{a.mode}.jsonl").open("w") as f:
        for r in stats:
            f.write(json.dumps(r) + "\n")

    counts: dict = {}
    for r in rows:
        c = counts.setdefault(r["task"], {})
        c[r["status"]] = c.get(r["status"], 0) + 1
    summary = {
        "mode": a.mode, "task_urls": task_urls, "victim": a.victim, "surging": a.surging,
        "backbone": a.backbone, "adapters": {t: adapters.get(t, t) for t in task_urls},
        "service": a.service, "max_prompt": a.max_prompt, "max_output": a.max_output,
        "victim_conc": a.victim_conc, "rate_a": a.rate_a, "rate_b": a.rate_b,
        "rate_b_max": a.rate_b_max, "ramp_at": a.ramp_at, "ramp_s": a.ramp_s,
        "duration": a.duration, "seed": a.seed, "stats_period": a.stats_period,
        "status_counts": counts, **json.loads(a.extra),
    }
    with (a.exp_dir / "summary.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
    for t, c in sorted(counts.items()):
        print(f"  [{t}] " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())), flush=True)
    print(f"  stats rows: {len(stats)}", flush=True)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
