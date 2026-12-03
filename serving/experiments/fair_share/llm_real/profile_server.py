#!/usr/bin/env python3
"""fair_share/llm_real — load for the server profile (profile_server.sh).

Drives a running FMVisor server (FCFS, step log on) through a list of load
points. Each point is a closed loop: `conc` requests in flight (split evenly
across the tasks), every request the same size (prompt L tokens, output O
tokens), for `secs` seconds; then the client stops sending and waits for the
requests in flight (drain). The server's step log records what each engine
step did and how long it took; fit_server_profile.py fits the costs from it.

The points are chosen so that the fit can tell the costs apart:
  decode   L=64, O=256, conc 16..256       per pass (c0) vs per decode token (c_d)
  context  L=1024..4096, O=128, conc 64    decode context (c_kv)
  prefill  L=512..3072, O=16               per prompt token (c_p, c_pq)
Ramp-up and drain are kept: every step is a valid measurement of the work it did.

Writes <out>/points.json: one entry per point with its wall-clock window
[ts0, ts1] (ts1 after the drain), sizes, concurrency and requests completed.

Usage (profile_server.sh runs it, from serving/):
    python experiments/fair_share/llm_real/profile_server.py --out DIR \\
        --tasks qwenA --adapters qwenA=qwenA_r64 [--quick]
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

EXP_DIR = Path(__file__).resolve().parent
SERVING_DIR = EXP_DIR.parents[2]
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))

_spec = importlib.util.spec_from_file_location("_llm_real_run", EXP_DIR / "run.py")
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)

# name, L, O, conc (total, split across tasks), secs (full; --quick halves it)
POINTS = [
    ("dec16",   64,  256,  16, 20),
    ("dec64",   64,  256,  64, 20),
    ("dec128",  64,  256, 128, 20),
    ("dec256",  64,  256, 256, 20),
    ("ctx1024", 1024, 128, 64, 20),
    ("ctx2048", 2048, 128, 64, 20),
    ("ctx4096", 4096, 128, 64, 20),
    ("pre512",  512,  16,  64, 15),
    ("pre1536", 1536, 16,  32, 15),
    ("pre3072", 3072, 16,  32, 15),
]


async def run_point(clients, tasks: List[str], pb, L: int, O: int, conc: int, secs: float,
                    id_base: int, req_timeout: float) -> Dict[str, object]:
    per = {t: conc // len(tasks) + (1 if i < conc % len(tasks) else 0) for i, t in enumerate(tasks)}
    done = {t: 0 for t in tasks}
    errs: Dict[str, str] = {}
    t_end = time.time() + secs

    async def worker(t: str, w: int) -> None:
        rid = id_base + tasks.index(t) * 100_000 + w * 1_000
        while time.time() < t_end:
            try:
                resp = await asyncio.wait_for(
                    clients[t]._stub.Infer(_run._proto(t, rid, [L, O], pb)), timeout=req_timeout)
                if not resp.status or resp.status == "ok":
                    done[t] += 1
                else:
                    errs[t] = resp.status
            except Exception as exc:
                errs[t] = f"{type(exc).__name__}: {str(exc)[:100]}"
            rid += 1

    ts0 = time.time()
    await asyncio.gather(*[worker(t, w) for t in tasks for w in range(per[t])])
    ts1 = time.time()
    return {"ts0": round(ts0, 4), "ts1": round(ts1, 4), "per_task": per, "done": done,
            "errors": errs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device-url", default="localhost:8000")
    ap.add_argument("--backbone", default="qwen2.5-3b")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tasks", required=True, help="comma-separated; conc is split across them")
    ap.add_argument("--adapters", required=True, help="task=<adapter dir>|none")
    ap.add_argument("--out", required=True, help="dir for points.json (relative to serving/)")
    ap.add_argument("--quick", action="store_true", help="half the time per point")
    ap.add_argument("--points", default="", help="comma-separated point names (default all)")
    ap.add_argument("--warmup-secs", type=float, default=8.0)
    ap.add_argument("--deploy-timeout", type=float, default=float(os.environ.get("DEPLOY_TIMEOUT", 1800)))
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    adapters = _run._pairs(args.adapters)
    keep = {p for p in args.points.split(",") if p}
    points = [p for p in POINTS if not keep or p[0] in keep]
    out = (SERVING_DIR / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    max_l = max(p[1] for p in points)
    pb = _run.PromptBuilder(args.tokenizer or _run.TOKENIZERS.get(args.backbone, args.backbone), max_l)
    print(f"[Prompt] chat template adds {pb.overhead} tokens")
    asyncio.run(_run.deploy(args.device_url, args.backbone, tasks, adapters, args.deploy_timeout))

    async def _all():
        clients = await _run._connect({t: args.device_url for t in tasks})
        # Warmup (not in any point): CUDA graphs, LoRA slots, allocator.
        await run_point(clients, tasks, pb, 512, 32, 8 * len(tasks), args.warmup_secs, 90_000_000, 300.0)
        res = []
        for i, (name, L, O, conc, secs) in enumerate(points):
            secs = secs / 2 if args.quick else secs
            r = await run_point(clients, tasks, pb, L, O, conc, secs, (i + 1) * 1_000_000, 600.0)
            r.update({"name": name, "L": L, "O": O, "conc": conc, "secs": secs, "tasks": tasks})
            print(f"[Point] {name:8s} L={L:<5d} O={O:<4d} conc={conc:<4d} "
                  f"{r['ts1'] - r['ts0']:5.1f}s  done {r['done']}"
                  + (f"  errors {r['errors']}" if r["errors"] else ""))
            res.append(r)
            (out / "points.json").write_text(json.dumps(res, indent=1))
            await asyncio.sleep(1.0)
        for c in clients.values():
            await c.close()
        return res

    res = asyncio.run(_all())
    bad = [r["name"] for r in res if not sum(r["done"].values())]
    print(f"[Profile] {len(res)} points -> {out / 'points.json'}" + (f"  EMPTY: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
