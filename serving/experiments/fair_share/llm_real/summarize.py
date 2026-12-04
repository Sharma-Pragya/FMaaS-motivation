#!/usr/bin/env python3
"""fair_share/llm_real — fairness table of one case, every seed and arm.

GPU-time fairness as plot.py: a tenant's share is its throughput (prompt +
output tokens/s) shared over its throughput alone (<case>/alone), normalised
over the two tenants; fairness = smaller share / larger (1:1 weights).
Two measures of the shared throughput:
  done    requests completed in [--lo, --hi] s of the run (requests.csv);
          noisy (+-0.03): whole requests of ~1,400 tokens count when they end
  steps   tokens served per step (server step log, logs/device_<arm>.steps.jsonl),
          from 20 s after the engine fills until the policy's queue peaks
          (sending stops there; after it, only the tenant with the longer
          backlog is served, so the drain is left out)
Alone throughput: completed requests in [--lo, --hi] of the alone runs (both
measures). Also the A share of requests, VTC tokens and GPU time.

Usage (from serving/):
    python experiments/fair_share/llm_real/summarize.py \\
        --case-dir experiments/fair_share/llm_real/rtxpro4500/adapter_r256
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

A, B = "qwenA", "qwenB"
ARMS = [("fmvisor_fcfs", "FCFS"), ("fmvisor_vtc_1_1", "VTC"),
        ("fmvisor_1_1", "BFQ (tenant)"), ("fmvisor_own_1_1", "BFQ (own)"),
        ("fmvisor_prop_1_1", "BFQ (prop)")]


def completed(path: Path):
    out = []
    for r in csv.DictReader(path.open()):
        if r["status"] == "ok":
            out.append((r["task"], float(r["send_s"]) + float(r["latency_ms"]) / 1e3,
                        int(r["prompt_tokens"]), int(r["output_tokens"])))
    return out


def rate(rows, task, lo, hi, vtc=False, count=False):
    sel = [x for x in rows if x[0] == task and lo <= x[1] < hi]
    if count:
        return len(sel) / (hi - lo)
    return sum(p + (2 if vtc else 1) * o for _, _, p, o in sel) / (hi - lo)


def step_rates(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if not rows:
        return None
    top = max(r["unfinished"] for r in rows)
    full = [r for r in rows if r["unfinished"] >= 0.95 * top]
    t0 = full[0]["t"] + 20
    t1 = max(rows, key=lambda r: r["pending"])["t"]      # sending stops: both backlogged until here
    seg = [r for r in rows if t0 <= r["t"] <= t1]
    if t1 - t0 < 30 or not seg:
        return None
    return {t: sum(r["pre"].get(t, 0) + r["dec"].get(t, 0) for r in seg) / (t1 - t0) for t in (A, B)}


def fairness(ga, gb):
    return min(ga, gb) / max(ga, gb)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", type=Path, required=True)
    ap.add_argument("--lo", type=float, default=60.0)
    ap.add_argument("--hi", type=float, default=180.0)
    args = ap.parse_args()

    alone = {}
    for t in (A, B):
        f = args.case_dir / "alone" / f"alone_{t}" / "requests.csv"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        alone[t] = rate(completed(f), t, args.lo, args.hi)
    print(f"{args.case_dir}: alone tokens/s A {alone[A]:.0f}  B {alone[B]:.0f}  "
          f"(A costs {alone[B] / alone[A]:.3f} x B per token)\n")

    seeds = sorted(p for p in args.case_dir.glob("seed*") if p.is_dir())
    agg = {name: {"done": [], "steps": [], "gpuA": []} for _, name in ARMS}
    print(f"{'seed':7s} {'policy':13s} {'req A':>6s} {'VTC A':>6s} {'GPU A':>6s} "
          f"{'fair(done)':>10s} {'fair(steps)':>11s}")
    for sd in seeds:
        for arm, name in ARMS:
            f = sd / arm / "requests.csv"
            if not f.exists():
                continue
            rows = completed(f)
            lo, hi = args.lo, args.hi
            ga, gb = rate(rows, A, lo, hi) / alone[A], rate(rows, B, lo, hi) / alone[B]
            req = rate(rows, A, lo, hi, count=True) / (rate(rows, A, lo, hi, count=True) + rate(rows, B, lo, hi, count=True))
            vt = rate(rows, A, lo, hi, vtc=True) / (rate(rows, A, lo, hi, vtc=True) + rate(rows, B, lo, hi, vtc=True))
            fd = fairness(ga, gb)
            st = sd / "logs" / f"device_{arm}.steps.jsonl"
            sr = step_rates(st) if st.exists() else None
            fs = fairness(sr[A] / alone[A], sr[B] / alone[B]) if sr else None
            agg[name]["done"].append(fd)
            agg[name]["gpuA"].append(ga / (ga + gb))
            if fs is not None:
                agg[name]["steps"].append(fs)
            print(f"{sd.name:7s} {name:13s} {req:6.1%} {vt:6.1%} {ga / (ga + gb):6.1%} {fd:10.3f} "
                  f"{(f'{fs:.3f}' if fs is not None else '-'):>11s}")
    print(f"\nmean over seeds ({len(seeds)} dirs)")
    print(f"{'policy':13s} {'n':>2s} {'GPU A':>6s} {'fair(done)':>14s} {'fair(steps)':>14s}")
    for _, name in ARMS:
        a = agg[name]
        if not a["done"]:
            continue
        sd_ = lambda xs: f" +-{statistics.stdev(xs):.3f}" if len(xs) > 1 else ""
        steps = f"{statistics.mean(a['steps']):.3f}{sd_(a['steps'])}" if a["steps"] else "-"
        print(f"{name:13s} {len(a['done']):2d} {statistics.mean(a['gpuA']):6.1%} "
              f"{statistics.mean(a['done']):.3f}{sd_(a['done']):>8s} {steps:>14s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
