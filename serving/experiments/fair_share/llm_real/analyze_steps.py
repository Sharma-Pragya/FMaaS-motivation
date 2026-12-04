#!/usr/bin/env python3
"""fair_share/llm_real — where does the real server's time go? (step log, Step 3)

Reads the server loop's step log (run.sh STEP_LOG=1 -> logs/device_<arm>.steps.jsonl,
written by device/llm_loop.py) over the backlogged part of a run, and compares
it with the profile's cost model (fit_profile.py's LLMTokenCostModel):

  loop      share of wall time the loop is blocked waiting for the engine
            (wait) vs doing its own work (gap: outputs, policy, admission).
            Mostly waiting: the engine (GPU) is the bottleneck. Mostly gap,
            or engine steps covered per loop iteration (k_max) > 1: our loop
            is, and the engine runs short of requests.
  engine    occupancy (requests in the engine) and engine steps: one per loop
            iteration that returned outputs, or k_max if more.
  model     the profile's GPU time for the same work:
                c0 x engine steps + c_p x prompt tokens + c_d x decode tokens
                + c_kv x decode context + c_pq x prompt length^2
            with the costs of the run's config (its adapter included)
            over wall time: the share of the wall time the profile explains.
            ~1: the profile is right for this server. < 1: the server spends
            time the profile does not see; per engine step that time is
            (wall - model) / steps.

Usage (from serving/):
    python experiments/fair_share/llm_real/analyze_steps.py \\
        --profile experiments/fair_share/llm_real/rtxpro4500/server_profile \\
        --run A:D=experiments/fair_share/llm_real/rtxpro4500/adapter_r64/alone/logs/device_alone_qwenA.steps.jsonl \\
        --run B:B=experiments/fair_share/llm_real/rtxpro4500/adapter_r64/alone/logs/device_alone_qwenB.steps.jsonl
(--run NAME:CONFIG=PATH, CONFIG the profile config of that run's requests:
B plain, C rank-8, D rank-64.)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
SERVING_DIR = EXP_DIR.parents[2]
sys.path.insert(0, str(SERVING_DIR))
from device.scheduler import LLMTokenCostModel  # noqa: E402


def load(path: Path) -> list:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass          # a line cut by the server's kill
    return rows


def steady(rows: list, skip_s: float, tail_s: float) -> list:
    """Rows while the engine was full (requests in it >= 95% of the most it
    held; in process mode a backlog can wait in the lanes' slots, not in the
    loop's queues), less the first skip_s and the last tail_s seconds."""
    full = max(r["unfinished"] for r in rows)
    back = [r for r in rows if r["unfinished"] >= 0.95 * full]
    if not back:
        return []
    t0, t1 = back[0]["t"] + skip_s, back[-1]["t"] - tail_s
    return [r for r in rows if t0 <= r["t"] <= t1]


def analyze(name: str, cfg: str, rows: list, model: LLMTokenCostModel) -> dict:
    span_ms = (rows[-1]["t"] - rows[0]["t"]) * 1e3
    wait = sum(r["wait_ms"] for r in rows)
    gap = sum(r["gap_ms"] or 0.0 for r in rows)
    steps = sum(max(r["k_max"], 1) for r in rows if r["outs"] > 0)
    ahead = sum(1 for r in rows if r["k_max"] > 1) / len(rows)
    tot = lambda key: sum(sum(r[key].values()) for r in rows)
    tot_r = lambda r, key: sum(r[key].values()) if r.get(key) else 0
    pre, dec, ctx = tot("pre"), tot("dec"), tot("ctx")
    pre2 = sum(sum((r.get("pre2") or {}).values()) for r in rows)   # older logs: none
    pre_wip = sum(sum((r.get("pre_wip") or {}).values()) for r in rows)
    occ = statistics.mean(r["unfinished"] for r in rows)
    occ_p10 = sorted(r["unfinished"] for r in rows)[len(rows) // 10]
    seqs = statistics.mean(sum(r["seqs"].values()) for r in rows if r["outs"] > 0)
    parts = {"c0 x steps": model.c0 * steps, "c_p x prompt": model.c_p * pre,
             "c_d x decode": model.c_d * dec, "c_kv x context": model.c_kv * ctx,
             "c_pq x prompt^2": model.c_pq * pre2}
    if pre_wip:
        parts["c_p x wip_chunks"] = model.c_p * pre_wip
    model_ms = sum(parts.values())
    # Step classification: true decode-only / hidden non-final chunks / visible mixed.
    has_wip = lambda r: bool((r.get("pre_wip") or {}) and sum((r.get("pre_wip") or {}).values()) > 0)
    n_true_dec  = sum(1 for r in rows if tot_r(r, "dec") > 0 and tot_r(r, "pre") == 0 and not has_wip(r))
    n_hidden_ch = sum(1 for r in rows if has_wip(r) and tot_r(r, "pre") == 0)
    n_vis_mixed = sum(1 for r in rows if tot_r(r, "pre") > 0)
    s = span_ms / 1e3
    print(f"\n=== {name} (config {cfg}): {s:.0f} s backlogged, {len(rows)} loop iterations "
          f"({len(rows) / s:.1f}/s)")
    print(f"  loop    waiting for the engine {wait / span_ms:6.1%}   own work (gap) {gap / span_ms:6.1%}"
          f"   iterations covering > 1 engine step: {ahead:.1%}")
    print(f"  engine  requests in the engine: mean {occ:.0f}, p10 {occ_p10}   "
          f"requests decoding per step {seqs:.0f}   engine steps {steps} ({steps / s:.1f}/s, "
          f"{span_ms / max(steps, 1):.1f} ms each)")
    if pre_wip:
        print(f"  steps   true decode-only {n_true_dec} ({n_true_dec / max(len(rows), 1):.1%})   "
              f"hidden chunks (pre_wip>0) {n_hidden_ch} ({n_hidden_ch / max(len(rows), 1):.1%})   "
              f"visible mixed {n_vis_mixed} ({n_vis_mixed / max(len(rows), 1):.1%})")
    wip_str = f"   wip chunks {pre_wip / s:.0f} tok/s" if pre_wip else ""
    print(f"  work    prompt {pre / s:.0f} tok/s{wip_str}   decode {dec / s:.0f} tok/s   "
          f"mean decode context {ctx / max(dec, 1):.0f}")
    print(f"  model   profile GPU time {model_ms / span_ms:6.1%} of wall time   (" +
          ", ".join(f"{k} {v / span_ms:.1%}" for k, v in parts.items()) + ")")
    print(f"          unexplained {(span_ms - model_ms) / max(steps, 1):.1f} ms per engine step, "
          f"{(span_ms - model_ms) / max(pre + dec, 1) * 1e3:.1f} us per token")
    return {"span_ms": span_ms, "model_ms": model_ms, "steps": steps, "pre": pre, "dec": dec,
            "ctx": ctx, "wait": wait / span_ms}


def profile_path(p: Path) -> Path:
    if p.is_file():
        return p
    for name in ("costs.json", "raw.jsonl"):
        if (p / name).exists() and (name != "costs.json" or "configs" in json.loads((p / name).read_text())):
            return p / name
    raise SystemExit(f"no costs.json (server profile) or raw.jsonl in {p}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", type=Path, required=True,
                    help="costs.json (server profile), raw.jsonl, or a dir with either "
                         "(server_profile/costs.json preferred)")
    ap.add_argument("--run", action="append", required=True, help="NAME:CONFIG=PATH")
    ap.add_argument("--skip", type=float, default=20.0, help="s dropped at the start of the backlog")
    ap.add_argument("--tail", type=float, default=10.0, help="s dropped at its end")
    args = ap.parse_args()

    res = {}
    for spec in args.run:
        head, path = spec.split("=", 1)
        name, cfg = head.split(":")
        rows = steady(load(Path(path)), args.skip, args.tail)
        if len(rows) < 50:
            print(f"[{name}] too few backlogged rows in {path} ({len(rows)})")
            continue
        model = LLMTokenCostModel.load(str(profile_path(args.profile)), cfg)
        res[name] = analyze(name, cfg, rows, model)

    if len(res) == 2:
        (na, a), (nb, b) = res.items()
        # Cost per token of each run's work: wall time measured, model predicted.
        wa, wb = a["span_ms"] / (a["pre"] + a["dec"]), b["span_ms"] / (b["pre"] + b["dec"])
        ma, mb = a["model_ms"] / (a["pre"] + a["dec"]), b["model_ms"] / (b["pre"] + b["dec"])
        print(f"\n=== {na} vs {nb}: cost per token (ms)")
        print(f"  measured (wall)  {na} {wa:.4f}  {nb} {wb:.4f}   ratio {wa / wb:.3f}")
        print(f"  profile model    {na} {ma:.4f}  {nb} {mb:.4f}   ratio {ma / mb:.3f}")
        print(f"  extra wall time per token, not in the model: {na} {(wa - ma) * 1e3:.1f} us  "
              f"{nb} {(wb - mb) * 1e3:.1f} us")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
