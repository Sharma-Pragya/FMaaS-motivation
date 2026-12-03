#!/usr/bin/env python3
"""fair_share/llm_real — fit BFQ's token costs from the server profile
(profile_server.sh: <dir>/<cfg>/{device.steps.jsonl, points.json}).

Every loop iteration of the server (one row of the step log) took
wait_ms + gap_ms of wall time and did some work: decode tokens, prompts
finished, their context. BFQ charges an iteration (TokenBFQPolicy.on_step and
select) as

    c0                       once per iteration that produced tokens (a pass)
  + c_d  x decode tokens
  + c_kv x decode context    (each decode token's prompt + tokens before it)
  + c_p  x prompt tokens  +  c_pq x prompt length^2   (per prompt)

so the fit is a linear regression of wall time on those five sums. One row is
noisy (a prompt's chunks run in several iterations but count in the last), so
rows are summed in windows of --window consecutive rows within a load point.
The fit minimises the relative error per window (so short decode steps count
as much as long prefill steps), with all costs >= 0.

Configs B, C, D are fitted jointly: c0, c_p, c_d per config; c_kv and c_pq
(attention, the same with or without an adapter) shared. Then:
  adapter   a_p = c_p(D) - c_p(B), a_d = c_d(D) - c_d(B), a_s = c0(D) - c0(B)
            (r64; r8 from C - B: C runs a rank-8 engine, B a rank-64 one)
  E check   the mixed batch predicted from B's costs + the adapter costs on
            the LoRA task's tokens (a_s once per pass with LoRA work) vs measured
  request   cost of a mean Azure conversation request (1083 / 214 tokens) per
            config at the server's decode batch: D / B is what BFQ charges the
            rank-64 tenant relative to the plain one

Writes <dir>/costs.json:
  configs.<cfg>  {c0, c_p, c_d, c_kv, c_pq}      (LLMTokenCostModel.load)
  adapter.<r>    {a_p, a_d, a_s}
  bfq_adapter.<r>  "a_p:a_d:a_s"                 (--bfq-adapter-ms task=...)

Usage (from serving/):
    python experiments/fair_share/llm_real/fit_server_profile.py \\
        --dir experiments/fair_share/llm_real/rtxpro4500/server_profile
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

COSTS = ("c0", "c_p", "c_d")          # per config
SHARED = ("c_kv", "c_pq")             # shared across configs
LORA_TASK, PLAIN_TASK = "qwenA", "qwenB"
CONV = (1083, 214)                    # Azure conversation mean prompt / output tokens


def _nnls(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    try:
        from scipy.optimize import nnls
        return nnls(A, y, maxiter=50 * A.shape[1])[0]
    except ImportError:              # plain least squares, negatives clipped
        return np.clip(np.linalg.lstsq(A, y, rcond=None)[0], 0.0, None)


def load_rows(path: Path) -> list:
    rows = []
    with path.open() as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def row_feats(r: dict, tasks=None) -> dict:
    """The work of one row (tasks: only these tasks' tokens; None: all)."""
    pick = lambda key: sum(v for t, v in (r.get(key) or {}).items() if tasks is None or t in tasks)
    return {"N": 0, "D": pick("dec"), "Ctx": pick("ctx"), "P": pick("pre"), "P2": pick("pre2")}


def windows(cfg_dir: Path, window: int) -> list:
    """[(point name, measured ms, {feature: sum}, {task: {feature: sum}}, rows)]"""
    pts = json.loads((cfg_dir / "points.json").read_text())
    rows = [r for r in load_rows(cfg_dir / "device.steps.jsonl") if "ts" in r]
    out = []
    for p in pts:
        sel = [r for r in rows if p["ts0"] <= r["ts"] <= p["ts1"]]
        sel = [r for r in sel[1:] if r.get("gap_ms") is not None]   # first: gap includes the idle before
        for i in range(0, len(sel) - window + 1, window):
            w = sel[i:i + window]
            y = sum(r["wait_ms"] + r["gap_ms"] for r in w)
            tot = {"N": 0, "D": 0, "Ctx": 0, "P": 0, "P2": 0, "NL": 0}
            per = {}
            for r in w:
                f = row_feats(r)
                busy = f["D"] + f["P"] > 0
                tot["N"] += busy
                tot["NL"] += busy and (r.get("dec", {}).get(LORA_TASK, 0) + r.get("pre", {}).get(LORA_TASK, 0) > 0)
                for k in ("D", "Ctx", "P", "P2"):
                    tot[k] += f[k]
                for t in set(r.get("dec", {})) | set(r.get("pre", {})):
                    ft = row_feats(r, {t})
                    acc = per.setdefault(t, {"D": 0, "Ctx": 0, "P": 0, "P2": 0})
                    for k in acc:
                        acc[k] += ft[k]
            out.append((p["name"], y, tot, per, len(w)))
    return out


def predict(c: dict, f: dict) -> float:
    return c["c0"] * f["N"] + c["c_d"] * f["D"] + c["c_kv"] * f["Ctx"] + c["c_p"] * f["P"] + c["c_pq"] * f["P2"]


def fit_joint(data: dict) -> dict:
    """data: cfg -> windows. Returns cfg -> {c0, c_p, c_d, c_kv, c_pq}."""
    cfgs = list(data)
    ncol = len(cfgs) * len(COSTS) + len(SHARED)
    A, y = [], []
    for ci, cfg in enumerate(cfgs):
        for _, ms, f, _, _ in data[cfg]:
            row = np.zeros(ncol)
            row[ci * 3:ci * 3 + 3] = (f["N"], f["P"], f["D"])
            row[-2:] = (f["Ctx"], f["P2"])
            A.append(row / ms)       # relative error
            y.append(1.0)
    x = _nnls(np.array(A), np.array(y))
    return {cfg: {"c0": x[ci * 3], "c_p": x[ci * 3 + 1], "c_d": x[ci * 3 + 2],
                  "c_kv": x[-2], "c_pq": x[-1]} for ci, cfg in enumerate(cfgs)}


def report(cfg: str, wins: list, c: dict, pred=None) -> list:
    pred = pred or (lambda f, per: predict(c, f))
    print(f"  {'point':9s} {'windows':>7s} {'ms/row':>7s} {'pred':>7s} {'err':>7s}")
    errs, by = [], {}
    for name, ms, f, per, n in wins:
        b = by.setdefault(name, [0.0, 0.0, 0, 0])
        b[0] += ms; b[1] += pred(f, per); b[2] += n; b[3] += 1
    for name, (ms, pr, n, nw) in by.items():
        e = pr / ms - 1
        errs.append(e)
        print(f"  {name:9s} {nw:7d} {ms / n:7.2f} {pr / n:7.2f} {e:+7.1%}")
    rms = math.sqrt(sum(e * e for e in errs) / max(1, len(errs)))
    print(f"  rms error over points {rms:.1%}")
    return errs


def request_ms(c: dict, L: int, O: int, b: float, a=(0.0, 0.0, 0.0), lora_frac=1.0) -> float:
    """What BFQ charges one request (prompt L, output O) in passes of b decode
    tokens (c0 split per token; a_s split among the pass's LoRA tokens)."""
    prompt = L * (c["c_p"] + c["c_pq"] * L) + L * a[0]
    dec = O * (c["c0"] / b + c["c_d"] + a[1] + a[2] / (b * lora_frac))
    ctx = c["c_kv"] * (O * L + O * O / 2)
    return prompt + dec + ctx


# Configs fitted together (shared c_kv, c_pq): one group per engine rank, so
# adding a group never changes another group's costs.
GROUPS = [("B", "C", "D"), ("B256", "D256")]
# adapter key -> (config with the adapter, plain config on the same kind of engine)
PAIRS = {"r8": ("C", "B"), "r64": ("D", "B"), "r256": ("D256", "B256")}
# mixed config -> (plain config, adapter key, its full-adapter config)
MIXED = {"E": ("B", "r64", "D"), "E256": ("B256", "r256", "D256")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--window", type=int, default=10, help="rows per window")
    ap.add_argument("--decode-batch", type=float, default=127.0,
                    help="decode tokens per pass for the request cost (the diag runs: ~127)")
    args = ap.parse_args()

    data = {}
    for cfg in [c for g in GROUPS for c in g] + list(MIXED):
        d = args.dir / cfg
        if (d / "points.json").exists() and (d / "device.steps.jsonl").exists():
            data[cfg] = windows(d, args.window)
            print(f"[{cfg}] {len(data[cfg])} windows of {args.window} rows")
    if not any(g[0] in data for g in GROUPS):
        raise SystemExit(f"no plain config (B or B256) under {args.dir}")

    fits = {}
    for g in GROUPS:
        if g[0] in data:
            fits.update(fit_joint({k: data[k] for k in g if k in data}))
    print("\n=== Costs (ms): c0 per pass, c_p per prompt token, c_d per decode token, "
          "c_kv per context token, c_pq per prompt token^2")
    for cfg, c in fits.items():
        print(f"  {cfg:5s} c0 {c['c0']:.3f}  c_p {c['c_p']:.5f}  c_d {c['c_d']:.5f}  "
              f"c_kv {c['c_kv']:.2e}  c_pq {c['c_pq']:.2e}")
    for cfg, c in fits.items():
        print(f"\n--- {cfg}: measured vs model per point")
        report(cfg, data[cfg], c)

    adapter, raw = {}, {}
    for r, (cfg, base) in PAIRS.items():
        if cfg in fits and base in fits:
            X, B = fits[cfg], fits[base]
            raw[r] = (X["c_p"] - B["c_p"], X["c_d"] - B["c_d"], X["c0"] - B["c0"])
            adapter[r] = tuple(max(0.0, v) for v in raw[r])
    print("\n=== Adapter costs (ms): a_p per prompt token, a_d per decode token, a_s per pass")
    for r, (ap_, ad, as_) in adapter.items():
        note = "" if raw[r] == adapter[r] else f"   (raw {raw[r][0]:+.5f} {raw[r][1]:+.5f} {raw[r][2]:+.3f}, negatives -> 0)"
        print(f"  {r:4s} a_p {ap_:.5f}  a_d {ad:.5f}  a_s {as_:.3f}   ({PAIRS[r][0]} - {PAIRS[r][1]}){note}")
    if "r8" in adapter:
        print("  (r8 is C - B: C ran a rank-8 engine, B a rank-64 one)")

    e_check = {}
    for mix, (base, r, full) in MIXED.items():
        if mix not in data or r not in adapter:
            continue
        B, a = fits[base], adapter[r]

        def pred_e(f, per, B=B, a=a):
            ms = B["c0"] * f["N"] + a[2] * f["NL"] + B["c_kv"] * f["Ctx"] + B["c_pq"] * f["P2"]
            for t, g in per.items():
                extra = (a[0], a[1]) if t == LORA_TASK else (0.0, 0.0)
                ms += (B["c_p"] + extra[0]) * g["P"] + (B["c_d"] + extra[1]) * g["D"]
            return ms

        print(f"\n--- {mix} (mixed: qwenA {r} + qwenB plain): predicted from {base} + adapter costs")
        errs = report(mix, data[mix], B, pred_e)
        e_check[mix] = sum(errs) / len(errs)
        print(f"  if every token paid the {r} costs ({full}):")
        errs_all = report(mix, data[mix], fits[full], lambda f, per, X=fits[full]: predict(X, f))
        print(f"  mean error: per-task adapter {e_check[mix]:+.1%}, all tokens as {full} "
              f"{sum(errs_all) / len(errs_all):+.1%}  (the smaller one says how the mixed batch behaves)")

    print(f"\n=== Request cost (ms) at the Azure conversation mean ({CONV[0]} / {CONV[1]} tokens), "
          f"{args.decode_batch:.0f} decode tokens per pass")
    for r, (cfg, base) in PAIRS.items():
        if r not in adapter:
            continue
        B = fits[base]
        b_ms = request_ms(B, *CONV, args.decode_batch)
        own = request_ms(fits[cfg], *CONV, args.decode_batch)
        tenant = request_ms(B, *CONV, args.decode_batch, adapter[r], lora_frac=0.5)
        own_share = request_ms(B, *CONV, args.decode_batch, adapter[r], lora_frac=1.0)
        print(f"  {r:4s} plain ({base}) {b_ms:6.1f}   with adapter ({cfg}) {own:6.1f}  = {own / b_ms:.3f} x plain")
        print(f"        BFQ charge in a half-LoRA pass: adapter_pass tenant {tenant / b_ms:.3f} x, "
              f"own {own_share / b_ms:.3f} x")

    out = {
        "source": "server profile (profile_server.sh)",
        "window": args.window,
        "configs": {cfg: {k: float(v) for k, v in c.items()} for cfg, c in fits.items()},
        "adapter": {r: dict(zip(("a_p", "a_d", "a_s"), map(float, v))) for r, v in adapter.items()},
        "adapter_raw": {r: dict(zip(("a_p", "a_d", "a_s"), map(float, v))) for r, v in raw.items()},
        "bfq_adapter": {r: f"{v[0]:.6g}:{v[1]:.6g}:{v[2]:.6g}" for r, v in adapter.items()},
        "e_check_mean_error": e_check,
    }
    path = args.dir / "costs.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\n[fit] -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
