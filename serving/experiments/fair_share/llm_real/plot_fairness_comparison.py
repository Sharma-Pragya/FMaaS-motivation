#!/usr/bin/env python3
"""Side-by-side fairness comparison: plain (no adapter) vs adapter_r256.

Two panels, each with grouped bars (token fairness, GPU-time fairness) per
policy. Matches the style of plots_combined.py / fairshare_policies.pdf.

Each arm is scored over --window (default 60-120 s after its first engine
step), the period in which both tenants compete, as fair_share/tsfm scores
its phase 2. A step log that holds several runs (a rerun appends to it) is
read from its last run only. Alone throughput (the GPU-time normaliser) is
the alone runs' steady state, engine full.

Usage (from serving/):
    python experiments/fair_share/llm_real/plot_fairness_comparison.py \
        --plain experiments/fair_share/llm_real/rtxpro4500/plain \
        --adapter experiments/fair_share/llm_real/rtxpro4500/adapter_r256
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

A, B = "qwenA", "qwenB"
# Plain: all BFQ modes identical, show one "BFQ"
ARMS_PLAIN = [("fmvisor_fcfs", "FCFS"), ("fmvisor_vtc_1_1", "VTC"),
              ("fmvisor_1_1", "BFQ")]
# Adapter: use BFQ-tenant (GPU-time fair, as in lora_fair_share)
ARMS_ADAPTER = [("fmvisor_fcfs", "FCFS"), ("fmvisor_vtc_1_1", "VTC"),
                ("fmvisor_1_1", "BFQ")]

TOKEN_COLOR = "#34495E"   # dark navy (matches fairness bars in paper)
GPU_COLOR = "#E67E22"     # orange  (matches throughput bars in paper)

FIG_W = 3.33


def apply_paper_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#cccccc", "grid.linestyle": ":", "grid.linewidth": 0.4, "grid.alpha": 1.0,
        "xtick.color": "black", "ytick.color": "black",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "text.color": "black", "font.family": "sans-serif", "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "lines.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.facecolor": "white",
    })


def load_step_log(path: Path, skip_s=20.0, tail_s=10.0):
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if not rows:
        return []
    full = max(r["unfinished"] for r in rows)
    back = [r for r in rows if r["unfinished"] >= 0.95 * full]
    if not back:
        return []
    t0, t1 = back[0]["t"] + skip_s, back[-1]["t"] - tail_s
    return [r for r in rows if t0 <= r["t"] <= t1]


def last_run(rows: list) -> list:
    """A rerun appends to the step log: keep the rows after the last time
    the clock goes backwards (the latest run)."""
    start = 0
    for k in range(1, len(rows)):
        if rows[k]["t"] < rows[k - 1]["t"]:
            start = k
    return rows[start:]


def load_window(path: Path, lo_s: float, hi_s: float) -> list:
    """Rows of the latest run in [lo_s, hi_s] s after its first step."""
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    rows = last_run(rows)
    if not rows:
        return []
    t0 = rows[0]["t"]
    return [r for r in rows if t0 + lo_s <= r["t"] <= t0 + hi_s]


def alone_tps(case_dir: Path) -> dict:
    out = {}
    for task, label in [(A, "alone_qwenA"), (B, "alone_qwenB")]:
        log = case_dir / "alone" / "logs" / f"device_{label}.steps.jsonl"
        if not log.exists():
            continue
        rows = load_step_log(log)
        if len(rows) < 50:
            continue
        span = rows[-1]["t"] - rows[0]["t"]
        pre = sum(sum(r["pre"].values()) for r in rows)
        dec = sum(sum(r["dec"].values()) for r in rows)
        out[task] = (pre + dec) / span
    return out


def arm_tps(step_log: Path, window: tuple) -> dict:
    rows = load_window(step_log, *window)
    if len(rows) < 50:
        return {}
    span = rows[-1]["t"] - rows[0]["t"]
    out = {}
    for task in [A, B]:
        pre = sum(r["pre"].get(task, 0) for r in rows)
        dec = sum(r["dec"].get(task, 0) for r in rows)
        out[task] = (pre + dec) / span
    return out


def compute_fairness(case_dir: Path, arms: list, seed: str = "seed7",
                     window: tuple = (60.0, 120.0)) -> list:
    solo = alone_tps(case_dir)
    if len(solo) < 2:
        print(f"  WARNING: missing alone data in {case_dir}")
        return []
    results = []
    seed_dir = case_dir / seed
    for arm_dir, label in arms:
        log = seed_dir / "logs" / f"device_{arm_dir}.steps.jsonl"
        if not log.exists():
            continue
        tps = arm_tps(log, window)
        if len(tps) < 2:
            continue
        # Token fairness (lora_fair_share formula): weighted max-min on raw tok/s
        #   ratio_t = min(s_t / ideal_t, 1), fairness = min(ratio)/max(ratio)
        #   with 1:1 weights: ideal = cap/2
        tcap = tps[A] + tps[B]
        tr_a = min(2 * tps[A] / tcap, 1.0)
        tr_b = min(2 * tps[B] / tcap, 1.0)
        token_fair = min(tr_a, tr_b) / max(tr_a, tr_b)
        # GPU-time fairness (lora_fair_share formula): weighted max-min on
        #   normalised shares (tok/s shared / tok/s alone)
        ga = tps[A] / solo[A]
        gb = tps[B] / solo[B]
        gcap = ga + gb
        gr_a = min(2 * ga / gcap, 1.0)
        gr_b = min(2 * gb / gcap, 1.0)
        gpu_fair = min(gr_a, gr_b) / max(gr_a, gr_b)
        results.append((label, token_fair, gpu_fair))
    return results


def plot_comparison(plain_data, adapter_data, out: Path) -> None:
    apply_paper_style()
    fig_h = 1.5
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, fig_h), sharey=True)
    bw = 0.38

    panels = [("Homogeneous app.", plain_data),
              ("Heterogeneous app.", adapter_data)]

    for ax, (title, data) in zip(axes, panels):
        labels = [d[0] for d in data]
        token_f = [d[1] for d in data]
        gpu_f = [d[2] for d in data]
        x = np.arange(len(labels))

        ax.bar(x - bw / 2, token_f, bw, color=TOKEN_COLOR, edgecolor="black",
               linewidth=0.4, zorder=3)
        ax.bar(x + bw / 2, gpu_f, bw, color=GPU_COLOR, edgecolor="black",
               linewidth=0.4, zorder=3)

        for xi, v in zip(x, token_f):
            ax.text(xi - bw / 2, v + 0.03, f"{v:.2f}", rotation=90, ha="center",
                    va="bottom", fontsize=5.5, color=TOKEN_COLOR)
        for xi, v in zip(x, gpu_f):
            ax.text(xi + bw / 2, v + 0.03, f"{v:.2f}", rotation=90, ha="center",
                    va="bottom", fontsize=5.5, color=GPU_COLOR)

        ax.set_ylim(0, 1.45)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", colors=TOKEN_COLOR)

    # Shared legend at top
    handles = [Patch(facecolor=TOKEN_COLOR, edgecolor="black", linewidth=0.4,
                     label="Token fairness"),
               Patch(facecolor=GPU_COLOR, edgecolor="black", linewidth=0.4,
                     label="GPU-time fairness")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.0,
               handlelength=1.5, handletextpad=0.4, columnspacing=1.0,
               borderaxespad=0.0, bbox_to_anchor=(0.5, 1.005))

    fig.tight_layout(pad=0.2, rect=(0.055, 0.12, 0.985, 0.875))
    fig.subplots_adjust(wspace=0.15)

    # Bold y-axis labels in the bar color
    lab = plt.rcParams["axes.labelsize"]
    box = axes[0].get_position()
    mid = box.y0 + box.height / 2
    fig.text(0.005, mid, "Fairness", rotation=90, ha="left", va="center",
             fontsize=lab, color=TOKEN_COLOR, fontweight="bold")

    # Subcaptions below x-tick labels
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    low = min(inv.transform((0, t.get_window_extent().y0))[1]
              for ax in axes for t in ax.get_xticklabels())
    titles = [t for t, _ in panels]
    for idx, (ax, title) in enumerate(zip(axes, titles)):
        bx = ax.get_position()
        fig.text(bx.x0 + bx.width / 2, low - 0.02, f"({chr(ord('a') + idx)}) {title}",
                 ha="center", va="top", fontsize=lab)

    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out, dpi=300)
        fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"[Plot] Saved: {out}")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plain", type=Path, required=True, help="case dir for plain (no adapter)")
    ap.add_argument("--adapter", type=Path, required=True, help="case dir for adapter_r256")
    ap.add_argument("--seed", default="seed7")
    ap.add_argument("--out", type=Path, default=None, help="output PDF path")
    ap.add_argument("--window", default="60,120",
                    help="lo,hi: seconds after an arm's first step to score (both tenants compete)")
    args = ap.parse_args()
    window = tuple(float(x) for x in args.window.split(","))

    print("Loading plain case...")
    plain = compute_fairness(args.plain.resolve(), ARMS_PLAIN, args.seed, window)
    print("Loading adapter case...")
    adapter = compute_fairness(args.adapter.resolve(), ARMS_ADAPTER, args.seed, window)

    if not plain:
        print("ERROR: no plain data")
        return 1
    if not adapter:
        print("ERROR: no adapter data")
        return 1

    print(f"\nPlain (no adapter):")
    for label, tf, gf in plain:
        print(f"  {label:15s}  token={tf:.3f}  gpu={gf:.3f}")
    print(f"\nAdapter r256:")
    for label, tf, gf in adapter:
        print(f"  {label:15s}  token={tf:.3f}  gpu={gf:.3f}")

    out = args.out or (args.adapter / "plots" / "fairness_comparison.pdf")
    plot_comparison(plain, adapter, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
