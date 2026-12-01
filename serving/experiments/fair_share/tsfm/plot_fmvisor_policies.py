#!/usr/bin/env python3
"""fair_share/tsfm — FMVisor scheduling-policy ablation.

Compares the three FMVisor arms of run.sh, which share process isolation and
GPU staging and differ only in the backbone scheduler:

  run dir              label          scheduler   max batch
  fmvisor_fcfs         FMVisor-FCFS   fifo        32
  fmvisor_stfq_<a>_<b> FMVisor-STFQ   stfq        1
  fmvisor_vtc_<a>_<b>  FMVisor-VTC    vtc         (LLM, fair_share/llm_policies)
  fmvisor_<a>_<b>      FMVisor-BFQ    bfq         32

Figures, written to <results-base>/plots/ (PNG + PDF):
  fmvisor_policies_fairness_<tag>    fairness over phase 2 (one-phase runs:
                                     the last two thirds) (left) and system
                                     throughput (right), same metric as plot.py
  fmvisor_policies_throughput_<tag>  completions/s over time, A (top) / B (bottom)
  fmvisor_policies_latency_<tag>     mean latency by send time, A / B
It also prints, and saves as fmvisor_policies_<tag>.csv, a per-phase table of
throughput and p50/p99 latency per client.

Run from serving/:
    python experiments/fair_share/tsfm/plot_fmvisor_policies.py \
        --results-base experiments/fair_share/tsfm/results_t4 --ratio 3:1
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot as P  # noqa: E402  (style + metric helpers shared with plot.py)
import matplotlib.pyplot as plt  # noqa: E402

ARMS = ["fmvisor_fcfs", "fmvisor_stfq", "fmvisor_vtc", "fmvisor_bfq"]
LABELS = {"fmvisor_fcfs": "FMVisor-FCFS",
          "fmvisor_stfq": "FMVisor-STFQ",
          "fmvisor_vtc":  "FMVisor-VTC",
          "fmvisor_bfq":  "FMVisor-BFQ"}
COLORS = {"fmvisor_fcfs": P.COLORS["fcfs"],      # amber, as S-BE (fifo)
          "fmvisor_stfq": "#2E8B57",             # sea green, darker than S-STFQ's sage
          "fmvisor_vtc":  "#4C72B0",             # blue
          "fmvisor_bfq":  P.COLORS["fmvisor"]}   # pink-red, as FMVisor
LINESTYLES = {"fmvisor_fcfs": (0, (3, 1, 1, 1)), "fmvisor_stfq": ":", "fmvisor_vtc": "--",
              "fmvisor_bfq": "-"}
MARKERS = {"fmvisor_fcfs": "P", "fmvisor_stfq": "s", "fmvisor_vtc": "^", "fmvisor_bfq": "o"}

FAIR_COLOR = "#34495E"
TPUT_COLOR = "#E67E22"


def run_dirs(base: Path, w_a: int, w_b: int) -> Dict[str, Path]:
    r = f"{w_a}_{w_b}"
    names = {"fmvisor_fcfs": "fmvisor_fcfs",
             "fmvisor_stfq": f"fmvisor_stfq_{r}",
             "fmvisor_vtc":  f"fmvisor_vtc_{r}",
             "fmvisor_bfq":  f"fmvisor_{r}"}
    out = {}
    for arm, name in names.items():
        if (base / name / "latencies.csv").exists():
            out[arm] = base / name
        else:
            print(f"[Skip] {name}: no latencies.csv")
    return out


def fairness_window(meta: dict) -> Tuple[float, float]:
    """Phase 2 of a phased (noisy-neighbour) run; for a one-phase run
    (fair_share/llm_policies, constant overload) its last two thirds, once
    the queues have built up and the weights decide the split."""
    bounds = [float(b) for b in meta.get("phase_boundaries_s", [])]
    if len(bounds) >= 2:
        return P._phase2_window(meta)
    end = bounds[0] if bounds else 0.0
    return end / 3.0, end


def phase_windows(meta: dict) -> List[Tuple[float, float]]:
    bounds = [0.0] + [float(b) for b in meta.get("phase_boundaries_s", [])]
    return list(zip(bounds[:-1], bounds[1:]))


def _lat_pct(recs, t0, t1, q) -> float:
    lats = [l for s, l in recs if t0 <= s < t1]
    return float(np.percentile(lats, q)) if lats else float("nan")


def summary_rows(dirs: Dict[str, Path], victim: str, aggressor: str, meta: dict,
                 trace: Path, w_a: float, w_b: float) -> List[dict]:
    rows = []
    for arm in ARMS:
        if arm not in dirs:
            continue
        recs = {victim: P._load_records(dirs[arm], victim),
                aggressor: P._load_records(dirs[arm], aggressor)}
        for i, (t0, t1) in enumerate(phase_windows(meta), start=1):
            row = {"arm": LABELS[arm], "phase": i}
            for side, task in (("A", victim), ("B", aggressor)):
                row[f"{side}_offered_rps"] = round(P._offered_rate_from_trace(trace, task, t0, t1), 1)
                row[f"{side}_tput_rps"] = round(P._completions_in_window(recs[task], t0, t1) / (t1 - t0), 1)
                row[f"{side}_p50_ms"] = round(_lat_pct(recs[task], t0, t1, 50), 1)
                row[f"{side}_p99_ms"] = round(_lat_pct(recs[task], t0, t1, 99), 1)
            f = P.minmax_fairness(recs[victim], recs[aggressor],
                                  row["A_offered_rps"], row["B_offered_rps"],
                                  w_a, w_b, t0, t1)
            row["fairness"] = round(f, 3) if np.isfinite(f) else ""
            rows.append(row)
    return rows


def plot_fairness(dirs, victim, aggressor, w_a, w_b, meta, trace, out):
    p0, p1 = fairness_window(meta)
    off_a = P._offered_rate_from_trace(trace, victim, p0, p1)
    off_b = P._offered_rate_from_trace(trace, aggressor, p0, p1)
    arms = [a for a in ARMS if a in dirs]
    fair, tput = [], []
    for arm in arms:
        a = P._load_records(dirs[arm], victim)
        b = P._load_records(dirs[arm], aggressor)
        f = P.minmax_fairness(a, b, off_a, off_b, w_a, w_b, p0, p1)
        fair.append(f if np.isfinite(f) else 0.0)
        tput.append((P._completions_in_window(a, p0, p1)
                     + P._completions_in_window(b, p0, p1)) / max(p1 - p0, 1e-6))

    x, bw = np.arange(len(arms)), 0.38
    fig, axl = plt.subplots(figsize=(3.6, 3.2))
    axr = axl.twinx()
    axr.spines["top"].set_visible(False)
    axr.spines["right"].set_visible(True)
    axl.bar(x - bw / 2, fair, bw, color=FAIR_COLOR, edgecolor="black", linewidth=0.6, zorder=3)
    axr.bar(x + bw / 2, tput, bw, color=TPUT_COLOR, edgecolor="black", linewidth=0.6, zorder=3)
    top = P._nice_ceil(max(tput, default=1.0))
    axl.set_ylim(0, 1.25)          # room for the rotated value labels
    axr.set_ylim(0, top * 1.25)
    axl.set_yticks(np.linspace(0, 1, 5))
    from matplotlib.ticker import MaxNLocator
    axr.set_yticks([v for v in MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(0, top)
                    if 0 <= v <= top * 1.0001])
    axl.set_ylabel("Fairness", color=FAIR_COLOR, fontweight="bold", fontsize=16)
    axr.set_ylabel("Throughput (rps)", color=TPUT_COLOR, fontweight="bold", fontsize=16)
    axl.tick_params(axis="y", colors=FAIR_COLOR, labelsize=14)
    axr.tick_params(axis="y", colors=TPUT_COLOR, labelsize=14)
    axl.set_xticks(x)
    axl.set_xticklabels([LABELS[a] for a in arms], rotation=30, ha="right", fontsize=14)
    axl.grid(axis="y", zorder=0)
    axl.set_title(rf"$w_A:w_B = {w_a:g}:{w_b:g}$", fontsize=15, pad=6)
    for xi, v in zip(x, fair):
        axl.annotate(f"{v:.2f}", (xi - bw / 2, v), xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=11, rotation=90, color=FAIR_COLOR)
    for xi, v in zip(x, tput):
        axr.annotate(f"{v:.0f}", (xi + bw / 2, v), xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=11, rotation=90, color=TPUT_COLOR)
    fig.tight_layout(pad=0.2)
    P.save_figure(fig, out)
    plt.close(fig)


def _two_panel(dirs, victim, aggressor, w_a, w_b, meta, out, kind, bin_s, x_max_s):
    bounds = meta.get("phase_boundaries_s", [])
    t_max = float(bounds[-1]) if bounds else 30.0
    x_lim = float(x_max_s) if x_max_s else P._nice_ceil(t_max)
    arms = [a for a in ARMS if a in dirs]

    data = {(arm, task): P._load_records(dirs[arm], task)
            for arm in arms for task in (victim, aggressor)}
    scale, unit = 1.0, "ms"
    if kind == "latency":
        all_max = max((l for recs in data.values() for _, l in recs), default=0.0)
        if all_max > 2000:
            scale, unit = 1e-3, "s"

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(4.8, 4.2), sharex=True)
    panel_max = 0.0
    for ax, task, lab in ((ax_a, victim, f"Client A (w={w_a:g})"),
                          (ax_b, aggressor, f"Client B (w={w_b:g})")):
        for arm in arms:
            recs = data[(arm, task)]
            if not recs:
                continue
            if kind == "throughput":
                c, y = P._bin_rate(np.array([s + l / 1000.0 for s, l in recs]), x_lim, bin_s)
            else:
                c, y = P._bin_mean(np.array([s for s, _ in recs]),
                                   np.array([l * scale for _, l in recs]), t_max, bin_s)
            ax.plot(c, y, color=COLORS[arm], linestyle=LINESTYLES[arm], marker=MARKERS[arm],
                    markevery=max(1, len(c) // 8), label=LABELS[arm], zorder=3)
            finite = y[np.isfinite(y)]
            if finite.size:
                panel_max = max(panel_max, float(finite.max()))
        P._add_phase_lines(ax, meta, x_lim)
        ax.tick_params(axis="both", labelsize=14)
        ax.text(0.98, 0.92, lab, transform=ax.transAxes, fontweight="bold", va="top",
                ha="right", fontsize=14,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5))
        ax.grid(axis="y")
    y_top = P._nice_ceil(panel_max * 1.08) if panel_max > 0 else 1.0
    for ax in (ax_a, ax_b):
        ax.set_xlim(0, x_lim)
        ax.set_ylim(0, y_top)
    ax_b.set_xlabel("Time (s)", fontsize=16)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.tight_layout(rect=(0.10, 0, 1, 0.92), pad=0.3, h_pad=1.0)
    ylabel = "Throughput (RPS)" if kind == "throughput" else f"Latency ({unit})"
    fig.text(0.0, 0.45, ylabel, fontsize=16, fontweight="bold", rotation=90,
             va="center", ha="left")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=len(handles), frameon=False, handlelength=2.0, columnspacing=0.8,
               fontsize=12)
    P.save_figure(fig, out)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-base", default="experiments/fair_share/tsfm/results_t4")
    ap.add_argument("--ratio", default="3:1", help="w_A:w_B, as WEIGHT_RATIOS in run.sh")
    ap.add_argument("--plot-dir", default=None, help="default: <results-base>/plots")
    ap.add_argument("--victim-task", default="ecgclass")
    ap.add_argument("--aggressor-task", default="gestureclass")
    ap.add_argument("--bin-size-s", type=float, default=2.0)
    ap.add_argument("--x-max-s", type=float, default=0.0,
                    help="x-axis limit in s (0 = past the last phase; raise it to see "
                         "the backlog drain after the trace ends)")
    args = ap.parse_args()

    w_a, w_b = (int(v) for v in args.ratio.split(":"))
    tag = f"{w_a}to{w_b}"
    base = (P.SERVING_DIR / args.results_base).resolve()
    plot_dir = (P.SERVING_DIR / args.plot_dir).resolve() if args.plot_dir else base / "plots"
    dirs = run_dirs(base, w_a, w_b)
    if not dirs:
        print(f"[Error] no FMVisor runs for {args.ratio} under {base}")
        return 1
    meta = P._read_meta(next(iter(dirs.values())))
    trace = base / "trace.json"

    P.apply_paper_style()
    plot_fairness(dirs, args.victim_task, args.aggressor_task, w_a, w_b, meta, trace,
                  plot_dir / f"fmvisor_policies_fairness_{tag}.png")
    for kind in ("throughput", "latency"):
        _two_panel(dirs, args.victim_task, args.aggressor_task, w_a, w_b, meta,
                   plot_dir / f"fmvisor_policies_{kind}_{tag}.png", kind,
                   args.bin_size_s, args.x_max_s)

    rows = summary_rows(dirs, args.victim_task, args.aggressor_task, meta, trace, w_a, w_b)
    if rows:
        out_csv = plot_dir / f"fmvisor_policies_{tag}.csv"
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        cols = list(rows[0])
        print("  ".join(f"{c:>13}" for c in cols))
        for r in rows:
            print("  ".join(f"{str(r[c]):>13}" for c in cols))
        print(f"[Saved] {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
