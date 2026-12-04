#!/usr/bin/env python3
"""Combined fair-share policy figures: TSFM and LLM side by side.

Each panel is one backbone; the FMVisor arms differ only in the scheduling
policy. Same layout as RTVSntask/plot_combined_ntasks.py: one \\columnwidth
figure, one shared legend above, the backbone names as (a)/(b) subcaptions.

    fairshare_policies.pdf             fairness (left axis) and system throughput
                                       (right axis) per policy in the fairness
                                       window, as plot_fmvisor_policies.py's
                                       fmvisor_policies_fairness plot
    fairshare_policies_timeseries.pdf  per-client throughput over time
                                       (rows: client A, client B)

Data, weights w_A:w_B = 3:1 (run dirs as fair_share/tsfm/run.sh and
fair_share/llm/run.sh write them):
    (a) Moment-L  tsfm/results_t4_v2   fmvisor_fcfs, fmvisor_stfq_3_1, fmvisor_3_1
    (b) Qwen-3B   llm/results_l40s     fmvisor_fcfs, fmvisor_vtc_3_1,  fmvisor_3_1
The fairness window and index are plot_fmvisor_policies.py's: phase 2 of a
phased run, the last two thirds of a one-phase run; weighted max-min fairness
(fair_share/tsfm/plot.py: minmax_fairness).

Usage (from serving/):
    python experiments/fair_share/plots_combined.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

FIG_W = 3.33

# (subcaption, results dir under fair_share/, victim task, aggressor task)
PANELS = [
    ("Moment-L", "tsfm/results_t4_v2", "ecgclass", "gestureclass"),
    ("Qwen-3B",  "llm_real/rtxpro4500/plain/seed7",   "qwenA",    "qwenB"),
]
W_A, W_B = 3, 1

# Policies in plot order; a panel shows those it has results for.
POLICIES = ["fmvisor_fcfs", "fmvisor_stfq", "fmvisor_vtc", "fmvisor_bfq"]
SHORT = {"fmvisor_fcfs": "FCFS", "fmvisor_stfq": "STFQ",
         "fmvisor_vtc": "VTC", "fmvisor_bfq": "BFQ"}
CLIENT_COLORS = {"A": "#34495E", "B": "#A9B8C6"}   # client A dark, client B light


def _load(name: str, path: Path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Run-dir lookup, fairness window and metric, policy colors.
POL = _load("fair_share_policy_plot", EXP_DIR / "tsfm" / "plot_fmvisor_policies.py")
P = POL.P   # fair_share/tsfm/plot.py


def apply_paper_style() -> None:
    """RTVSntask/vision/plot.py's paper style."""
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


def save_exact(fig, out: Path) -> None:
    """Save at exactly figsize (no tight bbox), so printed pt == rcParams pt."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out, dpi=300)
        fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"[Plot] Saved: {out} ({fig.get_size_inches()[0]:.2f}in exact)")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_panel(rel_dir: str, victim: str, aggressor: str) -> dict:
    """{policy: {A, B (rps in the window), fairness, recs_A, recs_B}} + meta."""
    base = EXP_DIR / rel_dir
    dirs = POL.run_dirs(base, W_A, W_B)
    if not dirs:
        raise SystemExit(f"[Error] no FMVisor runs under {base}")
    meta = P._read_meta(next(iter(dirs.values())))
    w0, w1 = POL.fairness_window(meta)
    trace = base / "trace.json"
    off_a = P._offered_rate_from_trace(trace, victim, w0, w1)
    off_b = P._offered_rate_from_trace(trace, aggressor, w0, w1)
    out = {}
    for pol in POLICIES:
        if pol not in dirs:
            continue
        ra = P._load_records(dirs[pol], victim)
        rb = P._load_records(dirs[pol], aggressor)
        f = P.minmax_fairness(ra, rb, off_a, off_b, W_A, W_B, w0, w1)
        out[pol] = {
            "A": P._completions_in_window(ra, w0, w1) / (w1 - w0),
            "B": P._completions_in_window(rb, w0, w1) / (w1 - w0),
            "fairness": f if np.isfinite(f) else 0.0,
            "recs_A": ra, "recs_B": rb,
        }
    return {"policies": out, "meta": meta, "window": (w0, w1)}


def _subcaptions(fig, axes, titles, below: float) -> None:
    lab = plt.rcParams["axes.labelsize"]
    for idx, (ax, title) in enumerate(zip(axes, titles)):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, below, f"({chr(ord('a') + idx)}) {title}",
                 ha="center", va="top", fontsize=lab)


# ---------------------------------------------------------------------------
# Figure 1: fairness and throughput bars (as plot_fmvisor_policies.py's
# fmvisor_policies_fairness plot, one panel per backbone)
# ---------------------------------------------------------------------------

def plot_bars(panels, out: Path, fig_h: float) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(FIG_W, fig_h))
    bw = 0.38
    rights = []
    for i, (ax, (title, data)) in enumerate(zip(axes, panels)):
        pols = list(data["policies"])
        x = np.arange(len(pols))
        fair = [data["policies"][p]["fairness"] for p in pols]
        tput = [data["policies"][p]["A"] + data["policies"][p]["B"] for p in pols]
        axr = ax.twinx()
        rights.append(axr)
        ax.bar(x - bw / 2, fair, bw, color=POL.FAIR_COLOR, edgecolor="black",
               linewidth=0.4, zorder=3)
        axr.bar(x + bw / 2, tput, bw, color=POL.TPUT_COLOR, edgecolor="black",
                linewidth=0.4, zorder=3)
        # Fairness is [0, 1]; throughput on round ticks; headroom for the labels.
        ax.set_ylim(0, 1.45)
        ax.set_yticks([0, 0.5, 1.0])
        # Throughput axis aligned with fairness: its round top sits at fairness
        # 1.0 and its half at 0.5, so both share the grid lines.
        top = next(t for t in (20, 40, 60, 80, 100, 120, 140, 160, 200, 240, 300, 400, 500,
                               600, 800, 1000) if t >= max(tput))
        axr.set_ylim(0, top * 1.45)
        axr.set_yticks([0, top / 2, top])
        axr.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
        for xi, v in zip(x, fair):
            ax.text(xi - bw / 2, v + 0.03, f"{v:.2f}", rotation=90, ha="center",
                    va="bottom", fontsize=5.5, color=POL.FAIR_COLOR)
        for xi, v in zip(x, tput):
            axr.text(xi + bw / 2, v + top * 0.03, f"{v:.0f}", rotation=90, ha="center",
                     va="bottom", fontsize=5.5, color=POL.TPUT_COLOR)
        ax.set_xticks(x)
        ax.set_title(rf"$w_A:w_B = {W_A}:{W_B}$", fontsize=7.5, pad=3)
        ax.set_xticklabels([SHORT[p] for p in pols], fontsize=7)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        axr.spines["right"].set_visible(True)
        axr.spines["top"].set_visible(False)
        ax.tick_params(axis="y", colors=POL.FAIR_COLOR)
        axr.tick_params(axis="y", colors=POL.TPUT_COLOR)

    lab = plt.rcParams["axes.labelsize"]
    handles = [Patch(facecolor=POL.FAIR_COLOR, edgecolor="black", linewidth=0.4,
                     label="Fairness"),
               Patch(facecolor=POL.TPUT_COLOR, edgecolor="black", linewidth=0.4,
                     label="Throughput")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.0,
               handlelength=1.5, handletextpad=0.4, columnspacing=1.0,
               borderaxespad=0.0, bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(pad=0.2, rect=(0.055, 0.12, 0.945, 0.875))
    fig.subplots_adjust(wspace=0.62)
    # Axis labels as in the fairness plots (bold, in the bars' colors),
    # centred on the panels once the layout is final.
    box = axes[0].get_position()
    mid = box.y0 + box.height / 2
    fig.text(0.005, mid, "Fairness", rotation=90, ha="left", va="center",
             fontsize=lab, color=POL.FAIR_COLOR, fontweight="bold")
    fig.text(0.995, mid, "Throughput (RPS)", rotation=270, ha="right", va="center",
             fontsize=lab, color=POL.TPUT_COLOR, fontweight="bold")
    # Subcaptions just below the lowest (rotated) policy name.
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    low = min(inv.transform((0, t.get_window_extent().y0))[1]
              for ax in axes for t in ax.get_xticklabels())
    _subcaptions(fig, axes, [t for t, _ in panels], low - 0.02)
    save_exact(fig, out)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: per-client throughput over time
# ---------------------------------------------------------------------------

def plot_timeseries(panels, out: Path, fig_h: float, bin_s: float) -> None:
    fig, axes = plt.subplots(2, len(panels), figsize=(FIG_W, fig_h), sharex="col")
    used = []
    for col, (title, data) in enumerate(panels):
        bounds = data["meta"].get("phase_boundaries_s", [])
        t_end = float(bounds[-1]) if bounds else 180.0
        ymax = 0.0
        for row, key in enumerate(("recs_A", "recs_B")):
            ax = axes[row][col]
            for pol, d in data["policies"].items():
                done = np.array([s + l / 1000.0 for s, l in d[key]])
                c, y = P._bin_rate(done, t_end, bin_s)
                ax.plot(c, y, color=POL.COLORS[pol], linestyle=POL.LINESTYLES[pol],
                        linewidth=0.9, label=SHORT[pol])
                ymax = max(ymax, float(y.max()) if y.size else 0.0)
                if pol not in used:
                    used.append(pol)
            for bnd in bounds[:-1]:
                ax.axvline(bnd, color="black", linewidth=0.4, linestyle=":", zorder=2)
            ax.set_xlim(0, t_end)
            ax.grid(axis="y", zorder=0)
            w = W_A if row == 0 else W_B
            ax.set_title(f"Client {'A' if row == 0 else 'B'} (w={w})", loc="left",
                         fontsize=6.5, pad=1.5)
        top = ymax * 1.12
        for row in range(2):
            axes[row][col].set_ylim(0, top)
            axes[row][col].yaxis.set_major_locator(
                MaxNLocator(nbins=3, integer=True, steps=[1, 2, 2.5, 5, 10]))
        axes[1][col].set_xticks(np.linspace(0, t_end, 4))

    lab = plt.rcParams["axes.labelsize"]
    by_pol = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            by_pol.setdefault(l, h)
    labels = [SHORT[p] for p in POLICIES if p in used]
    fig.legend([by_pol[l] for l in labels], labels, loc="upper center", ncol=len(labels),
               frameon=False, fontsize=7.5, handlelength=1.6, handletextpad=0.4,
               columnspacing=1.0, borderaxespad=0.0, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.2, rect=(0.055, 0.15, 0.985, 0.90), h_pad=0.6)
    fig.subplots_adjust(wspace=0.35)
    # Shared y label (bold, as the throughput plots), centred on the two rows.
    top_box, bot_box = axes[0][0].get_position(), axes[1][0].get_position()
    fig.text(0.005, (bot_box.y0 + top_box.y1) / 2, "Throughput (RPS)", rotation=90,
             ha="left", va="center", fontsize=lab, fontweight="bold")
    box = axes[1][0].get_position()
    tick_row = (plt.rcParams["xtick.labelsize"] + 6.0) / (fig_h * 72)
    fig.text(0.53, box.y0 - tick_row - 0.01, "Time (s)", ha="center", va="top", fontsize=lab)
    line_h = lab / (fig_h * 72)
    _subcaptions(fig, axes[1], [t for t, _ in panels], box.y0 - tick_row - line_h - 0.035)
    save_exact(fig, out)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(EXP_DIR / "plots"))
    ap.add_argument("--height", type=float, default=1.5, help="bar figure height (in)")
    ap.add_argument("--ts-height", type=float, default=2.2, help="timeseries figure height (in)")
    ap.add_argument("--bin-size-s", type=float, default=5.0)
    args = ap.parse_args()

    apply_paper_style()
    panels = []
    for title, rel, va, ag in PANELS:
        data = load_panel(rel, va, ag)
        w0, w1 = data["window"]
        print(f"[{title}] {rel}  window {w0:.0f}-{w1:.0f}s")
        for pol, d in data["policies"].items():
            print(f"    {SHORT[pol]:5s} A={d['A']:6.1f} B={d['B']:6.1f} "
                  f"A/B={d['A'] / max(d['B'], 1e-9):4.2f} fairness={d['fairness']:.3f}")
        panels.append((title, data))

    out = Path(args.out_dir)
    plot_bars(panels, out / "fairshare_policies.pdf", args.height)
    plot_timeseries(panels, out / "fairshare_policies_timeseries.pdf", args.ts_height,
                    args.bin_size_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
