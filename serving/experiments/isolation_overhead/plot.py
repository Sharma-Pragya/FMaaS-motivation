#!/usr/bin/env python3
"""isolation_overhead/plot.py — Service-time bar chart for the paper.

X-axis: backbones. Y-axis: server-side service time (ms). One bar per arm
(ST / Share / FMVisor, as in sharing_benefit). Bar height = chosen statistic
(mean by default); black error caps mark the p99 tail above the bar height
(when the bar is not already p99). When summary.csv has nvidia-smi memory
(gpu_proc_mem_mb), a GPU-memory bar chart is written too.

Usage:
    python experiments/isolation_overhead/plot.py \
        [--exp-dir experiments/isolation_overhead/t4/results] \
        [--out-dir experiments/isolation_overhead/t4/plots]   \
        [--metric avg|p50|p95|p99]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paper style — aligned with serving/experiments/fair_share/tsfm/plot.py
# (fonts, ticks, grid, PDF embedding) for consistency across paper figures.
# ---------------------------------------------------------------------------

# Series = arms (summary.csv "arm" column). Colors match
# sharing_benefit/tpc/plot.py: single → ST, sharing → Share, fmvisor → FMVisor.
# "none" (batcher bypassed) is a reference arm, drawn only if it was run.
MODE_ORDER  = ["st", "shared", "fmvisor", "none"]
MODE_LABELS = {
    "st":      "ST",
    "shared":  "Share",
    "fmvisor": "FMVisor",
    "none":    "No batcher",
}
MODE_COLORS = {
    "st":      "#A9C7B5",  # sage green
    "shared":  "#F0A500",  # amber
    "fmvisor": "#E06C75",  # pink-red
    "none":    "#888888",  # mid gray
}
# Diagonal hatching on FMVisor for grayscale / light-color distinction
MODE_HATCH = {
    "st":      None,
    "shared":  None,
    "fmvisor": "//",
    "none":    None,
}

# Figure typography (pt) — large for projection / printed poster-scale PDFs
LABEL_FS = 24
TICK_FS = 22
LEGEND_FS = 22
BAR_VALUE_FS = 17

# Pretty backbone names for x-axis tick labels
BACKBONE_LABELS = {
    "momentlarge": "MOMENT-Large",
    "papageip": "PaPaGeiP",
    "dinobase": "DINOv2-Base",
    "swinlarge":"Swin-Large"

}

# Y-axis top (ms): 40 unless the data needs more (then the next multiple of 10).
Y_AXIS_MAX = 40.0


def apply_paper_style() -> None:
    plt.rcParams.update({
        "figure.facecolor":   "white",
        "axes.facecolor":     "white",
        "axes.edgecolor":     "black",
        "axes.labelcolor":    "black",
        "axes.linewidth":     0.7,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "grid.color":         "#cccccc",
        "grid.linestyle":     ":",
        "grid.linewidth":     0.5,
        "grid.alpha":         1.0,
        "xtick.color":        "black",
        "ytick.color":        "black",
        "xtick.direction":    "out",
        "ytick.direction":    "out",
        "xtick.major.width":  0.9,
        "ytick.major.width":  0.9,
        "xtick.major.size":   4.5,
        "ytick.major.size":   4.5,
        "text.color":         "black",
        "font.family":        "sans-serif",
        "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size":          18,
        "axes.titlesize":     20,
        "axes.labelsize":     20,
        "xtick.labelsize":    18,
        "ytick.labelsize":    18,
        "legend.fontsize":    18,
        "legend.frameon":     False,
        "legend.loc":         "upper center",
        "lines.linewidth":    1.6,
        "hatch.linewidth":    0.85,
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
        "figure.dpi":         300,
        "savefig.dpi":        300,
        "savefig.facecolor":  "white",
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.02,
    })


def save_figure(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    print(f"[Plot] saved {out_path.with_suffix('.pdf')}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

METRIC_COL = {
    "avg": "avg_svc_ms",
    "p50": "p50_svc_ms",
    "p95": "p95_svc_ms",
    "p99": "p99_svc_ms",
}
METRIC_LABEL = {
    "avg": "Mean",
    "p50": "Median",
    "p95": "p95",
    "p99": "p99",
}


def plot_service_time(df: pd.DataFrame, out_path: Path, metric: str = "avg") -> None:
    metric_col = METRIC_COL[metric]
    err_col    = "p99_svc_ms"  # p99 cap for visual context (skipped when metric == p99)

    # Stable backbone ordering: first appearance in the CSV
    backbones = list(dict.fromkeys(df["backbone"].tolist()))
    modes     = [m for m in MODE_ORDER if m in df["arm"].unique()]

    x        = np.arange(len(backbones))
    n_modes  = len(modes)
    width    = 0.8 / max(n_modes, 1)

    # Wide/tall enough that 18–20 pt text does not crowd
    fig_w = max(7.0, 1.2 * len(backbones) * max(n_modes, 1) + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, 3.8))

    bar_groups: list[tuple[object, list[float], list[float]]] = []

    for i, mode in enumerate(modes):
        heights = []
        errs    = []
        for bb in backbones:
            row = df[(df["arm"] == mode) & (df["backbone"] == bb)]
            if row.empty:
                heights.append(0.0)
                errs.append(0.0)
                continue
            h = float(row[metric_col].iloc[-1])   # latest run if repeated
            heights.append(h)
            if metric != "p99":
                p99 = float(row[err_col].iloc[-1])
                errs.append(max(0.0, p99 - h))
            else:
                errs.append(0.0)

        offset = (i - (n_modes - 1) / 2) * width
        hatch = MODE_HATCH.get(mode)
        bars = ax.bar(
            x + offset, heights, width,
            color=MODE_COLORS[mode],
            edgecolor="black",
            linewidth=0.6,
            hatch=hatch,
            label=MODE_LABELS[mode],
            yerr=errs if any(e > 0 for e in errs) else None,
            error_kw={
                "ecolor": "black",
                "elinewidth": 0.8,
                "capsize": 4.5,
                "capthick": 1.0,
            },
        )
        bar_groups.append((bars, heights, errs))

    ax.set_xticks(x)
    xtick_labels = [BACKBONE_LABELS.get(bb.lower(), bb) for bb in backbones]
    ax.set_xticklabels(xtick_labels, rotation=0)
    ax.tick_params(axis="both", which="major", labelsize=TICK_FS, width=0.9, length=4.5)
    if metric == "avg":
        ax.set_ylabel("Service time (ms)", fontsize=LABEL_FS)
    else:
        ax.set_ylabel(f"{METRIC_LABEL[metric]} service time (ms)", fontsize=LABEL_FS)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.margins(x=0.02)
    ymax = max(
        float(df[metric_col].max()),
        float(df[err_col].max()) if metric != "p99" else float(df[metric_col].max()),
    )
    # Gap above the error-bar cap (mean + Δ to p99), not above the bar top, so
    # labels do not sit on the interval whiskers.
    label_pad = ymax * 0.045

    for bars, heights, errs in bar_groups:
        for bar, val, err in zip(bars, heights, errs):
            if val <= 0:
                continue
            y_txt = val + err + label_pad
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_txt,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=BAR_VALUE_FS,
                fontweight="semibold",
                color="black",
            )

    # Room above the tallest cap + value label (and the legend row).
    ylim_hi = max(Y_AXIS_MAX, float(np.ceil((ymax * 1.35) / 10.0) * 10.0))
    ax.set_ylim(0, ylim_hi)
    ax.set_yticks(np.arange(0, int(ylim_hi) + 1, 10 if ylim_hi <= 60 else 20))

    ax.legend(
        loc="upper center",
        ncol=len(modes),
        frameon=False,
        fontsize=LEGEND_FS,
        handlelength=1.8,
        columnspacing=1.5,
        borderaxespad=0.4,
    )

    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def plot_gpu_memory(df: pd.DataFrame, out_path: Path) -> None:
    """GPU memory per arm and backbone, from nvidia-smi (all processes on the
    GPU, CUDA contexts included)."""
    backbones = list(dict.fromkeys(df["backbone"].tolist()))
    modes     = [m for m in MODE_ORDER if m in df["arm"].unique()]
    x         = np.arange(len(backbones))
    width     = 0.8 / max(len(modes), 1)
    fig_w = max(7.0, 1.2 * len(backbones) * max(len(modes), 1) + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, 3.8))
    top = 0.0
    for i, mode in enumerate(modes):
        heights = []
        for bb in backbones:
            row = df[(df["arm"] == mode) & (df["backbone"] == bb)]
            heights.append(float(row["gpu_proc_mem_mb"].iloc[-1]) / 1024.0 if not row.empty else 0.0)
        top = max(top, max(heights))
        offset = (i - (len(modes) - 1) / 2) * width
        bars = ax.bar(x + offset, heights, width, color=MODE_COLORS[mode],
                      edgecolor="black", linewidth=0.6, hatch=MODE_HATCH.get(mode),
                      label=MODE_LABELS[mode])
        for bar, val in zip(bars, heights):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, val + top * 0.02,
                        f"{val:.1f}", ha="center", va="bottom",
                        fontsize=BAR_VALUE_FS, fontweight="semibold")
    ax.set_xticks(x)
    ax.set_xticklabels([BACKBONE_LABELS.get(bb.lower(), bb) for bb in backbones])
    ax.tick_params(axis="both", which="major", labelsize=TICK_FS, width=0.9, length=4.5)
    ax.set_ylabel("GPU memory (GB)", fontsize=LABEL_FS)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.margins(x=0.02)
    ax.set_ylim(0, top * 1.45 if top > 0 else 1.0)
    ax.legend(loc="upper center", ncol=len(modes), frameon=False, fontsize=LEGEND_FS,
              handlelength=1.8, columnspacing=1.5, borderaxespad=0.4)
    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Plot isolation_overhead service-time bars")
    parser.add_argument("--exp-dir", type=Path,
                        default=Path(__file__).parent / "results")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).parent / "plots")
    parser.add_argument("--metric", choices=list(METRIC_COL.keys()), default="avg",
                        help="Which service-time statistic to use for bar height (default: avg)")
    args = parser.parse_args()

    csv_path = args.exp_dir / "summary.csv"
    if not csv_path.exists():
        print(f"[ERR] summary.csv not found at: {csv_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(csv_path)
    if "arm" not in df.columns:
        # Older summary.csv (before arms): the isolation mode was the series.
        df["arm"] = df["isolation_mode"]
    required = {"arm", "backbone", METRIC_COL[args.metric], "p99_svc_ms"}
    missing  = required - set(df.columns)
    if missing:
        print(f"[ERR] summary.csv missing columns: {missing}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    apply_paper_style()
    out_path = args.out_dir / f"service_time_by_backbone_{args.metric}.png"
    plot_service_time(df, out_path, metric=args.metric)
    if "gpu_proc_mem_mb" in df.columns and (df["gpu_proc_mem_mb"] > 0).any():
        plot_gpu_memory(df, args.out_dir / "gpu_memory_by_backbone.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
