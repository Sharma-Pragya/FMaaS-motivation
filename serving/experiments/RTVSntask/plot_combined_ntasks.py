#!/usr/bin/env python3
"""Combined #Tasks-sweep panels for Figures 9 and 10.

Same layout as sharing_benefit/tpc/plot_combined.py: one \\columnwidth row of
panels, a single shared y-axis label, one shared legend above, and the backbone
names as (a)/(b)/(c) subcaptions below the shared x-axis label.

    ntasks_mean_vision_tsfm.pdf       Figure 9  — MOMENT-Large, DINOv2-Base, Swin-Large
    ntasks_mean_llm_vlm.pdf           Figure 10 — Qwen-3B, Qwen2-VL-7B
    ntasks_mean_bar_vision_tsfm.pdf   Figure 9 as grouped bars
    ntasks_mean_bar_llm_vlm.pdf       Figure 10 as grouped bars

Every run writes all four; the line and bar versions read the same data.
In the bar versions an arm with no valid result at a #Tasks is marked in its
slot: "OOM" if it failed to start (out of GPU memory), an x if it ran but did
not serve every request (overloaded SP drops requests that pass the client's
60s timeout, so the mean of the rest would understate its latency). BE is left
out of the bar versions (BAR_HIDDEN_SERIES).

The per-backbone plots are untouched; this writes to its own output directory.
Data comes from the four per-modality modules, which use two different shapes:
tpc/vision expose load_mean_latency_for_dir() per rps dir, llm/vlm expose
load_sweep() returning {rps: {series: {ntasks: {"stats"|"failure"}}}}.

Usage:
    python experiments/RTVSntask/plot_combined_ntasks.py
    python experiments/RTVSntask/plot_combined_ntasks.py --height 1.45
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
import csv
import json
import math
from typing import Dict, List, Tuple

EXP_DIR = Path(__file__).resolve().parent

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch

FIG_W = 3.33
FIG_H = 1.30
BAR_FIG_H = 1.35

# (short title, module kind, results dir, rps, y cap or None for data-driven)
# Results dir: "new|...|old" uses the first that exists — the reruns with the
# current arms (Shared fifo threaded + FMVisor; the _v2 dirs), else the old
# results.
FIG9 = [
    ("Moment-L", "tpc",    "tpc/results_momentlarge_t4|tpc/results_tsfm_t4_v2|tpc/results_tsfm_t4",                5, 300.0),
    ("DINOv2-B", "vision", "vision/results_dinobase-patch_t4|vision/results_dinobase_v2|vision/results_dinobase",  5, 300.0),
    ("Swin-L",   "vision", "vision/results_swinlarge_t4|vision/results_swinlarge_v2|vision/results_swinlarge",     2, 300.0),
]
# Bar versions: where each panel's y axis breaks ({panel title: ms}). Below
# the break the axis runs 0..break on round ticks; a bar past it continues in a
# short linear segment above, which runs up to the tallest such bar (rounded up
# to one significant digit, the same for every broken panel of the figure). A
# panel not listed, or with nothing past its break, gets one full-height axis
# (its panel cap from FIG9/FIG10, else data-driven).
#   Figure 9: break at 100 everywhere; only SP at 4 tasks passes it.
#   Figure 10: Qwen-3B breaks at 1000 so Shared/FMVisor (344-502ms) fill the
#   panel and only SP at 8 tasks (2.4s) goes above. Qwen2-VL-7B does not break:
#   its Shared bars are themselves 1.1-4.6s.
FIG9_BAR_BREAK = {"Moment-L": 100.0, "DINOv2-B": 100.0, "Swin-L": 100.0}
FIG10_BAR_BREAK = {"Qwen-3B": 1000.0}
BAR_TOP_RATIO = 0.25       # height of the segment above the break vs the one below
BAR_BREAK_GAP = 0.12       # gap between the two segments (hspace)
# A bar is drawn only for a run that served at least this share of the
# requests its trace sent; anything less is marked x like a failed run.
COMPLETE_FRAC = 0.99
# Arms left out of the bar versions (the line versions still draw them).
BAR_HIDDEN_SERIES = {"no_sharing"}   # BE


def resolve_dir(spec: str) -> Path:
    """First existing of the '|'-separated candidates under EXP_DIR."""
    cands = [EXP_DIR / d for d in spec.split("|")]
    for c in cands:
        if c.is_dir():
            return c
    return cands[0]
# Qwen-3B: the v2 rerun (RTX Pro 6000, 2/4/8 tasks at 6 RPS/task, with the
# FMVisor arm) if present, else the old L40S sweep (1-9 tasks at 2 RPS/task).
FIG10 = [
    ("Qwen-3B",    "llm", "llm/results_llm_rtxpro6000_qwen3b_v2|llm/results_llm_l40s_qwen3b", 6, 3000.0),
    ("Qwen2-VL-7B", "vlm", "vlm/results_vlm_l40s_qwen2vl7b_eos32",   2, 5000.0),
]

_MODULES: Dict[str, object] = {}
# Legend names for these combined figures only; the per-backbone plots keep
# the labels their own plot.py sets.
LABEL_OVERRIDES = {"no_sharing_tpc": "Partitioned"}


def load_module(kind: str):
    """Import <kind>/plot.py under a unique name (all four are called 'plot')."""
    if kind in _MODULES:
        return _MODULES[kind]
    path = EXP_DIR / kind / "plot.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"rtv_{kind}_plot", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "SERIES_LABELS"):
        mod.SERIES_LABELS.update(LABEL_OVERRIDES)
    _MODULES[kind] = mod
    return mod


def load_panel(kind: str, root: Path, rps: int
               ) -> Tuple[Dict[str, Dict[int, float]], List[int]]:
    """Return ({series: {ntasks: mean latency ms}}, sorted ntasks list)."""
    mod = load_module(kind)
    out: Dict[str, Dict[int, float]] = {}

    if kind in ("tpc", "vision"):
        ns = sorted(int(p.name.split("_")[1]) for p in root.glob("ntasks_*"))
        for n in ns:
            for series, value in mod.load_mean_latency_for_dir(
                    root / f"ntasks_{n}" / f"rps_{rps}").items():
                out.setdefault(series, {})[n] = value
    else:
        sweep = mod.load_sweep(root)
        by_cond = sweep[float(rps)]
        ns = sorted({n for byn in by_cond.values() for n in byn})
        for series, byn in by_cond.items():
            for n, entry in byn.items():
                if "stats" in entry:
                    out.setdefault(series, {})[n] = entry["stats"]["avg"]
    return out, ns


def oom_points(panel: Dict[str, Dict[int, float]], ns: List[int]
               ) -> Dict[str, List[int]]:
    """{series: [ntasks it could not be placed at]} — a gap after real data."""
    fails: Dict[str, List[int]] = {}
    for series, pts in panel.items():
        seen = False
        missing: List[int] = []
        for n in ns:
            if n in pts:
                seen = True
            elif seen:
                missing.append(n)
        if missing:
            fails[series] = missing
    return fails


def load_row(panels):
    """[(title, {series: {ntasks: ms}}, ntasks list, cap)] for one figure row."""
    return [(title, *load_panel(kind, resolve_dir(d), rps), cap)
            for title, kind, d, rps, cap in panels]


def plot_row(panels, out_path: Path, fig_h: float) -> None:
    style = load_module("vision")
    loaded = load_row(panels)

    style.apply_paper_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(FIG_W, fig_h))
    axes = list(axes) if len(panels) > 1 else [axes]

    order = [s for s in style.ACTIVE_SERIES_ORDER
             if any(s in p for _, p, _, _ in loaded)]

    pending_oom = []
    for ax, (title, panel, ns, cap) in zip(axes, loaded):
        # The cap has to be known before drawing: SP runs to ~35,000ms against a
        # 300ms axis, and an unclipped artist that far off canvas makes
        # tight_layout give up entirely (leaving the rect unapplied).
        vals = [v for pts in panel.values() for v in pts.values()]
        upper = cap if cap else style._nice_upper(max(vals) * 1.07)

        curve_points: Dict[int, Dict[str, float]] = {}
        for series in order:
            pts = panel.get(series)
            if not pts:
                continue
            xs = [n for n in ns if n in pts]
            for n in xs:
                curve_points.setdefault(n, {})[series] = pts[n]
            # Line clipped at the axis (so an off-scale series runs off the top,
            # as in the per-backbone figures); markers drawn unclipped but only
            # for in-range points, so the ones on the x limits stay whole.
            ax.plot(xs, [pts[n] for n in xs],
                    color=style.SERIES_COLORS[series],
                    linestyle=style.SERIES_LINESTYLE[series],
                    marker="None", linewidth=0.9,
                    label=style.SERIES_LABELS[series])
            xin = [n for n in xs if pts[n] <= upper]
            ax.plot(xin, [pts[n] for n in xin],
                    color=style.SERIES_COLORS[series],
                    linestyle="None", marker=style.SERIES_MARKER[series],
                    markersize=2.2, markerfacecolor=style.SERIES_COLORS[series],
                    markeredgecolor="black", markeredgewidth=0.25,
                    clip_on=False, zorder=3)

        ax.set_xticks(ns)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.set_xlim(ns[0], ns[-1])
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        style._set_linear_axis_with_endpoint(ax, axis="y", lower=0.0, upper=upper,
                                             target_ticks=_round_tick_count(upper), decimals=0)
        pending_oom.append((ax, oom_points(panel, ns), curve_points))

    lab = plt.rcParams["axes.labelsize"]
    fig.text(0.005, 0.615, "Latency (ms)", rotation=90,
             ha="left", va="center", fontsize=lab)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(order),
               frameon=False, fontsize=8.0, markerscale=1.35,
               handlelength=1.5, handletextpad=0.4, columnspacing=1.0,
               borderaxespad=0.0, bbox_to_anchor=(0.5, 1.005))

    fig.tight_layout(pad=0.2, rect=(0.055, 0.30, 0.985, 0.865))
    fig.subplots_adjust(wspace=0.72)

    # After the layout, not before: _annotate_oom sizes its row step from the
    # axes height in pixels, so annotating first and letting tight_layout shrink
    # the axes underneath makes stacked labels overlap each other.
    for ax, fails, pts in pending_oom:
        style._annotate_oom(ax, fails, pts)

    box0 = axes[0].get_position()
    tick_row = (plt.rcParams["xtick.labelsize"] + 7.0) / (fig.get_size_inches()[1] * 72)
    fig.text(0.55, box0.y0 - tick_row - 0.02, "#Tasks",
             ha="center", va="top", fontsize=lab)

    line_h = lab / (fig.get_size_inches()[1] * 72)
    names_y = box0.y0 - tick_row - 0.02 - line_h - 0.045
    for idx, (ax, (title, _, _, _)) in enumerate(zip(axes, loaded)):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, names_y,
                 f"({chr(ord('a') + idx)}) {title}",
                 ha="center", va="top", fontsize=lab)

    style.save_figure_exact(fig, out_path)
    plt.close(fig)


def served_every_request(cond_dir: Path) -> bool:
    """True if the run answered (almost) every request its trace sent.

    The client drops requests that time out (60s) or error without recording
    them, so an overloaded or crashed arm leaves a latencies.csv that looks
    healthy but covers only the requests that happened to finish. Averaging
    those understates the latency, so such a run is not plotted as a bar.
    """
    lat = cond_dir / "latencies.csv"
    trace = cond_dir.parent / "trace.json"
    if not lat.exists() or not trace.exists():
        return False
    sent = sum(len(v) for v in json.loads(trace.read_text()).values())
    with lat.open() as f:
        done = sum(1 for _ in csv.DictReader(f))
    return sent > 0 and done >= COMPLETE_FRAC * sent


def never_served(cond_dir: Path) -> bool:
    """True if the run never got going: the runner gave up on it
    (failure.json: cuda_oom / kv_cache_insufficient; infeasible.json: a slot
    never loaded its backbone) or it completed no request at all."""
    if (cond_dir / "failure.json").exists() or (cond_dir / "infeasible.json").exists():
        return True
    lat = cond_dir / "latencies.csv"
    if not lat.exists():
        return True
    with lat.open() as f:
        return next(csv.DictReader(f), None) is None


def _round_tick_count(upper: float) -> int:
    """Fewest ticks (at least 3) from 0 to upper on a round step."""
    for step in (2500, 1000, 500, 250, 200, 100, 50, 25, 20, 10, 5):
        if upper % step == 0 and upper / step + 1 >= 3:
            return int(upper / step) + 1
    return 4


def _round_up_1sig(v: float) -> float:
    """Round up to one significant digit: 266 -> 300, 2379 -> 3000."""
    mag = 10.0 ** math.floor(math.log10(v))
    return math.ceil(v / mag) * mag


def _mark_axis_break(top: plt.Axes, bottom: plt.Axes) -> None:
    """The usual // pair on the left spine where the two y segments meet."""
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=4, linestyle="none",
              color="black", mec="black", mew=0.6, clip_on=False, zorder=5)
    top.plot([0], [0], transform=top.transAxes, **kw)
    bottom.plot([0], [1], transform=bottom.transAxes, **kw)


def plot_bar_row(panels, out_path: Path, fig_h: float, breaks: Dict[str, float]) -> None:
    """Same row layout as plot_row, as grouped bars: one group per #Tasks.

    An arm that was run at a #Tasks but has no valid bar is marked in its slot:
    "OOM" (vertical) if it never served (failure.json / infeasible.json, or no
    completed request), an x if it ran but dropped requests (saturated).
    """
    style = load_module("vision")
    loaded = []
    for (title, kind, d, rps, c), (_, panel, ns, _) in zip(panels, load_row(panels)):
        root = resolve_dir(d)
        bars: Dict[str, Dict[int, float]] = {}
        tried: Dict[str, Dict[int, str]] = {}   # {series: {ntasks: "oom"|"sat"}}
        for n in ns:
            rps_dir = root / f"ntasks_{n}" / f"rps_{rps}"
            for series in style.ACTIVE_SERIES_ORDER:
                cond_dir = rps_dir / series
                if series in BAR_HIDDEN_SERIES or not cond_dir.is_dir():
                    continue
                marks = tried.setdefault(series, {})
                v = panel.get(series, {}).get(n)
                if v is not None and served_every_request(cond_dir):
                    bars.setdefault(series, {})[n] = v
                else:
                    marks[n] = "oom" if never_served(cond_dir) else "sat"
        loaded.append((title, bars, tried, ns))

    style.apply_paper_style()
    # Per panel: the y value its axis breaks at, if it has a bar past it.
    brk = []
    for title, bars, _, _ in loaded:
        vals = [v for pts in bars.values() for v in pts.values()]
        b = breaks.get(title)
        brk.append(b if b is not None and max(vals) > b else None)
    fig = plt.figure(figsize=(FIG_W, fig_h))
    if any(b is not None for b in brk):
        gs = fig.add_gridspec(2, len(panels), height_ratios=[BAR_TOP_RATIO, 1.0])
        tops, axes = [], []
        for i, b in enumerate(brk):
            if b is not None:
                tops.append(fig.add_subplot(gs[0, i]))
                axes.append(fig.add_subplot(gs[1, i]))
            else:              # no break: one axis the height of both segments
                tops.append(None)
                axes.append(fig.add_subplot(gs[:, i]))
        top_hi = _round_up_1sig(max(
            v for (_, bars, _, _), b in zip(loaded, brk) if b is not None
            for pts in bars.values() for v in pts.values()))
    else:
        gs = fig.add_gridspec(1, len(panels))
        tops = [None] * len(panels)
        axes = [fig.add_subplot(gs[0, i]) for i in range(len(panels))]

    order = [s for s in style.ACTIVE_SERIES_ORDER
             if any(s in tried for _, _, tried, _ in loaded)]
    w = 0.8 / len(order)
    bar_kw = dict(edgecolor="black", linewidth=0.25, zorder=2)

    for ax, top, (title, bars, tried, ns), panel_cap, b in zip(
            axes, tops, loaded, [p[4] for p in panels], brk):
        vals = [v for pts in bars.values() for v in pts.values()]
        upper = b or panel_cap or style._nice_upper(max(vals) * 1.07)

        for i, n in enumerate(ns):
            for k, series in enumerate(order):
                x = i + (k - (len(order) - 1) / 2) * w
                v = bars.get(series, {}).get(n)
                if v is not None:
                    color = style.SERIES_COLORS[series]
                    ax.bar(x, min(v, upper), w, color=color, **bar_kw)
                    if v > upper and top is not None:
                        top.bar(x, v - upper, w, bottom=upper, color=color, **bar_kw)
                elif tried.get(series, {}).get(n) == "oom":
                    ax.text(x, upper * 0.02, "OOM", rotation=90, ha="center",
                            va="bottom", fontsize=4.5, color="black")
                elif tried.get(series, {}).get(n) == "sat":
                    ax.text(x, 0, "×", ha="center", va="bottom",
                            fontsize=4.5, color="black")

        for a in (ax, top):
            if a is not None:
                a.set_xlim(-0.55, len(ns) - 0.45)
                a.grid(axis="y", zorder=0)
                a.set_axisbelow(True)
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([str(n) for n in ns])
        ax.tick_params(axis="x", length=0)
        # Top tick lands exactly on the upper limit, labelled, on a round step
        # (100 -> 0/50/100, 1000 -> 0/500/1000, 5000 -> 0/2500/5000).
        style._set_linear_axis_with_endpoint(ax, axis="y", lower=0.0, upper=upper,
                                             target_ticks=_round_tick_count(upper),
                                             decimals=0)
        if top is not None:
            top.set_ylim(upper, top_hi)
            top.set_yticks([top_hi])
            top.yaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
            top.spines["bottom"].set_visible(False)
            top.tick_params(axis="x", bottom=False, labelbottom=False)
            _mark_axis_break(top, ax)

    lab = plt.rcParams["axes.labelsize"]

    # Built from the series list, not from axes[0], so an arm absent from the
    # first panel still gets its legend entry.
    handles = [Patch(facecolor=style.SERIES_COLORS[s], edgecolor="black",
                     linewidth=0.25) for s in order]
    fig.legend(handles, [style.SERIES_LABELS[s] for s in order],
               loc="upper center", ncol=len(order), frameon=False,
               fontsize=7.5, handlelength=1.2, handletextpad=0.4,
               columnspacing=1.0, borderaxespad=0.0, bbox_to_anchor=(0.5, 1.005))

    fig.tight_layout(pad=0.2, rect=(0.055, 0.378 / fig_h, 0.99, 1.0 - 0.189 / fig_h))
    fig.subplots_adjust(wspace=0.38, hspace=BAR_BREAK_GAP)

    box0 = axes[0].get_position()
    top_y = max(a.get_position().y1 for a in axes + [t for t in tops if t is not None])
    fig.text(0.005, (box0.y0 + top_y) / 2, "Latency (ms)", rotation=90,
             ha="left", va="center", fontsize=lab)
    tick_row = (plt.rcParams["xtick.labelsize"] + 5.0) / (fig_h * 72)
    fig.text(0.53, box0.y0 - tick_row - 0.015 * 1.35 / fig_h, "#Tasks",
             ha="center", va="top", fontsize=lab)
    line_h = lab / (fig_h * 72)
    names_y = box0.y0 - tick_row - (0.015 + 0.04) * 1.35 / fig_h - line_h
    for idx, (ax, (title, _, _, _)) in enumerate(zip(axes, loaded)):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, names_y,
                 f"({chr(ord('a') + idx)}) {title}",
                 ha="center", va="top", fontsize=lab)

    style.save_figure_exact(fig, out_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=EXP_DIR / "plots_combined")
    ap.add_argument("--height", type=float, default=FIG_H)
    ap.add_argument("--bar-height", type=float, default=BAR_FIG_H)
    args = ap.parse_args()

    plot_row(FIG9,  args.out_dir / "ntasks_mean_vision_tsfm.pdf", args.height)
    plot_row(FIG10, args.out_dir / "ntasks_mean_llm_vlm.pdf",     args.height)
    plot_bar_row(FIG9,  args.out_dir / "ntasks_mean_bar_vision_tsfm.pdf",
                 args.bar_height, FIG9_BAR_BREAK)
    plot_bar_row(FIG10, args.out_dir / "ntasks_mean_bar_llm_vlm.pdf",
                 args.bar_height, FIG10_BAR_BREAK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
