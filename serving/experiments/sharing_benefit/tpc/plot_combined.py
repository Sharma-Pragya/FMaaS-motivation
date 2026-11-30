#!/usr/bin/env python3
"""Combined three-backbone latency panels (a merge of Figures 7 and 8).

Figures 7 and 8 present the same experiment — two tasks sharing a backbone,
swept over per-task request rate — split across two figures and four panels.
This draws all three backbones as one row per statistic:

    latency_mean_3backbones.pdf       mean latency vs RPS/task
    latency_p99_3backbones.pdf        p99  latency vs RPS/task
    latency_mean_bar_3backbones.pdf   the same as grouped bars (SP/Shared/FMVisor),
    latency_p99_bar_3backbones.pdf    from the v2 reruns, broken y axis

Every run writes all four. In the bar versions an arm with no valid result at
a rate is marked in its slot: "OOM" if it failed to start, an x if it ran but
did not serve every request (saturated).

Both are one \\columnwidth wide with a single shared y-axis label and one shared
legend, so the three backbones read as one comparison. The original per-backbone
plots are untouched; this writes to its own output directory.

Usage:
    python experiments/sharing_benefit/tpc/plot_combined.py
    python experiments/sharing_benefit/tpc/plot_combined.py --share-y
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch

import plot as P  # the per-backbone module: loaders, palette, style, exact save

# One \columnwidth. Three panels share it, so each is ~1.11in; the shared y-label
# and (with --share-y) the single tick column buy that width back.
FIG_W = 3.33
FIG_H = 1.30

# Backbone panels, in paper order: (title, task_set, results dir, y caps).
# (short panel title, task_set, results dir). The title is what fits above a
# 0.66in panel: "(a) Moment" is 0.64in at 8pt, "(a) MOMENT-Large" is 1.03in and
# would spill into the neighbouring panel. Full names go in the LaTeX caption.
#
# The last element is {stat: y cap}, overriding LINE_RPS_PLOT_OVERRIDES for that
# panel alone (the table is keyed by task set, and both vision backbones share
# "vision"). Data: the v2 reruns, which have the current arms (Shared = one
# process, threaded; FMVisor). The old runs' plots are in rough/*_old.pdf.
#
# Caps, set against the v2 numbers so that every Shared/FMVisor point is on
# scale and only the saturating curves run off the top:
#   Moment-L  mean 150 / p99 450: every series fits (SP tops at 131 / 417ms).
#   DINOv2-B  mean 300 (SP 286ms at RPS 20 fits) / p99 300: SP leaves at
#             RPS 15-20 (441 / 2042ms); BE (238) and the rest fit. 300 rather
#             than 350 so the ticks land on 100s, not 117/233.
#   Swin-L    mean 300 / p99 1200: Shared and FMVisor reach ~258ms mean and
#             1.0-1.1s p99 at RPS 20 and stay visible; SP (1.7s mean at RPS 15,
#             and it drops requests at RPS 20) and BE (853ms mean at RPS 20) run
#             off the top.
PANELS = [
    ("Moment-L", "tsfm",   "t4/results_tsfm_v2",             {"mean": 150.0, "p99": 450.0}),
    ("DINOv2-B", "vision", "t4/results_vision_v2",           {"mean": 300.0, "p99": 300.0}),
    ("Swin-L",   "vision", "t4/results_vision_swinlarge_v2", {"mean": 300.0, "p99": 1200.0}),
]

NTASKS = 2  # both figures report the two-task co-location


def load_panel(root: Path, task_set: str, stat: str) -> Dict[str, Dict[int, float]]:
    """{series: {rps: value}} for one backbone.

    The loaders in plot.py read two module globals to resolve the single-task
    (ST) baseline, and they differ per task set, so set them before each call.
    """
    P.CURRENT_TASK_SET = task_set
    P.SINGLE_CONDITIONS = P.SINGLE_CONDITIONS_BY_TASK_SET[task_set]

    ntasks_dir = root / f"ntasks_{NTASKS}"
    rps_list = sorted(int(p.name.split("_")[1]) for p in ntasks_dir.glob("rps_*"))
    loader = P.load_mean_latency_for_dir if stat == "mean" else P.load_p99_for_dir

    out: Dict[str, Dict[int, float]] = {}
    for rps in rps_list:
        for series, value in loader(ntasks_dir / f"rps_{rps}").items():
            out.setdefault(series, {})[rps] = value
    return out


def plot_row(base: Path, stat: str, out_path: Path, share_y: bool,
             fig_h: float = FIG_H) -> None:
    data = [(title, ts, load_panel(base / d, ts, stat), caps.get(stat))
            for title, ts, d, caps in PANELS]

    P.apply_paper_style()
    fig, axes = plt.subplots(1, len(PANELS), figsize=(FIG_W, fig_h), sharey=share_y)

    present: List[str] = [s for s in P.SERIES_ORDER
                          if any(s in panel for _, _, panel, _ in data)]

    for idx, (ax, (title, task_set, panel, panel_cap)) in enumerate(zip(axes, data)):
        rps_list = sorted({r for s in panel.values() for r in s})

        # The cap has to be known before drawing, not just before set_ylim: the
        # markers below are unclipped, and an artist tens of thousands of ms off
        # canvas makes tight_layout give up and leave its rect unapplied.
        # Same y scale as the per-backbone Figures 7/8: the panel's own cap where
        # it has one, else the fixed cap from LINE_RPS_PLOT_OVERRIDES, else the
        # same tight data-driven bound. _set_linear_axis_with_endpoint lands the
        # final tick exactly on the top of the axis, so every axis ends on a number.
        cap = panel_cap if panel_cap is not None else P.LINE_RPS_PLOT_OVERRIDES.get(
            task_set, {}).get(NTASKS, {}).get(f"{stat}_ymax")
        vals = [v for pts in panel.values() for v in pts.values()]
        upper = cap if cap is not None else P._tight_linear_upper(max(vals))
        for series in present:
            pts = panel.get(series)
            if not pts:
                continue
            xs = [r for r in rps_list if r in pts]
            # Line clipped at the axis, so an off-scale series runs off the top
            # as it does in the per-backbone figures; markers drawn unclipped but
            # only for in-range points. The first and last x values sit exactly
            # on the axis limits, so a clipped marker there would be drawn as a
            # half circle. plot.py does the same for its edge markers.
            ax.plot(
                xs, [pts[r] for r in xs],
                color=P.SERIES_COLORS[series],
                linestyle=P.SERIES_LINESTYLE[series],
                marker="None",
                linewidth=0.9,
                label=P.SERIES_LABELS[series],
            )
            xin = [r for r in xs if pts[r] <= upper]
            ax.plot(
                xin, [pts[r] for r in xin],
                color=P.SERIES_COLORS[series],
                linestyle="None",
                marker=P.SERIES_MARKER[series],
                markersize=2.2,
                markerfacecolor=P.SERIES_COLORS[series],
                markeredgecolor="black",
                markeredgewidth=0.25,
                clip_on=False,
                zorder=3,
            )
        ax.set_xticks(rps_list)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.set_xlim(rps_list[0], rps_list[-1])
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)

        P._set_linear_axis_with_endpoint(ax, axis="y", lower=0.0, upper=upper,
                                         target_ticks=4, decimals=0)

    # One x-label centred under the row, and one y-label for all three panels,
    # instead of repeating "RPS/task" and "Latency (ms)" three times each.
    # matplotlib 3.3 has no Figure.supxlabel/supylabel (added in 3.4), so place
    # the shared labels directly.
    lab = plt.rcParams["axes.labelsize"]
    fig.text(0.005, 0.615, "Latency (ms)", rotation=90,
             ha="left", va="center", fontsize=lab)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(present),
               frameon=False, fontsize=8.0, markerscale=1.35,
               handlelength=1.5, handletextpad=0.4,
               columnspacing=1.0, borderaxespad=0.0,
               bbox_to_anchor=(0.5, 1.005))

    # rect leaves room for the shared y-label (left), x-label (bottom) and legend (top).
    fig.tight_layout(pad=0.2, rect=(0.055, 0.28, 0.985, 0.885))
    fig.subplots_adjust(wspace=0.55)

    # Panel names go below the shared x-axis label, in subcaption position. They
    # are placed after tight_layout so each sits centred on its final axes; at
    # the bottom row the neighbouring tick labels are no longer alongside, so
    # there is more room here than there was above the panels.
    # "RPS/task" hangs directly under the x tick labels rather than floating
    # midway to the panel names: one tick-label line plus a small pad below the
    # axes, measured in figure fractions so it tracks --height.
    box0 = axes[0].get_position()
    # A tick label occupies its point size plus matplotlib's tick pad and the
    # glyph descent; +7 measured true, +4 left the label overlapping the ticks.
    tick_row = (plt.rcParams["xtick.labelsize"] + 7.0) / (fig.get_size_inches()[1] * 72)
    fig.text(0.55, box0.y0 - tick_row - 0.02, "RPS/task",
             ha="center", va="top", fontsize=lab)

    line_h = lab / (fig.get_size_inches()[1] * 72)
    names_y = box0.y0 - tick_row - 0.02 - line_h - 0.045
    for idx, (ax, (title, _, _, _)) in enumerate(zip(axes, data)):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, names_y,
                 f"({chr(ord('a') + idx)}) {title}",
                 ha="center", va="top", fontsize=lab)
    P.save_figure_exact(fig, out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Bar versions (same look as RTVSntask/plot_combined_ntasks.py's bar figures)
# ---------------------------------------------------------------------------

BAR_FIG_H = 1.35
# The v2 reruns: current arms (Shared = one process, threaded; FMVisor).
# Last element: the y value where each panel's axis breaks, per statistic. Set
# per panel (like PANELS' caps) so that only the far-off SP points (Swin-L
# 1.7s mean / 4.7s p99, DINOv2-B 2.0s p99) cross the break; Shared/FMVisor stay
# below it, where their height reads true.
BAR_PANELS = [
    ("Moment-L", "tsfm",   "t4/results_tsfm_v2",             {"mean": 100.0, "p99": 200.0}),
    ("DINOv2-B", "vision", "t4/results_vision_v2",           {"mean": 100.0, "p99": 200.0}),
    ("Swin-L",   "vision", "t4/results_vision_swinlarge_v2", {"mean": 300.0, "p99": 1200.0}),
]
BAR_HIDDEN_SERIES = {"single", "no_sharing"}   # ST, BE
# Below the break: 0..cap on round ticks. Above it, a short linear segment from
# the cap to the panel's tallest bar rounded up to one significant digit, with
# one tick at its top. Per panel, so a bar just past a low break (DINOv2-B SP
# at 286ms over a 100ms break) is not a sliver under Swin-L's 2000ms top. A
# panel with nothing past its break gets no segment above it.
BAR_TOP_RATIO = 0.25       # height of the segment above the break vs the one below
BAR_BREAK_GAP = 0.12       # gap between the two segments (hspace)
BAR_XTICK_SIZE = 6.5
# A bar is drawn only for a run that served at least this share of the requests
# its trace sent. The client drops requests that pass its 60s timeout without
# recording them, so the mean of the rest would understate the latency.
COMPLETE_FRAC = 0.99


def _sent_requests(cond_dir: Path) -> int:
    """Requests the trace sent to this arm: its tasks' send times, from the
    shared trace in <results>/singles/rps_N/trace.json."""
    rps_dir = cond_dir.parent
    trace = rps_dir.parent.parent / "singles" / rps_dir.name / "trace.json"
    cfg = cond_dir / "run_config.json"
    if not trace.exists() or not cfg.exists():
        return 0
    send = json.loads(trace.read_text())
    return sum(len(send.get(t, [])) for t in json.loads(cfg.read_text())["tasks"])


def _completed_requests(cond_dir: Path) -> int:
    lat = cond_dir / "latencies.csv"
    if not lat.exists():
        return 0
    with lat.open() as f:
        return sum(1 for _ in csv.DictReader(f))


def _never_served(cond_dir: Path) -> bool:
    """The runner gave up on the arm (failure.json / infeasible.json, e.g. out
    of GPU memory) or it completed no request at all."""
    return ((cond_dir / "failure.json").exists() or (cond_dir / "infeasible.json").exists()
            or _completed_requests(cond_dir) == 0)


def _round_tick_count(upper: float) -> int:
    """Fewest ticks (at least 3) from 0 to upper on a round step."""
    for step in (1000, 500, 400, 300, 250, 200, 100, 50, 25, 20, 10, 5):
        if upper % step == 0 and upper / step + 1 >= 3:
            return int(upper / step) + 1
    return 4


def _round_up_1sig(v: float) -> float:
    """Round up to one significant digit: 286 -> 300, 1717 -> 2000."""
    mag = 10.0 ** math.floor(math.log10(v))
    return math.ceil(v / mag) * mag


def _mark_axis_break(top: plt.Axes, bottom: plt.Axes) -> None:
    """The usual // pair on the left spine where the two y segments meet."""
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=4, linestyle="none",
              color="black", mec="black", mew=0.6, clip_on=False, zorder=5)
    top.plot([0], [0], transform=top.transAxes, **kw)
    bottom.plot([0], [1], transform=bottom.transAxes, **kw)


def plot_bar_row(base: Path, stat: str, out_path: Path, fig_h: float = BAR_FIG_H) -> None:
    """Grouped bars, one group per RPS/task, broken y axis at BAR_CAP[stat].

    An arm with no valid bar at a rate is marked in its slot: "OOM" (vertical)
    if it never served, an x if it ran but dropped requests (saturated).
    """
    loaded = []
    for title, task_set, d, caps in BAR_PANELS:
        root = base / d
        panel = load_panel(root, task_set, stat)
        rps_list = sorted(int(p.name.split("_")[1]) for p in (root / f"ntasks_{NTASKS}").glob("rps_*"))
        bars: Dict[str, Dict[int, float]] = {}
        marks: Dict[str, Dict[int, str]] = {}      # {series: {rps: "oom"|"sat"}}
        for rps in rps_list:
            rps_dir = root / f"ntasks_{NTASKS}" / f"rps_{rps}"
            for series in P.SERIES_ORDER:
                cond_dir = rps_dir / series
                if series in BAR_HIDDEN_SERIES or not cond_dir.is_dir():
                    continue
                marks.setdefault(series, {})
                v = panel.get(series, {}).get(rps)
                sent = _sent_requests(cond_dir)
                if v is not None and sent and _completed_requests(cond_dir) >= COMPLETE_FRAC * sent:
                    bars.setdefault(series, {})[rps] = v
                else:
                    marks[series][rps] = "oom" if _never_served(cond_dir) else "sat"
        loaded.append((title, bars, marks, rps_list, caps[stat]))

    P.apply_paper_style()
    # {panel index: top of its segment above the break}, for panels that need one.
    top_hi = {}
    for i, (_, bars, _, _, c) in enumerate(loaded):
        vals = [v for pts in bars.values() for v in pts.values()]
        if max(vals) > c:
            top_hi[i] = _round_up_1sig(max(vals))
    if top_hi:
        fig, grid = plt.subplots(2, len(loaded), figsize=(FIG_W, fig_h), squeeze=False,
                                 gridspec_kw=dict(height_ratios=[BAR_TOP_RATIO, 1.0]))
        tops, axes = list(grid[0]), list(grid[1])
        for i, t in enumerate(tops):
            if i not in top_hi:
                t.set_visible(False)
                tops[i] = None
    else:
        fig, grid = plt.subplots(1, len(loaded), figsize=(FIG_W, fig_h), squeeze=False)
        tops, axes = [None] * len(loaded), list(grid[0])

    order = [s for s in P.SERIES_ORDER if any(s in m for _, _, m, _, _ in loaded)]
    w = 0.8 / len(order)
    bar_kw = dict(edgecolor="black", linewidth=0.25, zorder=2)

    for ax, top, (title, bars, marks, rps_list, cap) in zip(axes, tops, loaded):
        for i, rps in enumerate(rps_list):
            for k, series in enumerate(order):
                x = i + (k - (len(order) - 1) / 2) * w
                v = bars.get(series, {}).get(rps)
                mark = marks.get(series, {}).get(rps)
                if v is not None:
                    color = P.SERIES_COLORS[series]
                    ax.bar(x, min(v, cap), w, color=color, **bar_kw)
                    if v > cap and top is not None:
                        top.bar(x, v - cap, w, bottom=cap, color=color, **bar_kw)
                elif mark == "oom":
                    ax.text(x, cap * 0.02, "OOM", rotation=90, ha="center",
                            va="bottom", fontsize=4.5, color="black")
                elif mark == "sat":
                    ax.text(x, 0, "×", ha="center", va="bottom",
                            fontsize=4.5, color="black")

        for a in (ax, top):
            if a is not None:
                a.set_xlim(-0.5, len(rps_list) - 0.5)
                a.grid(axis="y", zorder=0)
                a.set_axisbelow(True)
        ax.set_xticks(range(len(rps_list)))
        ax.set_xticklabels([str(r) for r in rps_list])
        # Two-digit rates side by side ("15" "20") need a slightly smaller face
        # than the y ticks to keep apart in a 0.8in panel.
        ax.tick_params(axis="x", length=0, labelsize=BAR_XTICK_SIZE, pad=2.0)
        P._set_linear_axis_with_endpoint(ax, axis="y", lower=0.0, upper=cap,
                                         target_ticks=_round_tick_count(cap), decimals=0)
        if top is not None:
            hi = top_hi[axes.index(ax)]
            top.set_ylim(cap, hi)
            top.set_yticks([hi])
            top.yaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
            top.spines["bottom"].set_visible(False)
            top.tick_params(axis="x", bottom=False, labelbottom=False)
            _mark_axis_break(top, ax)

    lab = plt.rcParams["axes.labelsize"]
    handles = [Patch(facecolor=P.SERIES_COLORS[s], edgecolor="black", linewidth=0.25)
               for s in order]
    fig.legend(handles, [P.SERIES_LABELS[s] for s in order],
               loc="upper center", ncol=len(order), frameon=False,
               fontsize=7.5, handlelength=1.2, handletextpad=0.4,
               columnspacing=1.0, borderaxespad=0.0, bbox_to_anchor=(0.5, 1.005))

    fig.tight_layout(pad=0.2, rect=(0.055, 0.378 / fig_h, 0.99, 1.0 - 0.189 / fig_h))
    fig.subplots_adjust(wspace=0.34, hspace=BAR_BREAK_GAP)

    box0 = axes[0].get_position()
    shown_tops = [t for t in tops if t is not None]
    top_y = shown_tops[0].get_position().y1 if shown_tops else box0.y1
    fig.text(0.005, (box0.y0 + top_y) / 2, "Latency (ms)", rotation=90,
             ha="left", va="center", fontsize=lab)
    tick_row = (BAR_XTICK_SIZE + 3.5) / (fig_h * 72)   # smaller labels, pad 2.0
    fig.text(0.53, box0.y0 - tick_row - 0.015 * 1.35 / fig_h, "RPS/task",
             ha="center", va="top", fontsize=lab)
    line_h = lab / (fig_h * 72)
    names_y = box0.y0 - tick_row - (0.015 + 0.04) * 1.35 / fig_h - line_h
    for idx, (ax, (title, _, _, _, _)) in enumerate(zip(axes, loaded)):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, names_y, f"({chr(ord('a') + idx)}) {title}",
                 ha="center", va="top", fontsize=lab)

    P.save_figure_exact(fig, out_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=EXP_DIR,
                    help="Directory holding t4/results_* (default: this experiment dir)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output directory (default: <base>/t4/plots_combined)")
    ap.add_argument("--height", type=float, default=FIG_H,
                    help=f"Figure height in inches (default {FIG_H}).")
    ap.add_argument("--share-y", action="store_true",
                    help="Share one y scale across the three panels. Fine for mean "
                         "(21-277ms); for p99 the DINOv2 SP point at 1720ms flattens "
                         "the other two backbones.")
    args = ap.parse_args()

    out_dir = args.out_dir or (args.base / "t4" / "plots_combined")
    for stat, name in (("mean", "latency_mean_3backbones.pdf"),
                       ("p99",  "latency_p99_3backbones.pdf")):
        plot_row(args.base, stat, out_dir / name, args.share_y, args.height)
    for stat, name in (("mean", "latency_mean_bar_3backbones.pdf"),
                       ("p99",  "latency_p99_bar_3backbones.pdf")):
        plot_bar_row(args.base, stat, out_dir / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
