#!/usr/bin/env python3
"""fault_isolation_tsfm/plot.py: single-column fault-recovery figure from run.py
results (same layout as isolation_eval/fault_recovery_mockup.py).

    (a) victims' throughput over time (completed requests per 1 s bin, summed
        over victim tasks), with P's fault marked
    (b) P's downtime: its fault -> its first successful reply after the
        restart (p_downtime_s in summary.jsonl; run with --restart)

Reads <exp-dir>/fault/{summary.jsonl, events_<mode>.csv}; the last summary line
per mode wins. Writes <exp-dir>/fault/fault_recovery.{png,pdf}.

Usage (from serving/, matplotlib >= 3.7):
    python experiments/fault_isolation_tsfm/plot.py \
        --exp-dir experiments/fault_isolation_tsfm/results_t4_n2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP.parent))
from experiments.paper_style import apply_paper_style, figure_size, save_figure  # noqa: E402

MODES = ["sp", "s_be", "fmvisor"]
LABELS = {"sp": "Partitioned", "s_be": "Shared", "fmvisor": "FMvisor"}
COLORS = {"sp": "#4A88C7", "s_be": "#F0A500", "fmvisor": "#E06C75"}
STYLES = {"sp": "--", "s_be": (0, (3, 1, 1, 1)), "fmvisor": "-"}
MARKERS = {"sp": "^", "s_be": "P", "fmvisor": "o"}
EVENT = "#c0392b"


def style(m: str, n: int) -> dict:
    return dict(color=COLORS[m], ls=STYLES[m], lw=1.0, marker=MARKERS[m],
                markersize=2.5, markevery=max(1, n // 6), label=LABELS[m])


def smooth(y, k=3):
    pad = np.pad(y, k // 2, mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def load(fdir: Path):
    summ = {}
    for line in (fdir / "summary.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            summ[d["mode"]] = d           # last run of a mode wins
    events = {}
    for m in summ:
        p = fdir / f"events_{m}.csv"
        if p.exists():
            with p.open() as f:
                events[m] = list(csv.DictReader(f))
    return summ, events


def victim_tput(rows, victims, duration, bin_s):
    edges = np.arange(0, duration + bin_s, bin_s)
    ts = [float(r["t"]) for r in rows
          if r["kind"] == "ok" and r["tenant"] in victims and r["t"]]
    counts, _ = np.histogram(ts, bins=edges)
    return edges[:-1] + bin_s / 2, counts / bin_s


def recovery(s: dict):
    """P's downtime (s): its fault -> its first successful reply after it.
    Older runs without p_downtime_s fall back to the restart's ready signal."""
    if s.get("p_downtime_s") is not None:
        return s["p_downtime_s"]
    for d in s.get("restarts") or []:
        if d.get("recovery_s") is not None:
            return d["recovery_s"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--bin", type=float, default=1.0, help="throughput bin (s)")
    ap.add_argument("--smooth", type=int, default=3, help="moving-average bins (1 = off)")
    a = ap.parse_args()

    fdir = Path(a.exp_dir) / "fault"
    summ, events = load(fdir)
    modes = [m for m in MODES if m in summ and m in events]
    if not modes:
        sys.exit(f"no s_be/sp/fmvisor results in {fdir}")

    apply_paper_style()
    fig = plt.figure(figsize=figure_size(1.0, 0.40))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0])
    ax, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    # (a) Victims' throughput.
    ymax = 0.0
    fault_at = duration = None
    for m in modes:
        s = summ[m]
        fault_at, duration = s["fault_at"], s["duration"]
        x, y = victim_tput(events[m], set(s["victims"]), duration, a.bin)
        y = smooth(y, a.smooth) if a.smooth > 1 else y
        ymax = max(ymax, y.max())
        ax.plot(x, y, **style(m, len(x)))
    top = max(1.0, ymax) * 1.25
    ax.axvline(fault_at, color=EVENT, lw=0.6, ls=":")
    ax.text(fault_at + 0.01 * duration, top * 0.97, "P crashes", color=EVENT,
            fontsize=6, va="top")
    ax.set_xlim(0, duration)
    ax.set_ylim(0, top)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("Time (s)\n(a) Victims' throughput")
    ax.set_ylabel("Victim tput (req/s)")

    # (b) Time until P serves again.
    x = np.arange(len(modes))
    vals = [recovery(summ[m]) for m in modes]
    vmax = max([v for v in vals if v is not None] or [1.0])
    for xi, m, v in zip(x, modes, vals):
        if v is None:
            bx.text(xi, 0.02 * vmax, "n/a", ha="center", va="bottom", fontsize=6)
            continue
        bx.bar(xi, v, width=0.6, color=COLORS[m], lw=0)
        bx.text(xi, v + 0.03 * vmax, f"{v:.1f}", ha="center", va="bottom", fontsize=6)
    bx.set_xticks(x, [LABELS[m] for m in modes], fontsize=5.5)
    bx.tick_params(axis="x", length=0)
    bx.set_ylim(0, vmax * 1.2)
    bx.yaxis.grid(True)
    bx.set_axisbelow(True)
    bx.set_ylabel("Recovery time (s)")
    bx.set_xlabel(" \n(b) Recovery of P")

    fig.align_xlabels([ax, bx])
    hs = [Line2D([], [], **{**style(m, 1), "markevery": None}) for m in modes]
    fig.legend(handles=hs, loc="outside upper center", ncol=len(hs))
    out = fdir / "fault_recovery.png"
    save_figure(fig, out)
    plt.close(fig)
    print(f"wrote {out} (+ .pdf)")


if __name__ == "__main__":
    main()
