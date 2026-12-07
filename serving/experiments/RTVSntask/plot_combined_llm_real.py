#!/usr/bin/env python3
"""Combined #Tasks-sweep panels for Qwen2.5-3B on the Azure LLM trace (2023).

Same row layout as Figure 10 (plot_combined_ntasks.py, whose plot_row /
plot_bar_row this reuses unchanged): one \\columnwidth row, a shared y label,
the legend above, (a)/(b) subcaptions below. The panels are the two Azure
services, each task drawing its request sizes from that service:

    ntasks_mean_llm_real.pdf       mean latency vs #Tasks, lines
    ntasks_mean_bar_llm_real.pdf   the same as grouped bars (axis break)

Data: llm_real/results_rtxpro6000_{conversation,code} (RTX PRO 6000, 180 s per
arm, SP = MIG + TPC, Shared, FMVisor).

Usage:
    python experiments/RTVSntask/plot_combined_llm_real.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import plot_combined_ntasks as pc

# (title, module kind, results dir, rps per task, line-plot y cap in ms)
PANELS = [
    ("Conversation", "llm_real", "llm_real/results_rtxpro6000_conversation", 1.5, 10000.0),
    ("Code",         "llm_real", "llm_real/results_rtxpro6000_code",         3,   2000.0),
]
# Bar version: axis break per panel (ms); bars past it continue above.
BAR_BREAK = {"Conversation": 10000.0, "Code": 2000.0}


def _three_ticks(upper: float) -> int:
    """Sparser y ticks than Figure 10: the largest round step that still gives
    at least 3 ticks (10000 -> 0/5000/10000, 2000 -> 0/1000/2000)."""
    for step in (5000, 2500, 1000, 500, 250, 100, 50, 25, 10, 5):
        if upper % step == 0 and upper / step + 1 >= 3:
            return int(upper / step) + 1
    return 3


pc._round_tick_count = _three_ticks   # this figure only; plot_combined_ntasks.py unchanged


# -- Saturation ----------------------------------------------------------------
# Here every request finishes (the drain after the send phase lets the queue
# empty), so Figure 10's test (did the run answer every request?) never fires.
# An arm that cannot keep up shows instead as a backlog that grows for the
# whole run: its mean latency then depends on the run length, not on the
# system, so it is not plotted as a number but marked saturated.
#
# Test: completions per second over the last two thirds of the send phase vs.
# the offered rate. Runs that keep up serve >= 0.96 of it; overloaded ones
# <= 0.78 (with latency still rising 2.5-4x from the first third to the last).
SERVED_FRAC = 0.90


def saturated(cond_dir: Path) -> bool:
    req = cond_dir / "requests.csv"
    cfg = cond_dir / "run_config.json"
    if not req.exists() or not cfg.exists():
        return False
    dur = float(json.loads(cfg.read_text())["phase_duration_s"])
    with req.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return False
    offered = len(rows) / dur
    done = [float(r["send_s"]) + float(r["latency_ms"]) / 1e3
            for r in rows if r["status"] == "ok"]
    served = sum(dur / 3 <= t < dur for t in done) / (2 * dur / 3)
    return served < SERVED_FRAC * offered


# Bar version: a saturated run gets plot_bar_row's "x" mark instead of a bar.
_served_every_request = pc.served_every_request
pc.served_every_request = lambda d: _served_every_request(d) and not saturated(d)

# Line version: drop saturated points (the line stops there) ...
_load_panel = pc.load_panel


def _load_panel_unsaturated(kind, root, rps):
    panel, ns = _load_panel(kind, root, rps)
    for series, pts in panel.items():
        for n in list(pts):
            if saturated(root / f"ntasks_{n}" / f"rps_{rps}" / series):
                del pts[n]
    return panel, ns


pc.load_panel = _load_panel_unsaturated

# ... and label them. plot_row marks every gap after real data via
# _annotate_oom, which writes "OOM"; no arm here failed to start, so every gap
# is a saturated run: same placement, the label "Sat." instead.
_style = pc.load_module("vision")
_annotate_oom = _style._annotate_oom


def _annotate_sat(ax, fails, pts):
    n0 = len(ax.texts)
    _annotate_oom(ax, fails, pts)
    for t in ax.texts[n0:]:
        t.set_text("Sat.")


_style._annotate_oom = _annotate_sat


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=pc.EXP_DIR / "plots_combined")
    ap.add_argument("--height", type=float, default=pc.FIG_H)
    ap.add_argument("--bar-height", type=float, default=pc.BAR_FIG_H)
    ap.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = ap.parse_args()

    ext = args.format
    pc.plot_row(PANELS, args.out_dir / f"ntasks_mean_llm_real.{ext}", args.height)
    pc.plot_bar_row(PANELS, args.out_dir / f"ntasks_mean_bar_llm_real.{ext}",
                    args.bar_height, BAR_BREAK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
