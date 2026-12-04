#!/usr/bin/env python3
"""fair_share/llm_real — token share vs. GPU-time share per policy.

One figure per results dir (one CASE, w_A:w_B = 1:1), \\columnwidth wide, in
the style of fair_share/plots_combined.py:

    (a) Tokens     each policy's split of the tokens served, counted as VTC
                   counts them (prompt + 2 x output): VTC's notion of service
    (b) GPU time   each policy's split of the GPU time

One 100% stacked bar per policy (client A dark, client B light), a dashed line
at the fair split. VTC equalises tokens; BFQ equalises GPU time, so where the
tenants' tokens cost the GPU different amounts (CASE=adapter: rank-8 LoRA vs
plain; CASE=shapes: code vs conversation) the two panels disagree.

Window: requests completing in the last two thirds of the send phase (the
fairness window of plot_fmvisor_policies.py for a one-phase run), when both
tenants are backlogged.

GPU time:
    measured   if alone_qwenA / alone_qwenB exist: a tenant's GPU share is its
               throughput (tokens/s) shared divided by its throughput alone,
               normalised over the two tenants.
    estimated  otherwise, from the profiled token prices the run's BFQ arm used
               (config.txt: BFQ profile, config, adapter cost): prompt and
               output tokens at the prices of that tenant's config (A: rank-8 =
               profile config C, B: plain = config B in CASE=adapter). The
               per-pass cost c0 is left out. The panel says "(est.)".

Usage (from serving/):
    python experiments/fair_share/llm_real/plot.py \
        --results experiments/fair_share/llm_real/l40s/adapter_r64/seed7
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
SERVING_DIR = EXP_DIR.parents[2]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

FIG_W = 3.33
FIG_H = 1.55
TASK_A, TASK_B = "qwenA", "qwenB"
VTC_OUTPUT_WEIGHT = 2   # VTC's price of an output token, in prompt tokens

# Arm directory -> short policy name, in plot order (1:1 runs).
ARMS = [("fmvisor_fcfs", "FCFS"), ("fmvisor_vtc_1_1", "VTC"), ("fmvisor_1_1", "BFQ")]
CLIENT_COLORS = {"A": "#34495E", "B": "#A9B8C6"}   # as fair_share/plots_combined.py
CASE_LABELS = {   # legend text per case: what distinguishes A from B
    "plain":   ("A: plain", "B: plain"),
    "adapter": ("A: rank-8 LoRA", "B: no adapter"),
    "adapter_r64": ("A: rank-64 LoRA", "B: no adapter"),
    "adapter_r256": ("A: rank-256 LoRA", "B: no adapter"),
    "shapes":  ("A: code", "B: conversation"),
    "same":    ("A", "B"),
}


def apply_paper_style() -> None:
    """RTVSntask/vision/plot.py's paper style (as fair_share/plots_combined.py)."""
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
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out, dpi=300)
        fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"[Plot] Saved: {out} ({fig.get_size_inches()[0]:.2f}in exact)")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def read_config(results: Path) -> dict:
    """CASE, duration, BFQ profile / config / adapter costs from config.txt.
    A rerun appends a second block: the last value of each field wins."""
    text = (results / "config.txt").read_text()
    cfg = {"case": "same", "duration": 180.0, "profile": None, "bfq_config": "C",
           "adapter_ms": {}, "adapters": {}}

    def last(pattern):
        found = re.findall(pattern, text)
        return found[-1] if found else None

    cfg["case"] = last(r"Case: (\w+)") or cfg["case"]
    cfg["duration"] = float(last(r"Duration (\d+(?:\.\d+)?)s") or cfg["duration"])
    adapters = last(r"adapters: (\S+)")
    if adapters:
        cfg["adapters"] = dict(kv.split("=") for kv in adapters.split(","))
    # BFQ's settings from the last block that ran the BFQ arm (condition
    # "fmvisor"): a later rerun of other arms logs run.sh's default profile.
    bfq = None
    for block in text.split("Experiment config"):
        conds = re.search(r"Conditions: (\S+)", block)
        m = re.search(r"BFQ profile: (\S+) \(config (\w+)\)\s+adapter ms: (\S+)", block)
        if m and conds and "fmvisor" in conds.group(1).split(","):
            bfq = m.groups()
    bfq = bfq or last(r"BFQ profile: (\S+) \(config (\w+)\)\s+adapter ms: (\S+)")
    if bfq:
        cfg["profile"], cfg["bfq_config"], ams = bfq
        cfg["adapter_ms"] = ({} if ams == "none" else
                             {k: float(v) for k, v in (kv.split("=") for kv in ams.split(","))})
    return cfg


def adapter_rank(cfg: dict) -> int:
    """Rank of tenant A's adapter from its directory name (qwenA_r64 -> 64);
    the plain qwenA adapters are rank 8."""
    m = re.search(r"r(\d+)$", cfg["adapters"].get(TASK_A, ""))
    return int(m.group(1)) if m else 8


def tokens_in_window(arm_dir: Path, lo: float, hi: float) -> dict:
    """{task: (prompt tokens, output tokens, requests)} of requests completing in [lo, hi)."""
    out = {}
    with (arm_dir / "requests.csv").open() as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok":
                continue
            done = float(r["send_s"]) + float(r["latency_ms"]) / 1e3
            if lo <= done < hi:
                p, o, n = out.get(r["task"], (0, 0, 0))
                out[r["task"]] = (p + int(r["prompt_tokens"]), o + int(r["output_tokens"]), n + 1)
    return out


def find_profile(cfg: dict) -> str:
    """The profile path(s) in config.txt are the run machine's; find them here.
    Several, comma-separated, come back comma-separated."""
    found = []
    for s in cfg["profile"].split(","):
        p = Path(s)
        parts = p.parts
        if not p.exists() and "experiments" in parts:
            p = SERVING_DIR.joinpath(*parts[parts.index("experiments"):])
        if not p.exists():
            raise SystemExit(f"[Error] BFQ profile not found: {s}")
        found.append(str(p))
    return ",".join(found)


def token_prices(cfg: dict) -> dict:
    """{task: (ms per prompt token, ms per output token)} for the GPU-time estimate."""
    sys.path.insert(0, str(SERVING_DIR))
    from device.scheduler import LLMTokenCostModel
    prof = find_profile(cfg)
    if cfg["case"].startswith("adapter"):
        # A has the adapter (rank 8: profile config C, rank 64: config D), B
        # none (config B): the profiled prices of each, not BFQ's base +
        # averaged a_i.
        a_cfg = "D" if adapter_rank(cfg) == 64 else "C"
        a, b = LLMTokenCostModel.from_jsonl(str(prof), a_cfg), LLMTokenCostModel.from_jsonl(str(prof), "B")
        return {TASK_A: (a.c_p, a.c_d), TASK_B: (b.c_p, b.c_d)}
    m = LLMTokenCostModel.from_jsonl(str(prof), cfg["bfq_config"])
    return {t: (m.c_p, m.c_d) for t in (TASK_A, TASK_B)}


# An alone run measures a tenant's capacity only if it kept the GPU busy: it
# must serve less than it was sent (completions in the window below this
# fraction of the offered rate). Otherwise its throughput is just its send rate.
ALONE_SATURATED_FRAC = 0.95


def alone_capacity(run: Path, task: str, dur: float, lo: float, hi: float):
    """Tokens/s the tenant got alone in [lo, hi), or None if the run is
    missing or was not saturated."""
    if not (run / "requests.csv").exists():
        return None
    with (run / "requests.csv").open() as f:
        sent = sum(1 for r in csv.DictReader(f) if r["task"] == task)
    p, o, n = tokens_in_window(run, lo, hi).get(task, (0, 0, 0))
    offered = sent / dur
    served = n / (hi - lo)
    if served >= ALONE_SATURATED_FRAC * offered:
        print(f"[Warn] {run.parent.name}/{run.name}: not saturated (served {served:.2f} of "
              f"{offered:.2f} rps offered): not a capacity, not used")
        return None
    return (p + o) / (hi - lo)


def load(results: Path, alone_dirs: list) -> dict:
    cfg = read_config(results)
    dur = cfg["duration"]
    lo, hi = dur / 3, dur
    arms = [(d, name) for d, name in ARMS if (results / d / "requests.csv").exists()]
    if not arms:
        raise SystemExit(f"[Error] no policy arms under {results}")

    # Each tenant's capacity alone: the first saturated alone_<task> run among
    # the results dir and --alone dirs (same case, request sizes and adapters;
    # the send rate may differ, e.g. a rerun sent hard enough to saturate).
    solo = {}
    for t in (TASK_A, TASK_B):
        # run.sh layout: <gpu>/<case>/seed<N> with the alone runs in <gpu>/<case>/alone.
        for base in [results, results.parent / "alone"] + alone_dirs:
            if not (base / "config.txt").exists():
                continue
            c = alone_capacity(base / f"alone_{t}", t, read_config(base)["duration"], lo, hi)
            if c is not None:
                solo[t] = c
                break
    measured = len(solo) == 2
    if not measured:
        prices = token_prices(cfg)

    rows = []
    for d, name in arms:
        tok = tokens_in_window(results / d, lo, hi)
        # Tokens as VTC counts them (prompt 1, output 2), the service it equalises.
        t_a, t_b = (tok[t][0] + VTC_OUTPUT_WEIGHT * tok[t][1] for t in (TASK_A, TASK_B))
        if measured:
            g_a, g_b = ((sum(tok[t][:2]) / (hi - lo)) / solo[t] for t in (TASK_A, TASK_B))
        else:
            g_a, g_b = (tok[t][0] * prices[t][0] + tok[t][1] * prices[t][1]
                        for t in (TASK_A, TASK_B))
        rows.append({"policy": name, "token_A": t_a / (t_a + t_b),
                     "gpu_A": g_a / (g_a + g_b),
                     "req_A": tok[TASK_A][2], "req_B": tok[TASK_B][2]})
    return {"rows": rows, "case": cfg["case"], "measured": measured, "window": (lo, hi),
            "rank": adapter_rank(cfg)}


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot(data: dict, out: Path, fig_h: float) -> None:
    rows = data["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, fig_h), sharey=True)
    x = np.arange(len(rows))
    bw = 0.6
    gpu_title = "GPU time" if data["measured"] else "GPU time (est.)"
    for ax, key, title in ((axes[0], "token_A", "Tokens"), (axes[1], "gpu_A", gpu_title)):
        a = np.array([r[key] for r in rows]) * 100
        ax.bar(x, a, bw, color=CLIENT_COLORS["A"], edgecolor="black", linewidth=0.4, zorder=3)
        ax.bar(x, 100 - a, bw, bottom=a, color=CLIENT_COLORS["B"], edgecolor="black",
               linewidth=0.4, zorder=3)
        ax.axhline(50, color="black", linestyle="--", linewidth=0.7, zorder=4)
        for xi, v in zip(x, a):
            # A's share, inside its (dark) segment.
            ax.text(xi, v - 3, f"{v:.0f}", ha="center", va="top", fontsize=6,
                    color="white", fontweight="bold", zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels([r["policy"] for r in rows], fontsize=7)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share (%)")

    la, lb = CASE_LABELS.get(data["case"], ("A", "B"))
    if data["case"].startswith("adapter"):
        la = f"A: rank-{data['rank']} LoRA"
    handles = [Patch(facecolor=CLIENT_COLORS["A"], edgecolor="black", linewidth=0.4, label=la),
               Patch(facecolor=CLIENT_COLORS["B"], edgecolor="black", linewidth=0.4, label=lb)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.0,
               handlelength=1.5, handletextpad=0.4, columnspacing=1.0,
               borderaxespad=0.0, bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(pad=0.2, rect=(0.0, 0.0, 1.0, 0.86))
    fig.subplots_adjust(wspace=0.15)
    save_exact(fig, out)
    plt.close(fig)


def plot_fairness_bars(data: dict, out: Path) -> None:
    """The fair-share bars of fair_share/plots_combined.py (fairness, left;
    throughput, right; per policy), drawn by its own plot_bars, with the two
    views as panels: (a) fairness of the token split, (b) of the GPU-time split.

    Fairness as plots_combined's minmax_fairness with both tenants backlogged
    (demand above capacity, so the weighted max-min ideal is the weighted
    split): r_i = share_i / w_i, f = min(r_A, r_B) / max(r_A, r_B). At 1:1 that
    is the smaller share over the larger.
    """
    import importlib.util
    path = EXP_DIR.parent / "plots_combined.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("fair_share_plots_combined", path)
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    pc.W_A, pc.W_B = W_A, W_B          # panel titles: this run's weights

    pol_key = {"FCFS": "fmvisor_fcfs", "VTC": "fmvisor_vtc", "BFQ": "fmvisor_bfq"}
    lo, hi = data["window"]

    def fair(share_a: float) -> float:
        ra, rb = share_a / W_A, (1 - share_a) / W_B
        return min(ra, rb) / max(ra, rb)

    panels = []
    for key, title in (("token_A", "Tokens"),
                       ("gpu_A", "GPU time" if data["measured"] else "GPU time (est.)")):
        pols = {}
        for r in data["rows"]:
            pols[pol_key[r["policy"]]] = {
                "fairness": fair(r[key]),
                "A": r["req_A"] / (hi - lo), "B": r["req_B"] / (hi - lo)}
        panels.append((title, {"policies": pols}))
    pc.apply_paper_style()
    pc.plot_bars(panels, out, BARS_FIG_H)


W_A, W_B = 1, 1     # these runs: WEIGHT_RATIOS 1:1
BARS_FIG_H = 1.5    # plots_combined.py's bar-figure height (its --height default)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: <results>/plots)")
    ap.add_argument("--height", type=float, default=FIG_H)
    ap.add_argument("--alone", type=Path, nargs="*", default=[],
                    help="more results dirs to take saturated alone_<task> runs from")
    args = ap.parse_args()

    data = load(args.results.resolve(), [d.resolve() for d in args.alone])
    lo, hi = data["window"]
    src = "measured (alone runs)" if data["measured"] else "estimated from profile"
    print(f"CASE={data['case']}  window {lo:.0f}-{hi:.0f}s  GPU time {src}")
    for r in data["rows"]:
        print(f"  {r['policy']:5s} requests A/B={r['req_A']}/{r['req_B']}  "
              f"A token share={r['token_A'] * 100:5.1f}%  A GPU share={r['gpu_A'] * 100:5.1f}%")
    plots = args.out or args.results / "plots"
    plot_fairness_bars(data, plots / "fairshare_policies.pdf")
    apply_paper_style()
    plot(data, plots / "token_vs_gpu_share.pdf", args.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
