#!/usr/bin/env python3
"""memory_isolation/llm/plot.py — single-column figure from run.sh / run.py:

    (a) The victim's KV cache over time: the KV its requests hold in the
        engine (Control("stats") tasks[victim].kv_held_mb, polled every
        0.5 s from the victim's server; device/llm_loop.py kv_snapshot).
        The time B ramps up is shaded.
    (b) The GPU's memory per system, stacked: model weights, runtime, KV
        cache, in GB, medians over the run:
          weights   Σ over servers of llm.weights_mb (Partitioned: one copy
                    per engine)
          KV cache  Σ over servers of llm.kv_pool_mb, the pool vLLM made at
                    startup (FMvisor: split at the apps' KV allowances;
                    Partitioned: at the engines)
          runtime   the rest of the memory in use: device used − weights − KV
                    (CUDA contexts, activations, CUDA graphs, vLLM's buffers;
                    FMvisor: also the task processes and the slot pools)
        The axis ends at the GPU's memory. "Device used" is per GPU or MIG
        slice: servers on the same one (CUDA_VISIBLE_DEVICES) count once,
        slices add up (the table prints each system's used and total).
Also printed: the numbers behind both panels, the victim's and B's
completions and latency before and during B's surge, request statuses per
app, and which servers stopped answering.

Reads <exp-dir>/{summary.jsonl, mem_<mode>.jsonl, events_<mode>.csv} for
the modes partitioned, shared, fmvisor; the last summary line of each mode
wins. Writes <exp-dir>/memory_isolation_llm.{png,pdf}.

Usage (from serving/, matplotlib >= 3.7):
    python experiments/memory_isolation/llm/plot.py \\
        --exp-dir experiments/memory_isolation/llm/results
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
from matplotlib.patches import Patch

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP.parent))
from experiments.paper_style import apply_paper_style, figure_size, save_figure  # noqa: E402

# Order and look as memory_isolation/vision/plot.py (there "mig" is Partitioned).
MODES = ["partitioned", "shared", "fmvisor"]
LABELS = {"partitioned": "Partitioned", "shared": "Shared", "fmvisor": "FMvisor"}
COLORS = {"partitioned": "#4A88C7", "shared": "#F0A500", "fmvisor": "#E06C75"}
STYLES = {"partitioned": "--", "shared": (0, (3, 1, 1, 1)), "fmvisor": "-"}
MARKERS = {"partitioned": "^", "shared": "P", "fmvisor": "o"}
EVENT = "#c0392b"
INK = "#444444"
SEG_COLORS = {"weights": "#6b6b6b", "runtime": "#c8c8c8", "kv": "#8fb8de"}
SEG_LABELS = {"weights": "Weights", "runtime": "Runtime", "kv": "KV cache"}
GB = 1024.0
# A server gone (it exits on a CUDA OOM): the stream broke or the task is down.
CRASH_CODES = ("UNAVAILABLE", "INTERNAL", "STREAM_ENDED", "task_down", "backbone_down")


def style(m: str, n: int) -> dict:
    return dict(color=COLORS[m], ls=STYLES[m], lw=1.0, marker=MARKERS[m],
                markersize=2.5, markevery=max(1, n // 6), label=LABELS[m])


def latest_summaries(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            s = json.loads(line)
            out[s["mode"]] = s                   # last line of each mode wins
    return out


def load_stats(path: Path) -> list:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("t", -1) >= 0]


def _f(x) -> float | None:
    return float(x) if x not in ("", None) else None


def load_events(path: Path) -> list:
    with path.open() as f:
        return [{"task": r["task"], "t_done": _f(r["t_done"]), "latency_ms": _f(r["latency_ms"]),
                 "status": r["status"]} for r in csv.DictReader(f)]


def task_kv_gb(stats: list, url: str, task: str, key: str = "kv_held_mb") -> tuple:
    """(t, GB) of tasks[task][key] in the rows of the server at url."""
    t, y = [], []
    for r in stats:
        if r.get("url") != url:
            continue
        v = (r.get("tasks") or {}).get(task, {}).get(key)
        if v is None or v < 0:                   # not written yet / no value
            continue
        t.append(r["t"])
        y.append(v / GB)
    return np.array(t), np.array(y)


def window_mean(t, y, lo, hi) -> float:
    sel = (t >= lo) & (t < hi)
    return float(np.mean(y[sel])) if sel.any() else float("nan")


def _median(rows: list, key) -> float | None:
    v = [key(r) for r in rows]
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def layout(stats: list, s: dict) -> dict | None:
    """Panel (b)'s numbers for one run, in GB: the segments in bar order
    [(kind, GB)], weights / runtime / kv / used / total, engines, sources."""
    urls = sorted(set(s["task_urls"].values()), key=lambda u: sorted(
        t for t, x in s["task_urls"].items() if x == u))           # victim's server first
    per_url, groups = {}, {}
    for u in urls:
        rows = [r for r in stats if r.get("url") == u and (r.get("llm") or {}).get("weights_mb")]
        if not rows:
            return None
        d = {"weights": _median(rows, lambda r: r["llm"]["weights_mb"]),
             "kv": _median(rows, lambda r: r["llm"]["kv_pool_mb"]),
             "used": _median(rows, lambda r: r.get("device_used_mb")),
             "total": _median(rows, lambda r: r.get("device_total_mb")),
             "source": rows[-1]["llm"].get("kv_source", ""),
             "per_token": rows[-1]["llm"].get("kv_bytes_per_token"),
             "block": rows[-1]["llm"].get("kv_block"),
             "allow": {t: _median(rows, lambda r, t=t: (r.get("tasks") or {}).get(t, {}).get("kv_allow_mb"))
                       for t in sorted(s["task_urls"]) if s["task_urls"][t] == u}}
        per_url[u] = d
        # One GPU or MIG slice: the servers that see it count it once.
        vis = next((r.get("visible", "") for r in rows), "")
        g = groups.setdefault(vis, {"used": 0.0, "total": 0.0})
        g["used"] = max(g["used"], d["used"] or 0.0)
        g["total"] = max(g["total"], d["total"] or 0.0)
    out = {"weights": sum(d["weights"] for d in per_url.values()) / GB,
           "kv": sum(d["kv"] for d in per_url.values()) / GB,
           "used": sum(g["used"] for g in groups.values()) / GB,
           "total": sum(g["total"] for g in groups.values()) / GB,
           "engines": len(per_url), "per_url": per_url}
    out["runtime"] = max(0.0, out["used"] - out["weights"] - out["kv"])
    segs = [("weights", d["weights"] / GB) for d in per_url.values()]
    segs.append(("runtime", out["runtime"]))
    for d in per_url.values():
        allow = [v for v in d["allow"].values() if v is not None and v > 0]
        if allow and sum(allow) <= d["kv"] * 1.001:
            # FMvisor: each app's KV allowance, then what no app may use
            segs += [("kv", v / GB) for v in allow]
            if d["kv"] - sum(allow) > 1e-6:
                segs.append(("kv", (d["kv"] - sum(allow)) / GB))
        else:
            segs.append(("kv", d["kv"] / GB))
    out["segments"] = segs
    return out


def tput(ev: list, task: str, lo: float, hi: float) -> float:
    return sum(1 for r in ev if r["task"] == task and r["status"] == "ok"
               and r["t_done"] is not None and lo <= r["t_done"] < hi) / (hi - lo)


def p50_latency_s(ev: list, task: str, lo: float, hi: float) -> float:
    v = [r["latency_ms"] for r in ev if r["task"] == task and r["status"] == "ok"
         and r["t_done"] is not None and lo <= r["t_done"] < hi]
    return float(np.median(v)) / 1e3 if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--before", default=None,
                    help="lo,hi s: window before the surge (default: the 30 s before it)")
    ap.add_argument("--during", default=None,
                    help="lo,hi s: window during the surge (default: the last 60 s)")
    a = ap.parse_args()

    if not (a.exp_dir / "summary.jsonl").exists():
        sys.exit(f"no runs in {a.exp_dir} (no summary.jsonl)")
    summ = latest_summaries(a.exp_dir / "summary.jsonl")
    modes = [m for m in MODES if m in summ and (a.exp_dir / f"mem_{m}.jsonl").exists()]
    if not modes:
        sys.exit(f"no partitioned / shared / fmvisor runs in {a.exp_dir}")
    s0 = summ[modes[0]]
    dur, ramp, ramp_s = s0["duration"], s0["ramp_at"], s0["ramp_s"]
    before = tuple(map(float, a.before.split(","))) if a.before else (max(0.0, ramp - 30), ramp)
    during = tuple(map(float, a.during.split(","))) if a.during else (dur - 60, dur)

    apply_paper_style()
    fig = plt.figure(figsize=figure_size(1.0, 0.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.2])
    ax, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    # (a) The victim's KV cache.
    top, res = 0.0, {}
    for m in modes:
        s = summ[m]
        v, b, urls = s["victim"], s["surging"], s["task_urls"]
        stats = load_stats(a.exp_dir / f"mem_{m}.jsonl")
        t, y = task_kv_gb(stats, urls[v], v)
        tb, yb = task_kv_gb(stats, urls[b], b)
        if len(t):
            ax.plot(t, y, **style(m, len(t)))
            top = max(top, float(np.max(y)))
        ev = load_events(a.exp_dir / f"events_{m}.csv")
        res[m] = {"s": s, "t": t, "y": y, "tb": tb, "yb": yb, "ev": ev,
                  "layout": layout(stats, s)}
    ax.axvspan(ramp, ramp + ramp_s, color=EVENT, alpha=0.08, lw=0)
    ax.text(ramp + ramp_s + 0.01 * dur, top * 1.22, "B surges", color=EVENT, fontsize=5.5, va="top")
    ax.set_xlim(0, dur)
    ax.set_ylim(0, top * 1.25 or 1.0)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_ylabel("Victim's KV cache (GB)")
    ax.set_xlabel("Time (s)\n(a) Victim's KV cache")

    # (b) GPU memory: weights | runtime | KV cache.
    order = [m for m in ("fmvisor", "shared", "partitioned") if m in modes]   # bottom -> top
    bh, xmax = 0.55, 0.0
    for yi, m in enumerate(order):
        lay = res[m]["layout"]
        if lay is None:
            bx.text(0.5, yi, "no memory numbers", fontsize=5.5, va="center", color=INK)
            continue
        left = 0.0
        for kind, w in lay["segments"]:
            bx.barh(yi, w, bh, left=left, color=SEG_COLORS[kind], lw=0.4, edgecolor="white")
            left += w
        two = f" ({lay['engines']}×)" if lay["engines"] > 1 else ""
        if lay["weights"] > 0.12 * max(lay["total"], 1e-9):
            bx.text(lay["weights"] / 2, yi, f"{lay['weights']:.1f}{two}", ha="center", va="center",
                    fontsize=5.5, color="white")
        bx.text(lay["weights"] + lay["runtime"] + lay["kv"] / 2, yi, f"{lay['kv']:.1f}",
                ha="center", va="center", fontsize=5.5, color="black")
        xmax = max(xmax, lay["total"], left)
    bx.set_yticks(range(len(order)), [LABELS[m] for m in order])
    bx.tick_params(axis="y", length=0)
    bx.set_ylim(-0.5, len(order) + 0.3)          # room for the segment legend
    bx.set_xlim(0, xmax or 1.0)                  # the axis ends at the GPU's memory
    bx.xaxis.grid(True)
    bx.set_axisbelow(True)
    bx.set_xlabel("Memory (GB)\n(b) GPU memory")
    bx.legend(handles=[Patch(facecolor=SEG_COLORS[k], lw=0, label=SEG_LABELS[k]) for k in SEG_COLORS],
              loc="upper center", ncol=3, fontsize=5.5, frameon=False, handlelength=1.0,
              columnspacing=0.8, handletextpad=0.3, borderaxespad=0.1)

    fig.align_xlabels([ax, bx])
    hs = [Line2D([], [], **{**style(m, 1), "markevery": None}) for m in modes]
    fig.legend(handles=hs, loc="outside upper center", ncol=len(hs))
    out = a.exp_dir / "memory_isolation_llm.png"
    save_figure(fig, out)
    plt.close(fig)

    # The numbers.
    print(f"windows: before {before[0]:g}-{before[1]:g} s, during {during[0]:g}-{during[1]:g} s")
    print(f"\n{'GB':12s} {'weights':>8s} {'runtime':>8s} {'KV pool':>8s} {'used':>7s} {'total':>7s}  "
          f"engines  KV source(s)   KV B/token  block  KV allowances (GB)")
    for m in modes:
        lay = res[m]["layout"]
        if lay is None:
            print(f"{LABELS[m]:12s} no llm memory numbers in mem_{m}.jsonl")
            continue
        pu = list(lay["per_url"].values())
        allow = {t: round(x / GB, 2) for d in pu for t, x in d["allow"].items() if x is not None}
        print(f"{LABELS[m]:12s} {lay['weights']:8.2f} {lay['runtime']:8.2f} {lay['kv']:8.2f} "
              f"{lay['used']:7.2f} {lay['total']:7.2f}  {lay['engines']:7d}  "
              f"{','.join(d['source'] or '-' for d in pu):13s} {pu[0]['per_token'] or 0:>10.0f} "
              f"{pu[0]['block'] or 0:>6.0f}  {allow or '-'}")
    print(f"\n{'':12s} {'victim KV GB':>15s} {'B KV GB':>15s} {'victim req/s':>15s} "
          f"{'victim p50 s':>15s} {'B req/s':>15s}")
    print(f"{'':12s}" + "  before  during" * 5)
    for m in modes:
        r = res[m]
        v, b = r["s"]["victim"], r["s"]["surging"]
        cols = [window_mean(r["t"], r["y"], *before), window_mean(r["t"], r["y"], *during),
                window_mean(r["tb"], r["yb"], *before), window_mean(r["tb"], r["yb"], *during),
                tput(r["ev"], v, *before), tput(r["ev"], v, *during),
                p50_latency_s(r["ev"], v, *before), p50_latency_s(r["ev"], v, *during),
                tput(r["ev"], b, *before), tput(r["ev"], b, *during)]
        print(f"{LABELS[m]:12s}" + "".join(f" {x:7.2f}" for x in cols))
    print("\nrequest statuses (whole run)")
    for m in modes:
        r = res[m]
        for task in (r["s"]["victim"], r["s"]["surging"]):
            c: dict = {}
            for e in r["ev"]:
                if e["task"] == task:
                    c[e["status"]] = c.get(e["status"], 0) + 1
            down = any(any(k in st for k in CRASH_CODES) for st in c)
            print(f"  {LABELS[m]:12s} {task}: " + ", ".join(f"{k} {n}" for k, n in sorted(c.items()))
                  + ("   <- server down?" if down else ""))


if __name__ == "__main__":
    main()
