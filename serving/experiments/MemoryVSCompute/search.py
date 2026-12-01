#!/usr/bin/env python3
"""MemoryVSCompute/search.py — find each method's task capacity without sweeping by hand.

For every condition, finds the largest ntasks that meets the SLO. Short probes
find the crossing; full-length runs confirm it. Only the full-length runs are
results (and only they are plotted).

    phase 0  fit       BE / SP only: the largest n whose servers start and serve
                       a short burst (memory), found by bracketing + bisection
                       on --fit-duration runs. Caps the search below.
    phase 1  bracket   start -> start*grow -> ...   until a probe fails
    phase 2  bisect    halve the gap until it is one task wide
    phase 3  confirm   run n=capacity and n=capacity+1 at --duration (600 s).
                       If a full run disagrees with its probe, walk one step
                       (down if capacity fails, up if capacity+1 passes) and
                       confirm again, until the crossing is measured at full
                       length.
    phase 4  fill      also run n=capacity-1 at full length (for the curve;
                       --no-fill skips it)

Probes are --probe-duration (120 s) runs with an EARLY ABORT: they stop after
three 10 s windows in a row average more than --abort-factor x threshold, or as
soon as failed requests exceed the delivery slack. A clearly failing probe then
costs well under a minute of load. The abort lives in probe_client.py (this
folder), which wraps the unchanged RTVSntask client; full-length runs use the
RTVSntask client directly. --probe-duration 0 turns probes off: every point is
then a full-length run, as before.

WHERE RUNS GO (MVC_RESULTS, default results_v2)
    <results>/<backbone>/<device>/...                 full-length runs (plotted)
    <results>/_probes/d<probe s>/<backbone>/<device>/ probes
    <results>/_probes/fit_d<fit s>/<backbone>/<device>/  fit probes
Each tree keeps its own trace.json per ntasks/rps, so a probe never shortens
a full run's trace (run.py reuses a cached trace whatever --duration says).
Everything already on disk is reused: a full-length verdict overrides a probe's
at the same n, and nothing is run twice.

WHY THE PREDICATE IS NOT JUST LATENCY
    A run counts as passing only if worst-task mean latency <= threshold AND it
    delivered all of its offered requests. Latency alone is not monotonic in
    n: once servers hit CUDA OOM they shed requests, the client drops the failed
    RPCs, and the surviving samples are biased fast. On the A10, no_sharing
    reports 164 / 142 / 113 / 75 ms at n = 15 / 16 / 17 / 18 while delivery
    falls 100% -> 94% -> 73% -> 33%. Bisecting on latency would confidently
    return 18. The delivery gate is what makes the predicate monotonic, and
    monotonicity is what makes bisection valid.

WHY PROBES CAN BE SHORT
    Past capacity latency does not drift up, it goes vertical (A10 sharing:
    44 -> 144 ms, 45 -> 196 ms, 46 -> 1264 ms), so a failing n shows within a
    minute. A short probe can be wrong only right at the crossing, where a slow
    queue build-up or a late OOM takes longer to show, and that is exactly the
    pair of points phase 3 re-runs at full length.

Usage:
    python experiments/MemoryVSCompute/search.py --backbone momentlarge --device a10
    python experiments/MemoryVSCompute/search.py --backbone momentlarge --device a10 \\
        --conditions sharing --start 8 --max-ntasks 48
    python experiments/MemoryVSCompute/search.py --backbone momentlarge --device a10 --dry-run
    python experiments/MemoryVSCompute/search.py ... --probe-duration 0   # no probes
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

# From this experiment's own plot.py, not RTVSntask's — the search predicate and
# the figures have to agree on what passes, and this experiment requires complete
# delivery where the RTVSntask sweeps allow 1% loss.
from plot import (                                 # noqa: E402
    MIN_DELIVERY,
    SERIES_LABELS,
    failed,
    read_run,
)

# Same directory as plot.py and run.sh: MVC_RESULTS, default results_v2.
RESULTS_DIR = EXP_DIR / os.environ.get("MVC_RESULTS", "results_v2")
RUN_SH = EXP_DIR / "run.sh"
PROBE_PYTHON = EXP_DIR / "probe_python.sh"
CONDITIONS_ALL = ["no_sharing_tpc", "no_sharing", "sharing", "fmvisor"]
# One backbone copy per task: memory is what stops them, and it shows at startup.
FIT_CONDITIONS = {"no_sharing", "no_sharing_tpc"}

# Per-condition bracket starts, filled from --start-per-condition in main().
START: Dict[str, int] = {}


class Cfg:
    """Search settings shared by every condition (filled in main())."""
    backbone = ""
    device = ""
    rps = 5.0
    threshold = 200.0
    duration = 600.0          # full-length (published) runs
    probe_duration = 120.0    # 0: no probes
    fit_duration = 30.0       # 0: no fit phase
    abort_factor = 2.0
    max_n = 48
    grow = 2.0
    fill = True
    dry_run = False


C = Cfg()


# ---------------------------------------------------------------------------
# Trees and verdicts
# ---------------------------------------------------------------------------

def tree(kind: str) -> Tuple[Path, float]:
    """(root, duration) of the runs of one kind: full | probe | fit."""
    if kind == "full":
        return RESULTS_DIR, C.duration
    if kind == "probe":
        return RESULTS_DIR / "_probes" / f"d{int(C.probe_duration)}", C.probe_duration
    return RESULTS_DIR / "_probes" / f"fit_d{int(C.fit_duration)}", C.fit_duration


def run_dir(kind: str, cond: str, n: int) -> Path:
    root, _ = tree(kind)
    return root / C.backbone / C.device / f"ntasks_{n}" / f"rps_{int(C.rps)}" / cond


def _marker(rd: Path, name: str) -> Optional[dict]:
    p = rd / name
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def verdict(kind: str, cond: str, n: int) -> Optional[bool]:
    """Pass/fail on disk, None if never run. full and probe use the SLO
    predicate; fit asks only whether the servers fit and served everything."""
    rd = run_dir(kind, cond, n)
    _, duration = tree(kind)
    if _marker(rd, "infeasible.json") is not None:
        return False
    aborted = _marker(rd, "aborted.json")
    if kind == "fit":
        if aborted is not None:
            # A latency abort is compute, not memory: the servers did fit.
            return aborted.get("reason") != "errors"
        rec = read_run(rd, n, C.rps, duration)
        if rec is None:
            return None
        return rec[1] >= MIN_DELIVERY - 1e-4
    if aborted is not None:
        return False
    rec = read_run(rd, n, C.rps, duration)
    if rec is None:
        return None
    return not failed(rec, C.threshold, MIN_DELIVERY)


def describe(kind: str, cond: str, n: int) -> str:
    rd = run_dir(kind, cond, n)
    _, duration = tree(kind)
    if _marker(rd, "infeasible.json") is not None:
        return "INFEASIBLE (did not fit)"
    aborted = _marker(rd, "aborted.json")
    if aborted is not None:
        why = aborted.get("reason", "?")
        at = aborted.get("elapsed_s")
        extra = (f"{aborted.get('window_mean_ms')} ms window mean" if why == "latency"
                 else f"{aborted.get('errors')} failed requests")
        return f"ABORTED at {at}s ({why}: {extra})"
    rec = read_run(rd, n, C.rps, duration)
    if rec is None:
        return "no data"
    return f"{rec[0]:.0f} ms at {rec[1]*100:.1f}% delivered"


# ---------------------------------------------------------------------------
# Launching
# ---------------------------------------------------------------------------

def _real_python() -> str:
    """The interpreter the runner would use (its own default when PYTHON is unset)."""
    if os.environ.get("PYTHON"):
        return os.environ["PYTHON"]
    if shutil.which("conda"):
        return f"conda run --no-capture-output -n {os.environ.get('CONDA_ENV', 'fmtk')} python"
    return "python"


def launch(kind: str, cond: str, n: int) -> None:
    """Run one (condition, ntasks) point of the given kind through run.sh.

    RESULTS_BASE is never set here — run.sh derives it from MVC_RESULTS and
    refuses an override.
    """
    root, duration = tree(kind)
    env = dict(os.environ)
    env.update({
        "BACKBONE":        C.backbone,
        "DEVICE":          C.device,
        "CONDITIONS":      cond,
        "NUM_TASKS_SWEEP": str(n),
        "RPS_SWEEP":       str(int(C.rps)),
        "PHASE_DURATION":  str(int(duration)),
        "MVC_RESULTS":     str(root),
    })
    env.pop("RESULTS_BASE", None)
    env.pop("TASK_SET", None)
    for k in ("MVC_ABORT_LATENCY_MS", "MVC_ABORT_WINDOWS", "MVC_ABORT_WINDOW_S"):
        env.pop(k, None)
    if kind != "full":
        # Probes: the runner's client is swapped for probe_client.py (early abort).
        env["MVC_REAL_PYTHON"] = _real_python()
        env["PYTHON"] = str(PROBE_PYTHON)
        # fit: only failed requests abort (latency is not the question there).
        env["MVC_ABORT_LATENCY_MS"] = (str(C.abort_factor * C.threshold) if kind == "probe"
                                       else "1e12")

    if C.dry_run:
        print(f"      [dry-run] {kind}: CONDITIONS={cond} NUM_TASKS_SWEEP={n} "
              f"PHASE_DURATION={int(duration)} MVC_RESULTS={root}"
              f"{'  (early abort)' if kind != 'full' else ''}")
        return

    t0 = time.time()
    # run.sh warns and continues on a failed condition rather than exiting, so
    # its return code is not a verdict — the result directory is.
    subprocess.run(["bash", str(RUN_SH)], env=env, check=False)
    print(f"      ({kind} took {(time.time() - t0) / 60:.1f} min)")


def measure(kind: str, cond: str, n: int) -> Optional[bool]:
    """Verdict for one point of one kind, running it only if never measured."""
    v = verdict(kind, cond, n)
    if v is not None:
        print(f"    n={n:<3} {kind:<5} cached  -> {'PASS' if v else 'FAIL'}  "
              f"({describe(kind, cond, n)})")
        return v
    print(f"    n={n:<3} {kind:<5} running ...")
    launch(kind, cond, n)
    if C.dry_run:
        return None
    v = verdict(kind, cond, n)
    if v is None:
        print(f"    n={n:<3} ERROR: {kind} run produced no result at {run_dir(kind, cond, n)}",
              file=sys.stderr)
        return None
    print(f"    n={n:<3} {kind:<5} -> {'PASS' if v else 'FAIL'}  ({describe(kind, cond, n)})")
    return v


def search_kind(cond: str) -> str:
    """The kind used for bracketing/bisection: probes, or full runs if disabled."""
    return "probe" if C.probe_duration > 0 else "full"


def best_known(cond: str, n: int) -> Optional[bool]:
    """A full-length verdict if there is one, else a probe's."""
    v = verdict("full", cond, n)
    if v is None and C.probe_duration > 0:
        v = verdict("probe", cond, n)
    return v


def decide(cond: str, n: int) -> Optional[bool]:
    """Search-phase verdict: reuse what is known, else run a probe."""
    if verdict("full", cond, n) is not None:
        return measure("full", cond, n)
    return measure(search_kind(cond), cond, n)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def bracket_bisect(pred: Callable[[int], Optional[bool]], lo: int, hi: Optional[int],
                   start: int, ceiling: int) -> Tuple[Optional[int], Optional[int], str]:
    """Largest passing n of a monotone predicate within [1, ceiling].

    Returns (lo, hi, note): lo the largest pass (0 if none), hi the smallest
    fail (None if every n up to ceiling passed). lo is None when a run gave no
    result (dry run, crash).
    """
    n = min(start, ceiling) if start > lo else max(lo + 1, int(lo * C.grow))
    while hi is None:
        if n > ceiling:
            return lo, None, f"no failure up to n={ceiling}"
        v = pred(n)
        if v is None:
            return None, hi, f"stopped before n={n}"
        if v:
            lo = max(lo, n)
            n = max(n + 1, int(n * C.grow))
        else:
            hi = n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        v = pred(mid)
        if v is None:
            return None, hi, f"stopped before n={mid} (bracket {lo}..{hi})"
        if v:
            lo = mid
        else:
            hi = mid
    return lo, hi, ""


def seed(known: Callable[[int], Optional[bool]], cond: str, ceiling: int
         ) -> Tuple[int, Optional[int]]:
    """Largest known pass and smallest known fail on disk, at n <= ceiling."""
    lo, hi = 0, None
    ns = set()
    for kind in ("full", "probe"):
        d = tree(kind)[0] / C.backbone / C.device
        if d.is_dir():
            ns.update(int(p.name.split("_")[1]) for p in d.glob("ntasks_*")
                      if p.name.split("_")[1].isdigit())
    for n in sorted(ns):
        if n > ceiling:
            continue
        v = known(n)
        if v is True:
            lo = max(lo, n)
        elif v is False and (hi is None or n < hi):
            hi = n
    if hi is not None and lo >= hi:
        # Not monotone on disk (e.g. a probe passed above a full-length fail):
        # trust the smaller fail and search below it.
        lo = 0
    return lo, hi


def fit_phase(cond: str, start: int) -> Tuple[Optional[int], str]:
    """Largest n that fits in memory (fit probes). None: no result."""
    print(f"    phase 0: memory fit ({int(C.fit_duration)} s probes, abort on failed requests)")
    lo, hi = 0, None
    d = tree("fit")[0] / C.backbone / C.device
    if d.is_dir():
        for p in sorted(d.glob("ntasks_*")):
            n = int(p.name.split("_")[1])
            v = verdict("fit", cond, n)
            if v is True:
                lo = max(lo, n)
            elif v is False and (hi is None or n < hi):
                hi = n
    if hi is not None and lo >= hi:
        lo = 0
    lo, hi, note = bracket_bisect(lambda n: measure("fit", cond, n), lo, hi,
                                  start, C.max_n)
    if lo is None:
        return None, note
    # "Serves" rather than "fits": a short burst also fails if requests time
    # out from compute starvation. Either way n=hi fails the SLO predicate, so
    # it is a valid upper bound for the latency search.
    return lo, (f"serves its load up to n={lo}; n={hi} drops requests or does not start"
                if hi is not None else f"serves its load up to the ceiling n={C.max_n}")


def find_capacity(cond: str, start: int) -> Tuple[Optional[int], str]:
    """Largest passing n, confirmed at full length. Returns (capacity, note)."""
    print(f"\n  --- {SERIES_LABELS[cond]} ({cond}) ---")

    ceiling = C.max_n
    hi_fit = None
    if cond in FIT_CONDITIONS and C.fit_duration > 0:
        m, note = fit_phase(cond, start)
        print(f"    fit: {note}")
        if m is None:
            return None, f"aborted in fit phase: {note}"
        if m < C.max_n:
            ceiling, hi_fit = m, m + 1

    # Phases 1-2 on probes (or full runs with --probe-duration 0).
    lo, hi = seed(lambda n: best_known(cond, n), cond, ceiling)
    if hi_fit is not None and (hi is None or hi_fit < hi):
        hi = hi_fit
    if lo or hi:
        print(f"    seeded from disk: largest pass={lo or '-'}, smallest fail={hi or '-'}")
    kind = search_kind(cond)
    print(f"    phases 1-2: bracket + bisect on {kind} runs"
          f"{f' ({int(C.probe_duration)} s, early abort)' if kind == 'probe' else ''}")
    lo, hi, note = bracket_bisect(lambda n: decide(cond, n), lo, hi, start, ceiling)
    if lo is None:
        return None, ("dry-run: " if C.dry_run else "aborted: ") + note
    if hi is not None and hi > C.max_n:
        hi = None

    # Phase 3: the crossing at full length; walk while a full run disagrees.
    print(f"    phase 3: confirm the crossing at full length ({int(C.duration)} s)")
    while True:
        if lo >= 1:
            v = measure("full", cond, lo)
            if v is None:
                return None, ("dry-run: " if C.dry_run else "aborted: ") + \
                    f"confirmation of n={lo} gave no result"
            if not v:
                print(f"    full run at n={lo} fails: stepping down")
                hi, lo = lo, lo - 1
                continue
        if hi is not None:
            v = measure("full", cond, hi)
            if v is None:
                return None, ("dry-run: " if C.dry_run else "aborted: ") + \
                    f"confirmation of n={hi} gave no result"
            if v:
                print(f"    full run at n={hi} passes: stepping up")
                lo, hi = hi, (hi + 1 if hi + 1 <= C.max_n else None)
                continue
        break

    # Phase 4: the point just below the crossing, for the latency curve.
    if C.fill and lo > 1 and verdict("full", cond, lo - 1) is None:
        print(f"    phase 4: filling n={lo - 1} at full length (for the curve, "
              f"not the capacity)")
        measure("full", cond, lo - 1)

    if hi is None:
        return lo, f"hit --max-ntasks={C.max_n} without failing; capacity >= {lo}"
    return lo, f"crossing measured at full length: n={lo} passes, n={hi} fails"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", required=True, help="results-path label (a10, l4, l40)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS_ALL),
                    help="comma-separated (default: all four)")
    ap.add_argument("--rps", type=float, default=5)
    ap.add_argument("--threshold", type=float, default=200.0, help="mean-latency SLO in ms")
    ap.add_argument("--duration", type=float, default=600.0,
                    help="PHASE_DURATION of the full-length runs that confirm the "
                         "crossing (the plotted results; default 600)")
    ap.add_argument("--probe-duration", type=float, default=120.0,
                    help="PHASE_DURATION of search probes (default 120). 0: no "
                         "probes, every point is a full-length run")
    ap.add_argument("--fit-duration", type=float, default=30.0,
                    help="PHASE_DURATION of BE/SP memory-fit probes (default 30). "
                         "0: skip the fit phase")
    ap.add_argument("--abort-factor", type=float, default=2.0,
                    help="probes abort after 3 x 10 s windows averaging above "
                         "this x --threshold (default 2.0)")
    ap.add_argument("--start", type=int, default=4,
                    help="first n to probe (default: 4). Starting near the expected "
                         "answer removes bracketing probes at no risk to the result.")
    ap.add_argument("--start-per-condition", default=None,
                    help="per-condition starts, e.g. 'no_sharing=10,sharing=20'. "
                         "Overrides --start for the named conditions.")
    ap.add_argument("--grow", type=float, default=2.0,
                    help="bracket growth factor (default: 2.0 = doubling). Use ~1.3 "
                         "when the prior is trusted.")
    ap.add_argument("--no-fill", "--no-confirm", dest="no_fill", action="store_true",
                    help="skip running n=capacity-1 at full length (the crossing "
                         "itself is always confirmed). --no-confirm is the old name.")
    ap.add_argument("--max-ntasks", type=int, default=48,
                    help="refuse to probe above this (default: 48). Guards against "
                         "launching a huge number of device servers.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the runs that would start, launch nothing")
    args = ap.parse_args()

    C.backbone, C.device = args.backbone, args.device
    C.rps, C.threshold = args.rps, args.threshold
    C.duration, C.probe_duration, C.fit_duration = (args.duration, args.probe_duration,
                                                    args.fit_duration)
    C.abort_factor, C.max_n, C.grow = args.abort_factor, args.max_ntasks, args.grow
    C.fill, C.dry_run = not args.no_fill, args.dry_run
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]

    global START
    START = {}
    if args.start_per_condition:
        for item in args.start_per_condition.split(","):
            if "=" not in item:
                print(f"ERROR: --start-per-condition entry '{item}' is not cond=n",
                      file=sys.stderr)
                return 1
            k, v = item.split("=", 1)
            k = k.strip()
            if k not in CONDITIONS_ALL:
                print(f"ERROR: unknown condition '{k}' in --start-per-condition",
                      file=sys.stderr)
                return 1
            START[k] = int(v)
    bad = [c for c in conds if c not in CONDITIONS_ALL]
    if bad:
        print(f"ERROR: unknown condition(s): {', '.join(bad)}", file=sys.stderr)
        return 1
    if C.probe_duration and C.probe_duration <= 10:
        print("ERROR: --probe-duration must exceed the 10 s warmup trim (or be 0)",
              file=sys.stderr)
        return 1

    print("=" * 64)
    print(f"  capacity search — {args.backbone} on {args.device}")
    print(f"  SLO {args.threshold:g} ms mean + >={MIN_DELIVERY*100:g}% delivery, "
          f"rps={args.rps:g}")
    print(f"  full-length runs : {int(C.duration)} s   -> {RESULTS_DIR}")
    print(f"  probes           : "
          + (f"{int(C.probe_duration)} s, abort > {C.abort_factor * C.threshold:g} ms "
             f"for 3 x 10 s windows" if C.probe_duration else "off (full-length only)"))
    print(f"  memory fit (BE/SP): "
          + (f"{int(C.fit_duration)} s" if C.fit_duration else "off"))
    print(f"  bracket from n={args.start}, ceiling n={args.max_ntasks}")
    print("=" * 64)

    t0 = time.time()
    results: Dict[str, Tuple[Optional[int], str]] = {}
    for cond in conds:
        results[cond] = find_capacity(cond, START.get(cond, args.start))

    print("\n" + "=" * 64)
    print(f"  RESULT — {args.backbone} on {args.device}   "
          f"({(time.time() - t0) / 60:.0f} min)")
    for cond in conds:
        cap, note = results[cond]
        print(f"    {SERIES_LABELS[cond]:<10} capacity={cap if cap is not None else '?'}   {note}")
    print("=" * 64)
    print("\nPlot with:  python experiments/MemoryVSCompute/plot.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
