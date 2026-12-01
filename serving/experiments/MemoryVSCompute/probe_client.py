#!/usr/bin/env python3
"""MemoryVSCompute/probe_client.py — the RTVSntask client, with an early abort.

Used ONLY for search.py's short probes, never for the full-length runs that are
plotted. It does not copy or edit RTVSntask/<tpc|vision>/run.py: it loads that
file as a module, wraps two of its names, and calls its own main(), so every
other line (data, trace, deploy, warmup gate, open-loop sender, result files)
is the unchanged RTVSntask code.

    EdgeRuntimeClient   each client's Infer stub is timed: completions, errors,
                        and requests still in flight are visible to a monitor
    run_open_loop       runs the original alongside that monitor, and cancels it
                        when the probe has clearly failed

How it is reached: probe_python.sh is passed to the runner as PYTHON. The runner
calls `$PYTHON -u experiments/RTVSntask/<set>/run.py ...`; probe_python.sh runs
this file instead, with the original path in MVC_WRAPPED_RUNPY and the same
arguments. Every other $PYTHON call (device servers, TPC query) is passed
through unchanged.

Abort rule (MVC_ABORT_LATENCY_MS set; otherwise this is a plain pass-through):
    From the warmup trim (10 s) on, every MVC_ABORT_WINDOW_S seconds (10) a
    window is bad if the requests that completed in it averaged more than
    MVC_ABORT_LATENCY_MS, or if none completed while one has been in flight
    longer than that. MVC_ABORT_WINDOWS (3) bad windows in a row end the run.
    Requests failing after the warmup trim end it at once once they exceed the
    delivery slack the capacity predicate allows (1e-4 of the offered load):
    such a run can no longer pass.

An aborted run writes aborted.json next to its result files. search.py reads
the marker as a failure before looking at anything else.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

WARMUP_TRIM_S = 10.0          # run.py's --warmup-secs default, which the runner keeps
DELIVERY_SLACK = 1e-4         # plot.failed(): tolerated shortfall of offered requests


def _load_runpy(path: str):
    spec = importlib.util.spec_from_file_location("rtvs_run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Monitor:
    """What the timed stubs saw during the open-loop phase."""

    def __init__(self) -> None:
        self.active = False          # only the open-loop phase counts, not warmup
        self.t_start = 0.0
        self.done: list = []         # (completion time, latency ms)
        self.in_flight: dict = {}    # token -> send time
        self.errors = 0              # failed requests sent after the warmup trim
        self.max_errors = 0.0
        self.info = None             # why the run was aborted
        self.stop = None             # asyncio.Event, set to abort


MON = _Monitor()


class _TimedStub:
    """Wraps an EdgeRuntimeStub; only Infer is timed."""

    def __init__(self, stub) -> None:
        self._stub = stub

    def __getattr__(self, name):
        return getattr(self._stub, name)

    async def Infer(self, request, *args, **kwargs):
        if not MON.active:
            return await self._stub.Infer(request, *args, **kwargs)
        t0 = time.time()
        token = object()
        MON.in_flight[token] = t0
        ok = False
        try:
            resp = await self._stub.Infer(request, *args, **kwargs)
            ok = not (resp.status and resp.status != "ok")
            if ok:
                t1 = time.time()
                MON.done.append((t1, (t1 - t0) * 1000.0))
            return resp
        finally:
            MON.in_flight.pop(token, None)
            if not ok and t0 - MON.t_start > WARMUP_TRIM_S:
                # Cancellation by our own abort is not a server error.
                if MON.stop is None or not MON.stop.is_set():
                    MON.errors += 1
                    if MON.errors > MON.max_errors and MON.stop is not None:
                        MON.info = {"reason": "errors", "errors": MON.errors,
                                    "max_errors": MON.max_errors,
                                    "elapsed_s": round(time.time() - MON.t_start, 1)}
                        MON.stop.set()


def _timed_client_class(base):
    class TimedEdgeRuntimeClient(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._stub = _TimedStub(self._stub)
    return TimedEdgeRuntimeClient


def _wrap_open_loop(orig, latency_ms: float, windows: int, window_s: float):
    async def run_open_loop(*args, **kwargs):
        send_times = kwargs.get("send_times", args[2] if len(args) > 2 else {})
        offered = sum(sum(1 for t in ts if t > WARMUP_TRIM_S) for ts in send_times.values())
        MON.max_errors = DELIVERY_SLACK * offered
        MON.stop = asyncio.Event()
        MON.t_start = time.time()
        MON.active = True

        async def monitor():
            bad = 0
            w_start = MON.t_start + WARMUP_TRIM_S
            await asyncio.sleep(max(0.0, w_start - time.time()))
            while True:
                await asyncio.sleep(window_s)
                w_end = time.time()
                lats = [lat for t, lat in MON.done if w_start < t <= w_end]
                oldest_ms = ((w_end - min(MON.in_flight.values())) * 1000.0
                             if MON.in_flight else 0.0)
                mean_ms = sum(lats) / len(lats) if lats else None
                is_bad = ((mean_ms is not None and mean_ms > latency_ms) or
                          (mean_ms is None and oldest_ms > latency_ms))
                bad = bad + 1 if is_bad else 0
                if bad >= windows:
                    MON.info = {
                        "reason": "latency",
                        "window_mean_ms": None if mean_ms is None else round(mean_ms, 1),
                        "oldest_in_flight_ms": round(oldest_ms, 1),
                        "abort_latency_ms": latency_ms,
                        "windows": windows, "window_s": window_s,
                        "elapsed_s": round(w_end - MON.t_start, 1),
                    }
                    MON.stop.set()
                    return
                w_start = w_end

        run = asyncio.ensure_future(orig(*args, **kwargs))
        mon = asyncio.ensure_future(monitor())
        stop = asyncio.ensure_future(MON.stop.wait())
        await asyncio.wait({run, stop}, return_when=asyncio.FIRST_COMPLETED)
        mon.cancel()
        stop.cancel()
        if run.done():
            MON.active = False
            return run.result()
        # Aborted: the original's records are local to it and are dropped. The
        # run is a failure whatever they say; aborted.json carries the evidence.
        # Its in-flight requests are cancelled by asyncio.run() at shutdown.
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        MON.active = False
        print(f"[Probe] ABORTED early: {MON.info}", flush=True)
        return {}

    return run_open_loop


def _exp_dir(argv: list, serving_dir: Path) -> Path:
    """--exp-dir as run.py resolves it."""
    for i, a in enumerate(argv):
        if a == "--exp-dir" and i + 1 < len(argv):
            return (serving_dir / argv[i + 1]).resolve()
        if a.startswith("--exp-dir="):
            return (serving_dir / a.split("=", 1)[1]).resolve()
    raise SystemExit("[Probe] --exp-dir not given")


def main() -> int:
    runpy = os.environ.get("MVC_WRAPPED_RUNPY")
    if not runpy:
        raise SystemExit("[Probe] MVC_WRAPPED_RUNPY is not set (run via probe_python.sh)")
    mod = _load_runpy(runpy)
    sys.argv = [runpy] + sys.argv[1:]

    latency = os.environ.get("MVC_ABORT_LATENCY_MS")
    if not latency:
        return mod.main()

    latency_ms = float(latency)
    windows = int(os.environ.get("MVC_ABORT_WINDOWS", "3"))
    window_s = float(os.environ.get("MVC_ABORT_WINDOW_S", "10"))
    mod.EdgeRuntimeClient = _timed_client_class(mod.EdgeRuntimeClient)
    mod.run_open_loop = _wrap_open_loop(mod.run_open_loop, latency_ms, windows, window_s)
    print(f"[Probe] early abort on: >{latency_ms:g} ms mean for {windows} x {window_s:g}s "
          f"windows, or failed requests beyond {DELIVERY_SLACK:g} of the offered load")

    rc = mod.main()
    if MON.info is not None:
        out_dir = _exp_dir(sys.argv[1:], mod.SERVING_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "aborted.json").write_text(json.dumps(MON.info, indent=2))
        print(f"[Probe] Wrote {out_dir / 'aborted.json'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
