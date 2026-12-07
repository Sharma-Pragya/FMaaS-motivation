#!/usr/bin/env python3
"""Run the profiler sweep across many GPU hosts at once.

main.py runs every (task, backbone, tpc_count) cell one after another on the
local GPU. This script runs the same cells, each in the same worker.py, but
spread over the T4 hosts of experiments/end_to_end_realworld_mix/user_config.py
over ssh. /NFS is shared, so every host sees this code, the datasets and the
output directory.

  - One cell = one worker.py process = one (task, backbone, tpc_count), which
    profiles every batch size of that task's inference_config.
  - Each host runs one cell at a time and pulls the next from a shared queue,
    the most expensive cells first (estimated from the bs=1 TPC sweep), so the
    sweep ends when the longest cell does.
  - Each cell writes its own CSV under --out-dir: hosts never append to the
    same file over NFS. A cell whose CSV already holds one row per batch size
    is skipped, so a rerun resumes. At the end the cells are concatenated into
    config.log_file (never overwritten: pass --merge-to for another name).
  - Before starting, each host gets the clocks device/ servers run with
    (persistence on, graphics clock locked at 1590 MHz, as
    site_manager/deployment_handler.py sets them). A host that already has a
    process on its GPU is left out unless --force.

Usage (from serving/planner/profiler, on the orchestrator):
    python distribute.py --dry-run                 # show the plan
    python distribute.py                           # all 16 hosts
    python distribute.py --hosts device1,device2   # a subset
    python distribute.py --merge-only              # just merge the cell CSVs

What is profiled comes from config.py as main.py reads it: tasks (after
PROFILE_ONLY), their inference_config batch sizes, n_requests, n_warmup,
tpc_mode. tpc_counts is computed from the local GPU in config.py, and this
host has none, so it is passed here (--tpc-counts).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

PROFILER_DIR = Path(__file__).resolve().parent
SERVING_DIR = PROFILER_DIR.parents[1]
sys.path.insert(0, str(PROFILER_DIR))
sys.path.insert(0, str(SERVING_DIR))

import config as pcfg                                            # noqa: E402
from experiments.end_to_end_realworld_mix import user_config as ucfg  # noqa: E402
from site_manager import config as scfg                          # noqa: E402

DEFAULT_TPC_COUNTS = "20,14,10,8,6,4,2,1"
BS1_SWEEP = PROFILER_DIR / "combined_metrics_t4_tpc_sweep.csv"


# ── Cells ────────────────────────────────────────────────────────────────────

def _batch_sizes(task_info: dict) -> list:
    bs = task_info["inference_config"]["batch_size"]
    return bs if isinstance(bs, list) else [bs]


def _cell_id(task: str, backbone: str, tpc) -> str:
    return f"{backbone}__{task}__tpc{tpc if tpc is not None else 'all'}"


def _load_bs1_latency() -> dict:
    """{backbone: {tpc: avg_latency_ms}} from the bs=1 sweep, for ordering."""
    lat: dict = defaultdict(dict)
    if BS1_SWEEP.is_file():
        with open(BS1_SWEEP, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    lat[row["backbone"]][int(float(row["tpc_count"]))] = float(row["avg_latency_ms"])
                except (KeyError, ValueError):
                    pass
    return lat


def _estimate_s(backbone: str, tpc, batch_sizes: list, lat: dict) -> float:
    """Rough cell run time, only to run the long cells first.

    Per-sample compute on k TPCs ~ lat(20) * knee / k, where knee is the
    fewest TPCs within 1.1x of full-GPU latency at bs=1 (matches momentlarge's
    measured bs=32 cost on the full T4 to ~5%). A call takes the larger of
    that times b and the bs=1 latency.
    """
    v = lat.get(backbone)
    calls = pcfg.n_warmup + pcfg.n_requests
    if not v or 20 not in v:
        return 1e6 / (tpc or 20)          # unknown: keep low-TPC cells early
    k = tpc or 20
    lat_k = v.get(k) or v[20] * 20 / k
    knee = min(t for t in v if v[t] <= 1.1 * v[20])
    per_sample = v[20] * knee / k
    return calls * sum(max(lat_k, b * per_sample) for b in batch_sizes) / 1000.0 + 20.0


def build_cells(tpc_counts: list, out_dir: Path) -> list:
    lat = _load_bs1_latency()
    cells = []
    for task, info in pcfg.tasks.items():
        bss = _batch_sizes(info)
        for p in info["pipelines"]:
            for tpc in tpc_counts:
                cid = _cell_id(task, p["backbone"], tpc)
                cells.append({
                    "id":       cid,
                    "csv":      out_dir / f"{cid}.csv",
                    "log":      out_dir / "logs" / f"{cid}.log",
                    "n_rows":   len(bss),
                    "est_s":    _estimate_s(p["backbone"], tpc, bss, lat),
                    "payload":  {
                        "task_name": task,
                        "task_info": info,
                        "pipeline":  p,
                        "file_name": str(out_dir / f"{cid}.csv"),
                        "tpc_count": tpc,
                        "tpc_mode":  pcfg.tpc_mode,
                    },
                })
    cells.sort(key=lambda c: -c["est_s"])
    return cells


def _rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with open(path, newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


# ── ssh ──────────────────────────────────────────────────────────────────────

def _ssh_base(host: str) -> list:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
           "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30"]
    key = scfg.ssh_key
    if key and key != "None":
        cmd += ["-i", str(Path(key).expanduser())]
    return cmd + [f"{scfg.username}@{host}"]


def _remote(host: str, script: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(_ssh_base(host) + [f"bash -lc {shlex.quote(script)}"],
                          text=True, capture_output=True, **kw)


def _env_prefix() -> str:
    return (f"{scfg.cmds} && {scfg.activate_env} {scfg.timeseries_env} "
            f"&& export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib "
            f"&& cd {shlex.quote(str(PROFILER_DIR))}")


def prepare_host(name: str, host: str, force: bool, lock_clocks: bool) -> bool:
    r = _remote(host, "nvidia-smi --query-compute-apps=pid,process_name "
                      "--format=csv,noheader", timeout=60)
    if r.returncode != 0:
        print(f"[{name}] unreachable or no GPU: {r.stderr.strip() or r.stdout.strip()}")
        return False
    busy = r.stdout.strip()
    if busy and not force:
        print(f"[{name}] GPU busy, left out (use --force to include):\n    {busy}")
        return False
    if lock_clocks:
        r = _remote(host, "sudo nvidia-smi -pm 1 >/dev/null && "
                          "sudo nvidia-smi -lgc 1590,1590 >/dev/null", timeout=60)
        if r.returncode != 0:
            print(f"[{name}] WARNING: could not lock clocks: {r.stderr.strip()}")
    return True


def run_cell(name: str, host: str, cell: dict) -> bool:
    cell["csv"].unlink(missing_ok=True)            # drop a partial earlier run
    job = cell["log"].with_suffix(".json")
    job.write_text(json.dumps(cell["payload"]))
    script = (f"{_env_prefix()} && "
              f"python3 worker.py \"$(cat {shlex.quote(str(job))})\"")
    t0 = time.time()
    with open(cell["log"], "w") as log:
        log.write(f"[distribute] host={name} ({host}) start={time.ctime(t0)}\n")
        log.flush()
        rc = subprocess.run(_ssh_base(host) + [f"bash -lc {shlex.quote(script)}"],
                            stdout=log, stderr=subprocess.STDOUT).returncode
    # The CSV was written on the remote host; this host's NFS client can still
    # hold a cached "no such file" for it (fast cells finish within the
    # attribute-cache window). Re-list the directory to refresh, and wait.
    got = 0
    for _ in range(30):
        os.listdir(cell["csv"].parent)
        got = _rows(cell["csv"])
        if rc != 0 or got == cell["n_rows"]:
            break
        time.sleep(2)
    ok = rc == 0 and got == cell["n_rows"]
    print(f"[{name}] {'done' if ok else 'FAILED'} {cell['id']}  "
          f"{(time.time() - t0) / 60:.1f} min (est {cell['est_s'] / 60:.1f})  "
          f"rows {got}/{cell['n_rows']}  rc={rc}", flush=True)
    return ok


def host_loop(name: str, host: str, q: "queue.Queue", failed: list) -> None:
    while True:
        try:
            cell = q.get_nowait()
        except queue.Empty:
            return
        try:
            if not run_cell(name, host, cell):
                failed.append(cell["id"])
        except Exception as exc:                   # keep the host going
            print(f"[{name}] ERROR {cell['id']}: {exc}", flush=True)
            failed.append(cell["id"])


# ── Merge ────────────────────────────────────────────────────────────────────

def merge(cells: list, dest: Path) -> None:
    if dest.exists():
        print(f"[merge] {dest} exists, not overwriting: pass --merge-to <new name>")
        return
    rows, fields = [], None
    for c in sorted(cells, key=lambda c: c["id"]):
        if not c["csv"].is_file():
            continue
        with open(c["csv"], newline="") as f:
            rd = csv.DictReader(f)
            fields = fields or rd.fieldnames
            rows.extend(rd)
    if not rows:
        print("[merge] no cell CSVs to merge")
        return
    with open(dest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[merge] {len(rows)} rows from {sum(c['csv'].is_file() for c in cells)} "
          f"cells -> {dest}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hosts", default=None,
                    help="comma-separated device names from user_config (default: all)")
    ap.add_argument("--tpc-counts", default=DEFAULT_TPC_COUNTS,
                    help=f"comma-separated TPC counts (default {DEFAULT_TPC_COUNTS}); "
                         "'none' = one unpartitioned run")
    ap.add_argument("--out-dir", default=None,
                    help="per-cell CSVs and logs (default: <log_file stem>_cells/)")
    ap.add_argument("--merge-to", default=None,
                    help="merged CSV (default: config.log_file)")
    ap.add_argument("--force", action="store_true", help="use hosts whose GPU is busy")
    ap.add_argument("--no-lock-clocks", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    tpc_counts = ([None] if args.tpc_counts.strip().lower() == "none"
                  else [int(x) for x in args.tpc_counts.split(",")])
    out_dir = Path(args.out_dir) if args.out_dir else \
        PROFILER_DIR / f"{Path(pcfg.log_file).stem}_cells"
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    dest = Path(args.merge_to) if args.merge_to else PROFILER_DIR / pcfg.log_file

    cells = build_cells(tpc_counts, out_dir)
    todo = [c for c in cells if _rows(c["csv"]) != c["n_rows"]]

    names = args.hosts.split(",") if args.hosts else list(ucfg.devices)
    hosts = [(n, ucfg.devices[n]["ip"]) for n in names]

    print(f"cells: {len(cells)} ({len(cells) - len(todo)} already done, {len(todo)} to run)")
    print(f"  pipelines: {sorted({(c['payload']['task_name'], c['payload']['pipeline']['backbone']) for c in cells})}")
    print(f"  tpc_counts={tpc_counts}  n_requests={pcfg.n_requests}  "
          f"n_warmup={pcfg.n_warmup}  tpc_mode={pcfg.tpc_mode}")
    print(f"  out_dir={out_dir}\n  merge_to={dest}")
    est = sum(c["est_s"] for c in todo)
    longest = max((c["est_s"] for c in todo), default=0)
    print(f"  estimate: {est / 3600:.1f} GPU-h total; with {len(hosts)} hosts "
          f"~{max(est / max(len(hosts), 1), longest) / 3600:.1f} h "
          f"(longest cell {longest / 60:.0f} min)")

    if args.merge_only:
        merge(cells, dest)
        return 0
    if args.dry_run:
        for c in todo[:10]:
            print(f"    {c['id']:40s} ~{c['est_s'] / 60:5.1f} min")
        if len(todo) > 10:
            print(f"    ... {len(todo) - 10} more")
        return 0
    if pcfg.tpc_mode == "none" and any(t is not None for t in tpc_counts):
        print("config.tpc_mode is 'none': worker.py would ignore the TPC counts")
        return 1

    ready = [(n, h) for n, h in hosts
             if prepare_host(n, h, args.force, not args.no_lock_clocks)]
    if not ready:
        print("no hosts available")
        return 1
    print(f"running on {len(ready)} hosts: {[n for n, _ in ready]}")

    q: "queue.Queue" = queue.Queue()
    for c in todo:
        q.put(c)
    failed: list = []
    threads = [threading.Thread(target=host_loop, args=(n, h, q, failed), daemon=True)
               for n, h in ready]
    t0 = time.time()
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=5)
    except KeyboardInterrupt:
        print("\ninterrupted: stopping worker.py on the hosts")
        for n, h in ready:
            _remote(h, "pkill -f 'python3 worker.py' || true", timeout=30)
        return 130

    print(f"\nfinished in {(time.time() - t0) / 3600:.2f} h; failed cells: {failed or 'none'}")
    if failed:
        print("rerun the same command to retry them (finished cells are skipped)")
        return 1
    merge(cells, dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
