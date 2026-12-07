#!/usr/bin/env python3
"""End-to-end real-world (mix) experiment runner.

Runs a single (mix, arm) scenario. The mix is identified by its label
(e.g. mix_L8_M8_H8), matching the directory produced by
experiments.end_to_end_realworld_mix.deployments.generate. The arm
(--condition, an entry of user_config.arms) picks the placement plan to run
and the device-server settings forced onto every deployment in it.

Usage (from serving/):
    python -m experiments.end_to_end_realworld_mix.run \
        --mix-label mix_L8_M8_H8 --condition fmvisor \
        --output-dir experiments/end_to_end_realworld_mix/results/mix_L8_M8_H8/fmvisor
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict

SERVING_DIR = Path(__file__).resolve().parents[2]
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))

from client.runner import TraceRunner
from experiments.end_to_end_realworld_mix import user_config as cfg
from site_manager.local import LocalSiteManager

DEPLOYMENTS_DIR = Path(__file__).resolve().parent / "deployments"


def _load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing: {path}\n"
            "Run:  python -m experiments.end_to_end_realworld_mix.deployments.generate"
        )
    return json.loads(path.read_text())


def _apply_runtime_defaults(plan: dict, task_rps: Dict[str, float]) -> None:
    exp = cfg.experiment
    counts: Counter = Counter()
    for site in plan.get("sites", []):
        for dep in site.get("deployments", []):
            host = dep["device"].rsplit(":", 1)[0]
            counts[(host, dep.get("cuda", ""))] += 1

    for site in plan.get("sites", []):
        for dep in site.get("deployments", []):
            dep.setdefault("max_batch_size",    exp.get("max_batch_size", 32))
            dep.setdefault("max_batch_wait_ms", exp.get("max_batch_wait_ms", 0))
            dep.setdefault("isolation_mode",    exp.get("isolation_mode", "shared"))
            if exp.get("max_model_len") is not None:
                dep.setdefault("max_model_len", exp["max_model_len"])
            host = dep["device"].rsplit(":", 1)[0]
            n = counts.get((host, dep.get("cuda", "")), 1)
            dep.setdefault("gpu_memory_utilization", round(0.85 / n, 4))
            for t, tentry in dep.get("tasks", {}).items():
                rate = float(task_rps[t])
                # request_per_sec is the router's weight for this replica: keep
                # the share the placer routed here (a task split over replicas
                # has one per replica). Plans that store none get the full rate.
                tentry["request_per_sec"]          = float(tentry.get("request_per_sec", rate))
                tentry["total_requested_workload"] = rate


def _profiled_tpc_counts(profile: str, backbone: str) -> list:
    with open(profile, newline="") as f:
        return sorted({int(r["tpc_count"]) for r in csv.DictReader(f)
                       if r.get("backbone") == backbone and r.get("tpc_count")})


def _apply_arm_settings(plan: dict, arm: dict) -> None:
    """Force the arm's device-server settings onto every deployment.

    Assigned, not defaulted: generate.py writes scheduler_policy and
    worker_mode into each deployment, and those must not win.

    BFQ (scheduler_policy 'bfq') also gets, per deployment: the cost profile,
    its backbone, the profiled TPC count nearest its partition (the profile
    has 20, 14, 10, 8, 6, 4, 2, 1), and with bfq_weights='rate' task_rates of
    1/rate: the server weights a task by 1/task_rate, so this makes weights
    proportional to each task's provisioned rate on this replica.
    """
    settings = {k: v for k, v in arm.items() if k not in ("plan", "bfq_weights")}
    profile = None
    if settings.get("scheduler_policy") == "bfq":
        from planner.schedulers.tpc_place import DEFAULT_PROFILE
        profile = str(Path(cfg.experiment.get("tpc_profile") or DEFAULT_PROFILE).resolve())
    for site in plan.get("sites", []):
        for dep in site.get("deployments", []):
            dep.update(settings)
            if profile:
                counts = _profiled_tpc_counts(profile, dep["backbone"])
                want = int(dep.get("tpc_count") or max(counts))
                dep["bfq_profile"]   = profile
                dep["bfq_backbone"]  = dep["backbone"]
                dep["bfq_tpc_count"] = min(counts, key=lambda k: (abs(k - want), k))
                if arm.get("bfq_weights") == "rate":
                    dep["task_rates"] = {t: 1.0 / max(float(e["request_per_sec"]), 1e-6)
                                         for t, e in dep.get("tasks", {}).items()}
            if dep.get("isolation_mode") == "process":
                dep["max_tasks"] = max(16, len(dep.get("tasks", {})))
                if dep.get("tpc_partition"):
                    print(f"[Runner] WARNING: {dep['device']} {dep['backbone']}: process "
                          f"mode masks only the backbone stream to TPCs "
                          f"{dep['tpc_partition']}; task processes' heads run unmasked")


def _count_failures(output_dir: str, trace: list) -> dict:
    """Per task: requests in the trace vs requests in the latency CSV.

    TraceRunner writes only successful requests to the CSV and drops the rest
    (RPC errors, non-ok status such as queue_full), so the difference is the
    number that failed.
    """
    sent: Counter = Counter(r["task"] for r in trace)
    ok: Counter = Counter()
    csv_path = os.path.join(output_dir, "request_latency_results.csv")
    if os.path.isfile(csv_path):
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                ok[row["task"]] += 1
    per_task = {t: {"sent": n, "ok": ok[t], "failed": n - ok[t]}
                for t, n in sorted(sent.items())}
    return {
        "sent":     sum(sent.values()),
        "ok":       sum(ok[t] for t in sent),
        "failed":   sum(v["failed"] for v in per_task.values()),
        "per_task": per_task,
    }


def _mirror_synthetic_tasks(task_meta: Dict[str, str]) -> None:
    max_seed = max((t.get("seed", 0) for t in cfg.tasks.values()), default=0)
    for synth, base in task_meta.items():
        if synth == base or synth in cfg.tasks:
            continue
        if base not in cfg.tasks:
            raise KeyError(f"task_meta references unknown base task {base!r}")
        entry = dict(cfg.tasks[base])
        max_seed += 100
        entry["seed"] = max_seed
        cfg.tasks[synth] = entry


def _placed_tasks(plan_name: str, slots: list) -> set:
    """fmaas-layout slots (fmaas, fmvisor, sp) list 'tasks'; Clipper's a 'task'."""
    if slots and "tasks" in slots[0]:
        return {t["task"] for s in slots for t in s["tasks"]}
    return {s["task"] for s in slots}


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end real-world (mix) runner")
    parser.add_argument("--mix-label", required=True,
                        help="Scenario directory label, e.g. mix_L8_M8_H8")
    parser.add_argument("--condition",  required=True, choices=sorted(cfg.arms),
                        help="Serving arm, an entry of user_config.arms")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--duration",   type=float, default=None)
    args = parser.parse_args()

    exp        = cfg.experiment
    duration   = float(args.duration or exp["duration"])
    warmup_gap = float(exp.get("warmup_gap", 2.0))
    arm        = cfg.arms[args.condition]
    plan_name  = arm["plan"]

    scenario_dir = DEPLOYMENTS_DIR / args.mix_label
    plan         = _load_json(scenario_dir / f"{plan_name}.json")
    slots        = _load_json(scenario_dir / f"{plan_name}_slots.json")
    task_meta    = _load_json(scenario_dir / "task_meta.json")
    full_trace   = _load_json(scenario_dir / "trace.json")
    task_rps     = _load_json(scenario_dir / "task_rps.json")
    mix          = _load_json(scenario_dir / "mix.json")

    _mirror_synthetic_tasks(task_meta)

    placed = _placed_tasks(plan_name, slots)
    rejected = sorted(set(task_meta) - placed)
    if rejected:
        print(f"[Runner] {len(rejected)} tasks not placed by {plan_name}: "
              f"{rejected}")
    full_trace = [r for r in full_trace if r["task"] in placed]

    _apply_runtime_defaults(plan, task_rps)
    _apply_arm_settings(plan, arm)

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "deployment_plan.json"), "w") as f:
        json.dump(plan, f, indent=2)
    with open(os.path.join(output_dir, "run_config.json"), "w") as f:
        json.dump({
            "mix_label":     args.mix_label,
            "mix":           mix,
            "n_requested":   len(task_meta),
            "n_placed":      len(placed),
            "placed_tasks":  sorted(placed),
            "rejected":      rejected,
            "condition":     args.condition,
            "plan":          plan_name,
            "arm":           arm,
            "duration":      duration,
            "task_rps":      task_rps,
            "experiment":    dict(exp),
        }, f, indent=2, default=str)

    print(f"[Runner] {args.mix_label}  condition={args.condition}  plan={plan_name}  "
          f"placed={len(placed)}  rejected={len(rejected)}  "
          f"trace={len(full_trace)} reqs")

    init_trace = sorted(
        [r for r in full_trace if float(r["req_time"]) < duration],
        key=lambda r: float(r["req_time"]),
    )

    site_mgr = LocalSiteManager(output_dir)
    runner   = None
    try:
        site_mgr.deploy(plan, output_dir)
        runner = TraceRunner(
            site_mgr.live_plan, init_trace, output_dir,
            warmup_burst_secs=float(exp.get("warmup_burst_secs", 0.0)),
            warmup_max_batch=(int(exp.get("max_batch_size", 1))
                              if exp.get("warmup_batch_sizes", False) else 0),
        )

        async def _go():
            await runner.warmup()
            start_epoch = time.time() + warmup_gap
            runner.start_epoch = start_epoch
            print(f"[Runner] Warmup done. Trace starts in {warmup_gap:.1f}s…")
            await asyncio.sleep(warmup_gap)
            await runner.run(start_epoch=start_epoch, duration=duration)

        asyncio.run(_go())

    finally:
        if runner is not None:
            if hasattr(runner, "start_epoch"):
                rc_path = os.path.join(output_dir, "run_config.json")
                try:
                    with open(rc_path) as f:
                        rc = json.load(f)
                    rc["start_epoch"] = runner.start_epoch
                    with open(rc_path, "w") as f:
                        json.dump(rc, f, indent=2, default=str)
                except Exception:
                    pass
            runner.save_results()
            failures = _count_failures(output_dir, init_trace)
            with open(os.path.join(output_dir, "request_failures.json"), "w") as f:
                json.dump(failures, f, indent=2)
            print(f"[Runner] Requests: {failures['ok']} ok / {failures['sent']} sent "
                  f"({failures['failed']} failed)")
        site_mgr.cleanup()

    print(f"[Runner] Done. Results in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
