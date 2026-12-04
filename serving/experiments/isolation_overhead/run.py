#!/usr/bin/env python3
"""isolation_overhead — single-task overhead of each serving arm
(ST / Share / FMVisor; see run.sh for the server settings of each arm).

Sends requests directly to a running device gRPC server (no orchestrator).
Uses a closed-loop sender: the next request is sent only after the previous
one completes. This isolates pure per-request latency overhead.

Metrics per arm:
  - avg / p50 / p95 / p99 end-to-end latency and server service time (ms)
  - throughput (req/s)
  - GPU memory: gpu_allocated_mb (PyTorch allocations the server reports at
    load) and gpu_proc_mem_mb (nvidia-smi: every process on the GPU, CUDA
    contexts included — this is what shows fmvisor's per-process cost)

Usage (from serving/):
    python experiments/isolation_overhead/run.py \\
        --backbone momentbase --task ecgclass --duration 60 \\
        --arm fmvisor --isolation-mode process --cuda-index 0
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

SERVING_DIR = Path(__file__).resolve().parents[2]
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))

import numpy as np
from torch.utils.data import DataLoader

from site_manager.grpc_client import EdgeRuntimeClient
from site_manager.config import DATASET_DIR as _DATASET_DIR


# ---------------------------------------------------------------------------
# Task library
# ---------------------------------------------------------------------------

TASK_TYPES: Dict[str, str] = {
    # tsfm
    "ecgclass":     "classification",
    "gestureclass": "classification",
    "sysbp":        "regression",
    "diasbp":       "regression",
    "heartrate":    "regression",
    "eclfore":      "forecasting",
    "etth1fore":    "forecasting",
    "exchangefore": "forecasting",
    "trafficfore":  "forecasting",
    "weatherfore":  "forecasting",
    # vision
    "nyudepth":     "monocular",
    "vocseg":       "linear_seg",
}

# Per-task decoder path template (passed to backbone). None → no decoder.
DECODER_PATHS: Dict[str, str] = {
    "ecgclass":     "{task}_{backbone}_mlp",
    "gestureclass": "{task}_{backbone}_mlp",
    "sysbp":        "{task}_{backbone}_mlp",
    "diasbp":       "{task}_{backbone}_mlp",
    "heartrate":    "{task}_{backbone}_mlp",
    "eclfore":      "{task}_{backbone}_mlp",
    "etth1fore":    "{task}_{backbone}_mlp",
    "exchangefore": "{task}_{backbone}_mlp",
    "trafficfore":  "{task}_{backbone}_mlp",
    "weatherfore":  "{task}_{backbone}_mlp",
    "nyudepth":     "nyudepth_{backbone}_monocular",
    "vocseg":       None,
}

VISION_TASKS = {"nyudepth", "vocseg"}
NYUDEPTH_PATH  = os.environ.get("NYUDEPTH_PATH",  "../../FMTK/dataset/nyu-depth-v2")
PASCALVOC_PATH = os.environ.get("PASCALVOC_PATH", "../../FMTK/dataset/PASCAL-VOC")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_sample(task: str) -> Dict:
    """Load a single sample for the given task (tsfm or vision)."""
    cfg = {"batch_size": 1, "shuffle": False}

    if task in VISION_TASKS:
        from fmtk.datasetloaders.nyudepthv2 import NYUDepthV2Dataset
        from fmtk.datasetloaders.voc12 import VOC12Dataset
        loaders = {
            "nyudepth": lambda: DataLoader(
                NYUDepthV2Dataset({"dataset_path": NYUDEPTH_PATH},
                                  {"task_type": "regression"}, "test"), **cfg),
            "vocseg":   lambda: DataLoader(
                VOC12Dataset({"dataset_path": PASCALVOC_PATH, "target_size": 224},
                             {"task_type": "segmentation"}, "test"), **cfg),
        }
    else:
        from fmtk.datasetloaders.ecg5000 import ECG5000Dataset
        from fmtk.datasetloaders.uwavegesture import UWaveGestureLibraryALLDataset
        from fmtk.datasetloaders.ppg import PPGDataset
        from fmtk.datasetloaders.ecl import ECLDataset
        from fmtk.datasetloaders.etth1 import ETTh1Dataset
        from fmtk.datasetloaders.exchange import ExchangeDataset
        from fmtk.datasetloaders.traffic import TrafficDataset
        from fmtk.datasetloaders.weather import WeatherDataset
        d = _DATASET_DIR
        loaders = {
            "ecgclass":     lambda: DataLoader(ECG5000Dataset({"dataset_path": f"{d}/ECG5000"}, {"task_type": "classification"}, "test"), **cfg),
            "gestureclass": lambda: DataLoader(UWaveGestureLibraryALLDataset({"dataset_path": f"{d}/UWaveGestureLibraryAll", "seq_len": 512}, {"task_type": "classification"}, "test"), **cfg),
            "sysbp":        lambda: DataLoader(PPGDataset({"dataset_path": f"{d}/PPG-data", "seq_len": 512, "num_channels": 1}, {"task_type": "regression", "label": "sysbp"}, "test"), **cfg),
            "diasbp":       lambda: DataLoader(PPGDataset({"dataset_path": f"{d}/PPG-data", "seq_len": 512, "num_channels": 1}, {"task_type": "regression", "label": "diasbp"}, "test"), **cfg),
            "heartrate":    lambda: DataLoader(PPGDataset({"dataset_path": f"{d}/PPG-data", "seq_len": 512, "num_channels": 1}, {"task_type": "regression", "label": "hr"}, "test"), **cfg),
            "eclfore":      lambda: DataLoader(ECLDataset({"dataset_path": f"{d}/ElectricityLoad-data"}, {"task_type": "forecasting", "seq_len": 512}, "test"), **cfg),
            "etth1fore":    lambda: DataLoader(ETTh1Dataset({"dataset_path": f"{d}/ETTh1"}, {"task_type": "forecasting", "seq_len": 512}, "test"), **cfg),
            "exchangefore": lambda: DataLoader(ExchangeDataset({"dataset_path": f"{d}/Exchange"}, {"task_type": "forecasting", "seq_len": 512}, "test"), **cfg),
            "trafficfore":  lambda: DataLoader(TrafficDataset({"dataset_path": f"{d}/Traffic"}, {"task_type": "forecasting", "seq_len": 512}, "test"), **cfg),
            "weatherfore":  lambda: DataLoader(WeatherDataset({"dataset_path": f"{d}/Weather"}, {"task_type": "forecasting"}, "test"), **cfg),
        }
    if task not in loaders:
        raise ValueError(f"Unknown task: {task}")
    loader = loaders[task]()
    batch = next(iter(loader))
    x    = batch["x"].numpy().astype(np.float32)
    mask = batch.get("mask")
    if mask is not None:
        mask = mask.numpy().astype(np.float32)
    print(f"[Data] Loaded {task}: x.shape={x.shape}")
    return {"x": x, "mask": mask}


# ---------------------------------------------------------------------------
# Deploy
# ---------------------------------------------------------------------------

async def deploy(device_url: str, backbone: str, task: str) -> Dict:
    client = EdgeRuntimeClient(device_url)
    try:
        await client.wait_ready()
        path_tpl = DECODER_PATHS[task]
        decoder_path = path_tpl.format(task=task, backbone=backbone) if path_tpl else None
        decoders = [{"task": task, "type": TASK_TYPES[task], "path": decoder_path}]
        payload  = json.dumps({"backbone": backbone, "decoders": decoders})
        print(f"[Deploy] backbone={backbone}  task={task} ...")
        resp = await client.control("load", payload)
        print(f"[Deploy] status={resp['status']}")
        if "error" in resp.get("status", "").lower():
            raise RuntimeError(f"Deploy failed: {resp}")
        mem = _parse_gpu_mb(resp.get("logger_summary", ""))
        print(f"[Deploy] gpu_allocated={mem['gpu_allocated_mb']:.1f} MB ")
        return mem
    finally:
        await client.close()


def _parse_gpu_mb(logger_summary_str: str) -> Dict:
    try:
        summary = eval(logger_summary_str)
        allocated = reserved = 0.0
        for section_stats in summary.values():
            if isinstance(section_stats, dict):
                allocated += float(section_stats.get("gpu allocated", section_stats.get("gpu peak", 0.0)))
                reserved  += float(section_stats.get("gpu reserved", 0.0))
        return {"gpu_allocated_mb": allocated}
    except Exception as e:
        print(f"[Memory] Parse failed: {e!r}  raw={logger_summary_str!r}")
        return {"gpu_allocated_mb": 0.0}


def gpu_proc_mem(cuda_index: str) -> Dict:
    """Sum nvidia-smi used_memory over every compute process on the GPU.
    Assumes the GPU runs nothing but this experiment's server."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", str(cuda_index),
             "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
    except Exception as e:
        print(f"[Memory] nvidia-smi failed: {e!r}")
        return {"gpu_proc_mem_mb": 0.0, "gpu_n_procs": 0}
    rows = [line.split(",") for line in out.strip().splitlines() if line.strip()]
    total = sum(float(r[1]) for r in rows if len(r) >= 2 and r[1].strip().replace(".", "").isdigit())
    print(f"[Memory] nvidia-smi: {len(rows)} process(es) on GPU {cuda_index}, {total:.0f} MB")
    return {"gpu_proc_mem_mb": total, "gpu_n_procs": len(rows)}


# ---------------------------------------------------------------------------
# Closed-loop sender
# ---------------------------------------------------------------------------

async def run_closed_loop(
    device_url: str,
    task: str,
    sample: Dict,
    duration: float,
) -> Dict[str, List[float]]:
    """Send requests one at a time for `duration` seconds. Returns lists of
    end-to-end latency (s) and server-side service time (s) per request."""
    client = EdgeRuntimeClient(device_url)
    await client.wait_ready()

    latencies: List[float] = []
    service_times: List[float] = []
    req_id = 0
    deadline = time.time() + duration
    while time.time() < deadline:
        t_send = time.time()
        try:
            resp = await client.infer({
                "req_id": req_id,
                "task":   task,
                "x":      sample["x"],
                "mask":   sample.get("mask"),
            })
            latencies.append(time.time() - t_send)
            service_times.append(resp.get("server_time_ns", 0) / 1e9)
        except Exception as e:
            print(f"[Run] req_id={req_id} error: {e}")
        req_id += 1

    await client.close()
    n = len(latencies)
    print(f"[Run] completed={n}  "
          f"e2e_avg={sum(latencies)/n*1000:.1f}ms  e2e_p99={np.percentile(latencies, 99)*1000:.1f}ms  "
          f"svc_avg={sum(service_times)/n*1000:.1f}ms  svc_p99={np.percentile(service_times, 99)*1000:.1f}ms")
    return {"latencies": latencies, "service_times": service_times}


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

SUMMARY_FIELDS = [
    "arm", "isolation_mode", "backbone", "task",
    "duration_s", "n_completed",
    "avg_lat_ms", "p50_lat_ms", "p95_lat_ms", "p99_lat_ms",
    "avg_svc_ms", "p50_svc_ms", "p95_svc_ms", "p99_svc_ms",
    "throughput_rps",
    "gpu_allocated_mb",
    "gpu_proc_mem_mb", "gpu_n_procs",
]


def _compute_row(arm: str, isolation_mode: str, backbone: str, task: str,
                 duration: float, latencies: List[float],
                 service_times: List[float], gpu_mem: Dict) -> Dict:
    n = len(latencies)
    def _ms(xs, q):
        return round(float(np.percentile(xs, q)) * 1000 if xs else 0.0, 3)
    return {
        "arm":             arm,
        "isolation_mode":  isolation_mode,
        "backbone":        backbone,
        "task":            task,
        "duration_s":      duration,
        "n_completed":     n,
        "avg_lat_ms":      round(sum(latencies) / n * 1000 if n else 0.0, 3),
        "p50_lat_ms":      _ms(latencies, 50),
        "p95_lat_ms":      _ms(latencies, 95),
        "p99_lat_ms":      _ms(latencies, 99),
        "avg_svc_ms":      round(sum(service_times) / n * 1000 if n else 0.0, 3),
        "p50_svc_ms":      _ms(service_times, 50),
        "p95_svc_ms":      _ms(service_times, 95),
        "p99_svc_ms":      _ms(service_times, 99),
        "throughput_rps":  round(n / duration if duration > 0 else 0.0, 4),
        "gpu_allocated_mb": round(gpu_mem.get("gpu_allocated_mb", 0.0), 2),
        "gpu_proc_mem_mb":  round(gpu_mem.get("gpu_proc_mem_mb", 0.0), 1),
        "gpu_n_procs":      gpu_mem.get("gpu_n_procs", 0),
    }


def _append_summary(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open() as f:
            header = f.readline().strip().split(",")
        if header != SUMMARY_FIELDS:
            raise RuntimeError(
                f"{path} has an older column layout ({header}); "
                f"use a new --exp-dir or move the old summary.csv away.")
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)


def _print_row(row: Dict) -> None:
    print(
        f"\n  {'arm':<10}  {'task':<14}  {'n':>6}  "
        f"{'e2e_avg':>8}  {'e2e_p99':>8}  "
        f"{'svc_avg':>8}  {'svc_p99':>8}  "
        f"{'rps':>6}  {'gpu_alloc_mb':>12}  {'nvsmi_mb':>9}"
    )
    print(
        f"  {row['arm']:<10}  {row['task']:<14}  {row['n_completed']:>6}  "
        f"{float(row['avg_lat_ms']):>8.1f}  {float(row['p99_lat_ms']):>8.1f}  "
        f"{float(row['avg_svc_ms']):>8.1f}  {float(row['p99_svc_ms']):>8.1f}  "
        f"{float(row['throughput_rps']):>6.2f}  "
        f"{float(row['gpu_allocated_mb']):>12.1f}  "
        f"{float(row['gpu_proc_mem_mb']):>9.0f}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="isolation_overhead experiment")
    parser.add_argument("--device-url",     default=os.environ.get("DEVICE_URL", "localhost:8000"))
    parser.add_argument("--backbone",       default=os.environ.get("BACKBONE", "momentbase"))
    parser.add_argument("--task",           default=os.environ.get("TASK", "ecgclass"))
    parser.add_argument("--duration",       type=float, default=float(os.environ.get("DURATION", "30")))
    parser.add_argument("--isolation-mode", default=os.environ.get("ISOLATION_MODE", "shared"),
                        choices=["shared", "process", "none"])
    parser.add_argument("--arm", default=None,
                        help="arm name recorded in summary.csv: st | shared | fmvisor | none "
                             "(default: the isolation mode)")
    parser.add_argument("--cuda-index", default=os.environ.get("CUDA_INDEX", "0"),
                        help="GPU index for the nvidia-smi memory reading")
    parser.add_argument("--exp-dir",        default=os.environ.get("EXP_DIR",
                                            "experiments/isolation_overhead/results"))
    parser.add_argument("--skip-load",      action="store_true",
                        default=os.environ.get("SKIP_LOAD", "").lower() in ("1", "true"))
    args = parser.parse_args()
    arm = args.arm or args.isolation_mode

    summary_path = (SERVING_DIR / args.exp_dir / "summary.csv").resolve()

    print("\n" + "═" * 60)
    print("  isolation_overhead experiment")
    print("═" * 60)
    print(f"  Device URL     : {args.device_url}")
    print(f"  Backbone       : {args.backbone}")
    print(f"  Task           : {args.task}")
    print(f"  Arm            : {arm}  (isolation mode {args.isolation_mode})")
    print(f"  Duration       : {args.duration}s")
    print(f"  Summary        : {summary_path}")
    print("═" * 60)

    sample = load_sample(args.task)

    async def run() -> Dict:
        gpu_mem = {"gpu_allocated_mb": 0.0}
        if not args.skip_load:
            gpu_mem = await deploy(args.device_url, args.backbone, args.task)
            await asyncio.sleep(1)

        print(f"\n[Run] Starting closed-loop for {args.duration}s ...")
        timings = await run_closed_loop(
            device_url=args.device_url,
            task=args.task,
            sample=sample,
            duration=args.duration,
        )
        # Server still up and warm: read what every process holds on the GPU.
        gpu_mem.update(gpu_proc_mem(args.cuda_index))
        return _compute_row(
            arm, args.isolation_mode, args.backbone, args.task,
            args.duration, timings["latencies"], timings["service_times"], gpu_mem,
        )

    row = asyncio.run(run())
    _append_summary(summary_path, row)
    _print_row(row)
    print(f"\n[INFO] Summary appended to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
