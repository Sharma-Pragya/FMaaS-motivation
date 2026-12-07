"""TPC-aware, worst-fit placement for FMVisor (shared backbones) and SP.

Placement measures a GPU in TPCs, not in a 0-1 utilization: every deployment
needs k_min TPCs to carry its load, and a GPU is feasible while the k_min of
the deployments on it sum to at most its TPC count (20 on a T4) and their
memory fits. Every change to a GPU re-checks all of it, so a task that grows a
deployment cannot push that deployment's neighbours out of their TPCs.

Cost model (TPCCostModel), from a profiler TPC x batch-size sweep
(planner/profiler/combined_metrics_t4_tpc_bs_sweep.csv):
    T(k, b)     batch latency (avg_latency_ms) of backbone + decoder on k TPCs
                at batch size b; interpolated linearly in 1/k between profiled
                TPC counts (compute-bound time scales ~1/k) and linearly in b
                between profiled batch sizes.
    cap(k)      the most requests/s k TPCs sustain: max over b <= b_max of
                b / T(k, b), where b_max is the largest batch whose latency
                T(k, b) stays within the tasks' latency target (slo_ms) and
                max_batch_size. If even T(k, 1) exceeds the target, cap = 0.
                slo_ms=None drops the target (b_max = max_batch_size).
    k_min(R)    fewest TPCs with R <= util_cap * cap(k).

Placement, tasks one at a time in the order given (callers pass highest rate
first), as Algorithm 1 (Max-Share) with worst-fit orders:
    share=True  (FMVisor): candidate endpoints start as the GPUs already
                running the task's backbone; then GPUs without it are added
                one at a time. Both are ordered most free TPCs first (then
                most free memory), so load spreads and backbones share a GPU
                only once every GPU is in use. With each candidate set: first
                try the whole task on one endpoint, then split its rate
                across the endpoints in order. Reject if no set works.
    share=False (SP): the same loop with no existing endpoints: every task
                gets its own deployment(s) and is never co-located with
                another task's.

After placement, a GPU with one deployment runs unpartitioned (all TPCs). A
GPU with several gives each its k_min plus a share of the leftover TPCs
proportional to k_min, as contiguous TPC ranges.

CLI, a per-GPU report for a generated scenario (from serving/):
    python -m planner.schedulers.tpc_place \
        --scenario experiments/end_to_end_realworld_mix/deployments/mix_L35_M30_H20
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DEFAULT_PROFILE = (Path(__file__).resolve().parents[1] / "profiler"
                   / "combined_metrics_t4_tpc_bs_sweep.csv")
EPS = 1e-9


# ── Cost model ───────────────────────────────────────────────────────────────

def _interp(x: float, xs: List[float], ys: List[float]) -> float:
    """Piecewise-linear y(x) over sorted xs, clamped at both ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


class TPCCostModel:
    """Batch latency of each backbone on k TPCs at batch size b, and what
    load k TPCs carry. Build with from_csv() or directly from rows."""

    def __init__(self, rows: Iterable[dict], total_tpcs: int = 20,
                 util_cap: float = 0.8, max_batch_size: int = 32):
        self.total_tpcs = int(total_tpcs)
        self.util_cap = float(util_cap)
        self.max_batch_size = int(max_batch_size)
        # backbone -> k -> b -> ms; several task pipelines of one backbone
        # keep the slowest (the decoder is the only difference).
        lat: Dict[str, Dict[int, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
        self.backbone_mem: Dict[str, float] = {}
        self.act_mem: Dict[str, float] = defaultdict(float)
        self.decoder_mem: Dict[Tuple[str, str], float] = {}
        peaks: Dict[str, Dict[int, float]] = defaultdict(dict)
        for r in rows:
            bb, k, b = r["backbone"], int(float(r["tpc_count"])), int(float(r["inference_batch_size"]))
            ms = float(r["avg_latency_ms"])
            lat[bb][k][b] = max(ms, lat[bb][k].get(b, 0.0))
            if r.get("backbone_load_mem_mb"):
                self.backbone_mem[bb] = max(self.backbone_mem.get(bb, 0.0),
                                            float(r["backbone_load_mem_mb"]))
            if r.get("decoder_load_mem_mb") and r.get("task_name"):
                self.decoder_mem[(r["task_name"], bb)] = float(r["decoder_load_mem_mb"])
            if r.get("peak_gpu_mem_mb"):
                peaks[bb][b] = max(peaks[bb].get(b, 0.0), float(r["peak_gpu_mem_mb"]))
        for bb, pk in peaks.items():          # activations at the largest batch
            self.act_mem[bb] = max(0.0, pk[max(pk)] - pk[min(pk)])

        # Interpolation grids: per backbone, sorted TPC counts and, per TPC
        # count, sorted (b, ms). Only TPC counts profiled at every batch size.
        self._ks: Dict[str, List[int]] = {}
        self._bgrid: Dict[str, Dict[int, Tuple[List[float], List[float]]]] = {}
        for bb, by_k in lat.items():
            bsets = [set(v) for v in by_k.values()]
            common = set.intersection(*bsets)
            ks = sorted(k for k, v in by_k.items() if common <= set(v))
            bs = sorted(common)
            self._ks[bb] = ks
            self._bgrid[bb] = {k: (bs, [by_k[k][b] for b in bs]) for k in ks}
        self._cap_cache: Dict[Tuple[str, int, Optional[float]], float] = {}

    @classmethod
    def from_csv(cls, path=DEFAULT_PROFILE, device: str = "TESLA T4", **kw) -> "TPCCostModel":
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if (r.get("device") or "").upper() == device.upper()]
        if not rows:
            raise ValueError(f"no rows for device {device!r} in {path}")
        return cls(rows, **kw)

    def backbones(self) -> List[str]:
        return sorted(self._ks)

    def _check(self, backbone: str) -> None:
        if backbone not in self._ks:
            raise KeyError(f"backbone {backbone!r} not in the TPC profile")

    def batch_latency(self, backbone: str, k: float, b: float) -> float:
        """T(k, b) in ms, interpolated in 1/k and in b."""
        self._check(backbone)
        ks = self._ks[backbone]
        at_k = [_interp(b, *self._bgrid[backbone][kk]) for kk in ks]
        # Interpolate over 1/k: xs ascending means k descending.
        inv = [1.0 / kk for kk in reversed(ks)]
        return _interp(1.0 / k, inv, list(reversed(at_k)))

    def capacity(self, backbone: str, k: int, slo_ms: Optional[float] = None) -> float:
        """Max requests/s on k TPCs with batch latency within slo_ms."""
        key = (backbone, int(k), slo_ms)
        if key in self._cap_cache:
            return self._cap_cache[key]
        best = 0.0
        for b in range(1, self.max_batch_size + 1):
            t = self.batch_latency(backbone, k, b)
            if slo_ms is not None and t > slo_ms:
                break                         # T grows with b
            best = max(best, b * 1000.0 / t)
        self._cap_cache[key] = best
        return best

    def max_rate(self, backbone: str, k: int, slo_ms: Optional[float] = None) -> float:
        """Most load k TPCs may carry under util_cap."""
        if k < 1:
            return 0.0
        return self.util_cap * self.capacity(backbone, min(int(k), self.total_tpcs), slo_ms)

    def k_min(self, backbone: str, rate: float, slo_ms: Optional[float] = None) -> Optional[int]:
        """Fewest TPCs that carry `rate`, or None if a whole GPU cannot."""
        for k in range(1, self.total_tpcs + 1):
            if rate <= self.max_rate(backbone, k, slo_ms) + EPS:
                return k
        return None

    def steady_state(self, backbone: str, k: int, rate: float) -> Tuple[float, float]:
        """(batch size, batch latency ms) a zero-wait batcher settles at:
        each batch holds the requests that arrived during the previous one,
        b = rate * T(k, b), between 1 and max_batch_size."""
        b = 1.0
        for _ in range(100):
            nb = min(max(1.0, rate * self.batch_latency(backbone, k, b) / 1000.0),
                     float(self.max_batch_size))
            if abs(nb - b) < 1e-6:
                break
            b = nb
        return b, self.batch_latency(backbone, k, b)


# ── Placement state ──────────────────────────────────────────────────────────

@dataclass
class TaskReq:
    name: str
    backbone: str
    rate: float
    slo_ms: Optional[float] = None
    base_task: Optional[str] = None


@dataclass
class TPCDeployment:
    backbone: str
    tasks: Dict[str, float] = field(default_factory=dict)   # task -> rate here
    slo_ms: Optional[float] = None                         # tightest of its tasks
    k_min: int = 0
    mem_mb: float = 0.0
    tpc_partition: Optional[List[int]] = None              # set by finalize
    port: Optional[int] = None

    @property
    def rate(self) -> float:
        return sum(self.tasks.values())


@dataclass
class TPCGPU:
    name: str
    ip: str
    mem_mb: float
    tpcs: int
    cuda: str = "cuda:0"
    type: str = "TESLA T4"
    deps: List[TPCDeployment] = field(default_factory=list)

    @property
    def used_tpcs(self) -> int:
        return sum(d.k_min for d in self.deps)

    @property
    def free_tpcs(self) -> int:
        return self.tpcs - self.used_tpcs

    @property
    def used_mem(self) -> float:
        return sum(d.mem_mb for d in self.deps)

    @property
    def free_mem(self) -> float:
        return self.mem_mb - self.used_mem

    def dep_for(self, backbone: str) -> Optional[TPCDeployment]:
        for d in self.deps:
            if d.backbone == backbone:
                return d
        return None


def _min_slo(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


@dataclass
class _Alloc:
    gpu: TPCGPU
    dep: Optional[TPCDeployment]      # None: a new deployment on gpu
    rate: float
    k_min: int
    mem_add: float


@dataclass
class PlacementResult:
    gpus: List[TPCGPU]
    rejected: List[str]
    split: Dict[str, int]             # task -> number of deployments it spans
    share: bool


class TPCPlacer:
    """Worst-fit, TPC-aware placement. share=True is FMVisor, False is SP.

    proc_overhead_mb is charged per process a deployment runs (FMVisor's
    process mode: one backbone process plus one per task; SP: one), for the
    CUDA context each process holds.
    """

    def __init__(self, cost: TPCCostModel, devices: Dict[str, dict], share: bool,
                 proc_overhead_mb: float = 0.0, slo_aware: bool = True,
                 base_port: int = 8000, port_increment: int = 10):
        self.cost = cost
        self.share = share
        self.proc_overhead_mb = float(proc_overhead_mb)
        self.slo_aware = slo_aware
        self.base_port = base_port
        self.port_increment = port_increment
        self.gpus = [TPCGPU(name=n, ip=d["ip"], mem_mb=float(d["mem"]),
                            tpcs=int(d.get("tpcs", cost.total_tpcs)),
                            cuda=d.get("cuda", "cuda:0"), type=d.get("type", "TESLA T4"))
                     for n, d in devices.items()]
        self.rejected: List[str] = []
        self.split: Dict[str, int] = {}

    # -- memory ---------------------------------------------------------------

    def _task_mem(self, t: TaskReq) -> float:
        dec = self.cost.decoder_mem.get((t.base_task or t.name, t.backbone), 0.0)
        procs = 1 if self.share else 0          # SP's one process is the deployment's
        return dec + procs * self.proc_overhead_mb

    def _new_dep_mem(self, t: TaskReq) -> float:
        bb = self.cost.backbone_mem.get(t.backbone, 0.0) + self.cost.act_mem.get(t.backbone, 0.0)
        return bb + self.proc_overhead_mb + self._task_mem(t)

    # -- one endpoint ---------------------------------------------------------

    def _slo(self, t: TaskReq, dep: Optional[TPCDeployment]) -> Optional[float]:
        if not self.slo_aware:
            return None
        return _min_slo(t.slo_ms, dep.slo_ms if dep else None)

    def _headroom(self, t: TaskReq, gpu: TPCGPU, dep: Optional[TPCDeployment]) -> Tuple[float, int]:
        """(extra rate this endpoint can take, TPC budget it may grow to)."""
        mem_add = self._task_mem(t) if dep else self._new_dep_mem(t)
        if mem_add > gpu.free_mem + EPS:
            return 0.0, 0
        budget = gpu.free_tpcs + (dep.k_min if dep else 0)
        have = dep.rate if dep else 0.0
        return max(0.0, self.cost.max_rate(t.backbone, budget, self._slo(t, dep)) - have), budget

    def _alloc(self, t: TaskReq, gpu: TPCGPU, dep: Optional[TPCDeployment],
               rate: float) -> Optional[_Alloc]:
        total = rate + (dep.rate if dep else 0.0)
        k = self.cost.k_min(t.backbone, total, self._slo(t, dep))
        budget = gpu.free_tpcs + (dep.k_min if dep else 0)
        mem_add = self._task_mem(t) if dep else self._new_dep_mem(t)
        if k is None or k > budget or mem_add > gpu.free_mem + EPS:
            return None
        return _Alloc(gpu, dep, rate, k, mem_add)

    # -- one task -------------------------------------------------------------

    @staticmethod
    def _order(endpoints):
        return sorted(endpoints, key=lambda e: (-e[0].free_tpcs, -e[0].free_mem))

    def _plan_on(self, t: TaskReq, pool) -> Optional[List[_Alloc]]:
        # Whole task on one endpoint, in pool order.
        for gpu, dep in pool:
            a = self._alloc(t, gpu, dep, t.rate)
            if a:
                return [a]
        # Split across the pool, filling each endpoint in order.
        left, allocs = t.rate, []
        for gpu, dep in pool:
            if left <= EPS:
                break
            room, _ = self._headroom(t, gpu, dep)
            give = min(room, left)
            if give <= EPS:
                continue
            a = self._alloc(t, gpu, dep, give)
            if a is None:                      # rounding at the edge: back off
                a = self._alloc(t, gpu, dep, give * (1 - 1e-6))
            if a:
                allocs.append(a)
                left -= a.rate
        return allocs if left <= max(EPS, 1e-6 * t.rate) else None

    def place_task(self, t: TaskReq) -> bool:
        existing = []
        if self.share:
            existing = self._order([(g, g.dep_for(t.backbone)) for g in self.gpus
                                    if g.dep_for(t.backbone)])
        taken = {g.name for g, _ in existing}
        new = [(g, None) for g, _ in self._order([(g, None) for g in self.gpus
                                                   if g.name not in taken])]
        pool = list(existing)
        while True:
            plan = self._plan_on(t, pool)
            if plan:
                self._commit(t, plan)
                return True
            if not new:
                self.rejected.append(t.name)
                return False
            pool.append(new.pop(0))

    def _commit(self, t: TaskReq, plan: List[_Alloc]) -> None:
        for a in plan:
            dep = a.dep
            if dep is None:
                dep = TPCDeployment(backbone=t.backbone)
                a.gpu.deps.append(dep)
            dep.tasks[t.name] = dep.tasks.get(t.name, 0.0) + a.rate
            dep.slo_ms = _min_slo(dep.slo_ms, t.slo_ms)
            dep.k_min = a.k_min
            dep.mem_mb += a.mem_add
        self.split[t.name] = len(plan)

    # -- all tasks ------------------------------------------------------------

    def place(self, tasks: List[TaskReq]) -> PlacementResult:
        for t in tasks:
            self.place_task(t)
        self.finalize()
        return PlacementResult(self.gpus, list(self.rejected), dict(self.split), self.share)

    def finalize(self) -> None:
        """Ports, and TPC ranges on GPUs that hold more than one deployment."""
        for g in self.gpus:
            for i, d in enumerate(g.deps):
                d.port = self.base_port + i * self.port_increment
                d.tpc_partition = None
            if len(g.deps) < 2:
                continue
            # Leftover TPCs go by load: the share of the whole GPU each
            # deployment would keep busy at batch 1 (rate × T(all TPCs, 1)).
            loads = [d.rate * self.cost.batch_latency(d.backbone, g.tpcs, 1) / 1000.0
                     for d in g.deps]
            sizes = _split_tpcs([d.k_min for d in g.deps], g.tpcs, loads)
            start = 0
            for d, n in zip(g.deps, sizes):
                d.tpc_partition = list(range(start, start + n))
                start += n


def _split_tpcs(k_mins: List[int], total: int,
                weights: Optional[List[float]] = None) -> List[int]:
    """k_min each, plus the leftover TPCs in proportion to `weights` (the
    deployments' loads; k_min when omitted or all zero), largest remainder,
    so the sizes sum to total."""
    left = total - sum(k_mins)
    if left < 0:
        raise ValueError(f"k_min {k_mins} exceed {total} TPCs")
    if not weights or sum(weights) <= 0:
        weights = k_mins
    w = sum(weights)
    shares = [left * x / w for x in weights]
    sizes = [k + math.floor(s) for k, s in zip(k_mins, shares)]
    rest = total - sum(sizes)
    for i in sorted(range(len(k_mins)), key=lambda i: -(shares[i] - math.floor(shares[i])))[:rest]:
        sizes[i] += 1
    return sizes


# ── Report / CLI ─────────────────────────────────────────────────────────────

def report(res: PlacementResult, cost: TPCCostModel) -> str:
    lines = []
    name = "FMVisor (share)" if res.share else "SP (no share)"
    used = [g for g in res.gpus if g.deps]
    n_dep = sum(len(g.deps) for g in res.gpus)
    lines.append(f"== {name}: {n_dep} deployments on {len(used)}/{len(res.gpus)} GPUs, "
                 f"{len(res.rejected)} rejected, "
                 f"{sum(1 for n in res.split.values() if n > 1)} tasks split")
    for g in res.gpus:
        if not g.deps:
            lines.append(f"  {g.name:9s} (idle)")
            continue
        lines.append(f"  {g.name:9s} k_min {g.used_tpcs:2d}/{g.tpcs}  mem {g.used_mem:7.0f}/{g.mem_mb:.0f} MB")
        for d in g.deps:
            k = len(d.tpc_partition) if d.tpc_partition else g.tpcs
            cap = cost.max_rate(d.backbone, k, d.slo_ms) / cost.util_cap
            b, t = cost.steady_state(d.backbone, k, d.rate)
            busy = min(1.0, d.rate * t / (b * 1000.0))
            part = (f"TPC {d.tpc_partition[0]}-{d.tpc_partition[-1]}" if d.tpc_partition
                    else "all TPCs")
            # load: rate / peak capacity (what k_min bounds by util_cap).
            # busy: share of time the partition runs batches at the batch size
            # this rate settles at (near 1 is fine: batches grow under backlog).
            lines.append(f"      {d.backbone:13s} {len(d.tasks):2d} tasks {d.rate:7.2f} rps  "
                         f"k_min {d.k_min:2d}  {part:10s} "
                         f"load {d.rate / cap if cap else float('inf'):4.2f}  busy {busy:4.2f}  "
                         f"batch {b:4.1f}  batch lat {t:6.1f} ms  slo {d.slo_ms}")
    if res.rejected:
        lines.append(f"  rejected: {res.rejected}")
    return "\n".join(lines)


def tasks_from_scenario(scenario: Path, task_slo: Dict[str, float]) -> List[TaskReq]:
    """TaskReqs (highest rate first) from a generate.py scenario directory."""
    rps = json.loads((scenario / "task_rps.json").read_text())
    slots = json.loads((scenario / "fmaas_slots.json").read_text())
    seen, out = set(), []
    for s in slots:
        for t in s["tasks"]:
            if t["task"] in seen:
                continue
            seen.add(t["task"])
            out.append(TaskReq(name=t["task"], backbone=t["backbone"], rate=float(rps[t["task"]]),
                               slo_ms=task_slo.get(t["base_task"]), base_task=t["base_task"]))
    return sorted(out, key=lambda t: -t.rate)


def main() -> int:
    import sys
    serving = Path(__file__).resolve().parents[2]
    if str(serving) not in sys.path:
        sys.path.insert(0, str(serving))
    from experiments.end_to_end_realworld_mix import user_config as uc

    ap = argparse.ArgumentParser(description="TPC-aware placement report")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--profile", default=str(DEFAULT_PROFILE))
    ap.add_argument("--policy", choices=["fmvisor", "sp", "both"], default="both")
    ap.add_argument("--no-slo", action="store_true", help="ignore latency targets")
    ap.add_argument("--proc-overhead-mb", type=float, default=0.0)
    ap.add_argument("--util-cap", type=float, default=0.8)
    args = ap.parse_args()

    cost = TPCCostModel.from_csv(args.profile, util_cap=args.util_cap,
                                 max_batch_size=int(uc.experiment.get("max_batch_size", 32)))
    slo = {n: float(v["latency"]) for n, v in uc.tasks.items() if "latency" in v}
    tasks = tasks_from_scenario(Path(args.scenario), slo)
    for share in ([True, False] if args.policy == "both" else [args.policy == "fmvisor"]):
        placer = TPCPlacer(cost, uc.devices, share=share,
                           proc_overhead_mb=args.proc_overhead_mb, slo_aware=not args.no_slo)
        print(report(placer.place(tasks), cost))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
