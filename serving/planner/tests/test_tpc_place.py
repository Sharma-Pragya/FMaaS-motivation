"""Tests for planner/schedulers/tpc_place.py.  Run from serving/:
    python -m pytest planner/tests/test_tpc_place.py -q
"""
import math
from pathlib import Path

import pytest

from planner.schedulers.tpc_place import (
    DEFAULT_PROFILE, TaskReq, TPCCostModel, TPCPlacer, _split_tpcs,
)

KS = [20, 14, 10, 8, 6, 4, 2, 1]
BS = [1, 4, 8, 16, 32]


def _rows(backbone, fixed_ms, per_sample_ms, mem=100.0):
    """Synthetic profile: T(k, b) = fixed + b * per_sample * 20 / k."""
    return [{
        "backbone": backbone, "task_name": f"t_{backbone}", "tpc_count": k,
        "inference_batch_size": b, "avg_latency_ms": fixed_ms + b * per_sample_ms * 20 / k,
        "backbone_load_mem_mb": mem, "decoder_load_mem_mb": 1.0, "peak_gpu_mem_mb": mem,
    } for k in KS for b in BS]


def _cost(**kw):
    rows = _rows("small", 5.0, 0.5) + _rows("big", 10.0, 10.0, mem=1000.0)
    return TPCCostModel(rows, **kw)


def _devices(n, mem=15360):
    return {f"g{i}": {"ip": f"10.0.0.{i}", "mem": mem, "tpcs": 20} for i in range(1, n + 1)}


# ── cost model ───────────────────────────────────────────────────────────────

def test_latency_exact_on_grid_and_between():
    c = _cost()
    for k in KS:
        for b in BS:
            assert c.batch_latency("big", k, b) == pytest.approx(10 + b * 10 * 20 / k)
    # Between grid points: inside the bracket, monotone in k and b.
    t3 = c.batch_latency("big", 3, 1)
    assert c.batch_latency("big", 4, 1) < t3 < c.batch_latency("big", 2, 1)
    assert c.batch_latency("big", 20, 4) < c.batch_latency("big", 20, 6) < c.batch_latency("big", 20, 8)


def test_capacity_respects_slo():
    c = _cost()
    no_slo = c.capacity("big", 20)
    # T(20, b) = 10 + 10b <= 50 allows b <= 4.
    assert c.capacity("big", 20, slo_ms=50) == pytest.approx(4 * 1000 / 50)
    assert no_slo > c.capacity("big", 20, slo_ms=50)
    # On 1 TPC even b=1 takes 210 ms: no capacity under a 100 ms target.
    assert c.capacity("big", 1, slo_ms=100) == 0.0


def test_k_min_monotone_and_none_when_too_big():
    c = _cost()
    ks = [c.k_min("big", r, 100) for r in (1, 5, 10, 20, 40)]
    assert all(a <= b for a, b in zip(ks, ks[1:]))
    assert c.k_min("big", 1e6, 100) is None
    k = c.k_min("big", 20, 100)
    assert 20 <= c.max_rate("big", k, 100) and 20 > c.max_rate("big", k - 1, 100)


def test_split_tpcs_sums_and_keeps_k_min():
    for kmins in ([1, 1], [3, 7, 2], [20], [1, 1, 1, 1, 1, 1, 1]):
        s = _split_tpcs(kmins, 20)
        assert sum(s) == 20 and all(a >= b for a, b in zip(s, kmins))
    with pytest.raises(ValueError):
        _split_tpcs([15, 6], 20)


def test_split_tpcs_leftover_follows_load():
    # Same k_min, 2:1 load -> the 18 leftover TPCs split 12:6.
    assert _split_tpcs([1, 1], 20, [0.6, 0.3]) == [13, 7]
    # A loaded small deployment outgrows an idle large one's leftover share.
    s = _split_tpcs([1, 10], 20, [0.5, 0.01])
    assert s[0] > 1 + 9 * 0.5 and sum(s) == 20 and s[1] >= 10
    # No load information -> falls back to k_min.
    assert _split_tpcs([2, 6], 20, [0, 0]) == _split_tpcs([2, 6], 20)


# ── placement ────────────────────────────────────────────────────────────────

def test_fmvisor_shares_one_backbone_and_spreads_backbones():
    c = _cost()
    p = TPCPlacer(c, _devices(3), share=True)
    res = p.place([TaskReq("a", "big", 5, 100), TaskReq("b", "small", 5, 100),
                   TaskReq("c", "big", 3, 100)])
    deps = [(g.name, d.backbone, sorted(d.tasks)) for g in res.gpus for d in g.deps]
    assert ("g1", "big", ["a", "c"]) in deps           # c reuses a's backbone
    assert ("g2", "small", ["b"]) in deps              # worst-fit: empty GPU first
    assert not res.rejected
    assert all(d.tpc_partition is None for g in res.gpus for d in g.deps)


def test_fmvisor_colocates_only_when_gpus_run_out_and_partitions():
    c = _cost()
    p = TPCPlacer(c, _devices(1), share=True)
    res = p.place([TaskReq("a", "big", 5, 100), TaskReq("b", "small", 5, 100)])
    g = res.gpus[0]
    assert [d.backbone for d in g.deps] == ["big", "small"]
    parts = [d.tpc_partition for d in g.deps]
    assert sum(len(x) for x in parts) == 20
    assert set(parts[0]).isdisjoint(parts[1])
    assert all(len(x) >= d.k_min for x, d in zip(parts, g.deps))


def _cost3():
    return TPCCostModel(_rows("small", 5.0, 0.5) + _rows("big", 10.0, 10.0, mem=1000.0)
                        + _rows("mid", 5.0, 2.0))


def test_growth_blocked_by_neighbour_is_rejected_on_one_gpu():
    c = _cost3()
    p = TPCPlacer(c, _devices(1), share=True)
    p.place_task(TaskReq("a", "big", 10, 100))        # k_min 3
    p.place_task(TaskReq("s", "small", 800, 100))     # k_min 12, same GPU: 15/20
    assert p.gpus[0].used_tpcs == 15
    # big 10 -> 35 rps needs k_min 10: 10 + 12 > 20, so it cannot grow here.
    assert not p.place_task(TaskReq("b", "big", 25, 100))
    g = p.gpus[0]
    assert g.used_tpcs == 15 and g.dep_for("big").tasks == {"a": 10}


def test_growth_blocked_by_neighbour_goes_to_new_replica():
    c = _cost3()
    p = TPCPlacer(c, _devices(2), share=True)
    p.place_task(TaskReq("a", "big", 10, 100))        # g1, k_min 3
    p.place_task(TaskReq("m", "mid", 80, 100))        # g2 (empty first), k_min 5
    p.place_task(TaskReq("s", "small", 800, 100))     # g1 has more free: 3 + 12
    g1, g2 = p.gpus
    assert g1.dep_for("small") and g1.used_tpcs == 15
    assert p.place_task(TaskReq("b", "big", 25, 100))
    # b would push g1's big to k_min 10 (> the 8 its neighbour leaves), so it
    # becomes a new big replica on g2, whole; g1 is untouched.
    assert g1.dep_for("big").tasks == {"a": 10} and g1.used_tpcs == 15
    assert g2.dep_for("big").tasks == {"b": 25}
    assert p.split["b"] == 1
    assert all(g.used_tpcs <= g.tpcs for g in p.gpus)


def test_sp_never_shares_and_splits_big_tasks():
    c = _cost()
    p = TPCPlacer(c, _devices(3), share=False)
    cap = c.max_rate("big", 20, 100)
    res = p.place([TaskReq("a", "big", 1.5 * cap, 100), TaskReq("b", "big", 1.0, 100),
                   TaskReq("c", "big", 1.0, 100)])
    for g in res.gpus:
        for d in g.deps:
            assert len(d.tasks) == 1
    assert res.split["a"] == 2
    gpus_a = [g.name for g in res.gpus for d in g.deps if "a" in d.tasks]
    assert len(set(gpus_a)) == 2
    assert sum(d.tasks["a"] for g in res.gpus for d in g.deps if "a" in d.tasks) == pytest.approx(1.5 * cap)


def test_rejects_when_cluster_full():
    c = _cost()
    p = TPCPlacer(c, _devices(1), share=False)
    cap = c.max_rate("big", 20, 100)
    res = p.place([TaskReq("a", "big", 0.9 * cap, 100), TaskReq("b", "big", 0.9 * cap, 100)])
    assert res.rejected == ["b"]
    assert res.gpus[0].used_tpcs <= 20


def test_memory_limits_placement():
    c = _cost()
    p = TPCPlacer(c, _devices(1, mem=1500), share=False, proc_overhead_mb=100)
    res = p.place([TaskReq("a", "big", 0.1, 100), TaskReq("b", "big", 0.1, 100)])
    assert res.rejected == ["b"]        # 2 x (1000 + 100 + 1) > 1500


# ── real profile ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not Path(DEFAULT_PROFILE).is_file(), reason="sweep CSV not present")
def test_real_profile_loads_and_matches_csv():
    import csv
    c = TPCCostModel.from_csv()
    assert len(c.backbones()) == 13
    with open(DEFAULT_PROFILE, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows[::37]:
        bb, k, b = r["backbone"], int(r["tpc_count"]), int(r["inference_batch_size"])
        same = [float(x["avg_latency_ms"]) for x in rows if x["backbone"] == bb
                and int(x["tpc_count"]) == k and int(x["inference_batch_size"]) == b]
        assert c.batch_latency(bb, k, b) == pytest.approx(max(same))
