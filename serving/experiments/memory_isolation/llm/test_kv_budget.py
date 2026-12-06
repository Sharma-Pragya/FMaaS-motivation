#!/usr/bin/env python3
"""test_kv_budget.py — checks of the per-app KV budgets in device/llm_loop.py
against a fake engine (no GPU, no vLLM), and of the KV stats array in
device/memstats.py.

    python experiments/memory_isolation/llm/test_kv_budget.py      (from serving/)
    pytest experiments/memory_isolation/llm/test_kv_budget.py

What it checks:
  - no budgets (kv_allow None, every experiment before this one): admission
    is unchanged: the engine is topped up to max_running + queue_k, FIFO;
  - with budgets: an app never reserves more than its allowance, a flood
    from one app does not keep the other's requests out, a reservation is
    freed when its request finishes or is aborted, a request larger than its
    app's whole allowance fails (kv_too_large), an app without a budget is
    not limited; with FIFO, VTC and token STFQ;
  - memstats.write_kv / read_kv_* round trip.
"""
from __future__ import annotations

import multiprocessing as mp
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

SERVING_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SERVING_DIR))

from device import memstats                                        # noqa: E402
from device.llm_loop import LLMStepLoop                            # noqa: E402
from device.scheduler import (FifoPolicy, RequestEnvelope, TenantQueues,  # noqa: E402
                              TokenSTFQPolicy, VTCPolicy)

PER_TOKEN, BLOCK, MAX_NEW = 1000, 16, 100      # fake engine: 1000 B of KV per token


class FakeRuntime:
    """The VLLMRuntime surface llm_loop.py uses. Each step every request gets
    one token (but those in `paused`, as vLLM's preempted ones); it finishes
    at its output length."""
    kv_layout = (PER_TOKEN, BLOCK)
    max_new_tokens = MAX_NEW

    def __init__(self):
        self.reqs: dict = {}
        self.paused: set = set()

    def llm_add(self, rid, ids, task, max_new_tokens=None):
        self.reqs[rid] = {"n": 0, "out": min(max_new_tokens or MAX_NEW, MAX_NEW)}

    def llm_num_unfinished(self) -> int:
        return len(self.reqs)

    def llm_step(self) -> list:
        outs = []
        for rid, r in list(self.reqs.items()):
            if rid in self.paused:
                continue
            r["n"] += 1
            done = r["n"] >= r["out"]
            outs.append(SimpleNamespace(request_id=rid, finished=done,
                                        outputs=[SimpleNamespace(token_ids=list(range(r["n"])))]))
            if done:
                del self.reqs[rid]
        return outs

    def llm_abort(self, rids) -> None:
        for rid in rids:
            self.reqs.pop(rid, None)

    def llm_kv_held_tokens(self):
        return None, ""


def need(n_prompt: int, n_out: int = MAX_NEW) -> int:
    tokens = n_prompt + min(n_out, MAX_NEW)
    return -(-tokens // BLOCK) * BLOCK * PER_TOKEN


def make_loop(policy=None, kv_allow=None, max_running=64, queue_k=1):
    rt = FakeRuntime()
    queues = TenantQueues()
    done, errors = [], []
    loop = LLMStepLoop(rt, policy or FifoPolicy(), queues, max_running, queue_k,
                       prompt_of=lambda env: [1] * env.n_prompt,
                       on_done=lambda env, ids, a, e: done.append(env),
                       on_error=lambda envs, why: errors.extend((e, why) for e in envs),
                       kv_allow=kv_allow)
    return loop, rt, queues, done, errors


_ids = iter(range(10 ** 9))


def push(queues, policy, task, n_prompt=100, n_out=None, t=None):
    env = RequestEnvelope(req_id=next(_ids), task=task, x=None, mask=None, question=None,
                          enqueued_at=time.time() if t is None else t, future=None)
    env.n_prompt = n_prompt
    env.max_new_tokens = n_out
    queues.push(env)
    return env


def in_engine(loop, task) -> int:
    return sum(1 for e in loop._running.values() if e[0].task == task)


def check_within(loop, kv_allow) -> None:
    for task, allow in kv_allow.items():
        assert loop.kv_reserved.get(task, 0) <= allow, (task, loop.kv_reserved, allow)
    # reserved == the sum over the task's requests in the engine
    for task in {e[0].task for e in loop._running.values()} | set(loop.kv_reserved):
        want = sum(b for rid, (t, b) in loop._kv_of.items() if t == task)
        assert loop.kv_reserved.get(task, 0) == want


# ---------------------------------------------------------------------------

def test_no_budgets_unchanged():
    """kv_allow None: top up to max_running + queue_k, oldest first."""
    loop, rt, q, *_ = make_loop(max_running=8, queue_k=2)
    t0 = 1000.0
    envs = [push(q, loop.policy, "B", t=t0 + k) for k in range(20)]
    envs += [push(q, loop.policy, "A", t=t0 + 0.5)]
    loop.admit()
    assert rt.llm_num_unfinished() == 10
    admitted = [e[0] for e in loop._running.values()]
    want = sorted(envs, key=lambda e: e.enqueued_at)[:10]
    assert admitted == want
    assert not loop._kv_of and not loop.kv_reserved and not loop.kv_stats


def test_flood_does_not_block_other_app():
    allow = {"A": 3 * need(100), "B": 3 * need(100)}
    loop, rt, q, done, errors = make_loop(kv_allow=allow)
    for k in range(50):                      # B floods first
        push(q, loop.policy, "B", t=k)
    for k in range(2):
        push(q, loop.policy, "A", t=100 + k)
    loop.admit()
    assert in_engine(loop, "B") == 3          # B stops at its allowance
    assert in_engine(loop, "A") == 2          # A's requests go in behind the flood
    check_within(loop, allow)
    assert not errors


def test_release_on_finish_and_never_over():
    allow = {"A": 2 * need(100), "B": 4 * need(100)}
    loop, rt, q, done, errors = make_loop(kv_allow=allow)
    for k in range(30):
        push(q, loop.policy, "B", t=k)
        push(q, loop.policy, "A", t=k + 0.5)
    for _ in range(5000):
        if not loop.run_once():
            break
        check_within(loop, allow)
        assert in_engine(loop, "A") <= 2 and in_engine(loop, "B") <= 4
    assert len(done) == 60 and not errors
    assert not loop.kv_reserved and not loop._kv_of


def test_short_requests_reserve_less():
    """A request reserves its own size: with short ones, more fit."""
    allow = {"A": 4 * need(100)}
    loop, rt, q, *_ = make_loop(kv_allow=allow)
    for k in range(20):
        push(q, loop.policy, "A", n_prompt=10, n_out=6, t=k)     # 16 tokens = 1 block
    loop.admit()
    assert in_engine(loop, "A") == min(20, allow["A"] // need(10, 6))
    check_within(loop, allow)


def test_too_large_fails():
    allow = {"A": need(100)}
    loop, rt, q, done, errors = make_loop(kv_allow=allow)
    big = push(q, loop.policy, "A", n_prompt=500, t=0)
    ok = push(q, loop.policy, "A", n_prompt=100, t=1)
    loop.admit()
    assert [e for e, _ in errors] == [big] and errors[0][1].startswith("kv_too_large")
    assert [e[0] for e in loop._running.values()] == [ok]


def test_abort_releases():
    allow = {"A": 3 * need(100), "B": 3 * need(100)}
    loop, rt, q, *_ = make_loop(kv_allow=allow)
    for k in range(3):
        push(q, loop.policy, "A", t=k)
        push(q, loop.policy, "B", t=k + 0.5)
    loop.admit()
    assert loop.kv_reserved["A"] == 3 * need(100)
    envs = loop.abort_where(lambda env: env.task == "A")
    assert len(envs) == 3 and "A" not in loop.kv_reserved
    assert loop.kv_reserved["B"] == 3 * need(100)
    loop.fail_all("stop")
    assert not loop.kv_reserved and not loop._kv_of


def test_app_without_budget_not_limited():
    allow = {"A": need(100)}
    loop, rt, q, *_ = make_loop(kv_allow=allow, max_running=16, queue_k=0)
    for k in range(10):
        push(q, loop.policy, "B", t=k)
    push(q, loop.policy, "A", t=0.5)
    push(q, loop.policy, "A", t=0.6)
    loop.admit()
    assert in_engine(loop, "B") == 10 and in_engine(loop, "A") == 1


def test_policies_random():
    """Random arrivals and sizes, FIFO / VTC / token STFQ: budgets always hold
    and every request finishes."""
    for make_policy in (FifoPolicy, VTCPolicy, TokenSTFQPolicy):
        rng = random.Random(1)
        allow = {"A": 5 * need(100), "B": 5 * need(100)}
        loop, rt, q, done, errors = make_loop(make_policy(), kv_allow=allow)
        sent = 0
        for step in range(3000):
            if sent < 400 and rng.random() < 0.5:
                task = "B" if rng.random() < 0.8 else "A"
                push(q, loop.policy, task, n_prompt=rng.randint(1, 300),
                     n_out=rng.randint(1, MAX_NEW), t=step)
                sent += 1
            loop.run_once()
            check_within(loop, allow)
        while loop.run_once():
            check_within(loop, allow)
        assert len(done) + len(errors) == sent, (make_policy.__name__, len(done), len(errors))
        assert all(why.startswith("kv_too_large") for _, why in errors)
        assert not loop.kv_reserved


def test_snapshot():
    allow = {"A": 2 * need(100), "B": 2 * need(100)}
    loop, rt, q, *_ = make_loop(kv_allow=allow)
    assert loop.kv_stats                     # on with budgets
    for k in range(4):
        push(q, loop.policy, "A", t=k)
        push(q, loop.policy, "B", t=k + 0.5)
    for _ in range(3):
        loop.run_once()
    loop._kv_snap_t = 0.0
    loop.maybe_snapshot()
    s = loop.kv_snapshot
    assert loop.kv_source == "estimate"
    assert s["A"]["n"] == 2 and s["A"]["queued_n"] == 2
    assert abs(s["A"]["reserved_mb"] - 2 * need(100) / 2**20) < 1e-9
    held_tokens = 100 + 3                    # prompt + 3 tokens, one block (16) rounding
    want = 2 * (-(-held_tokens // BLOCK) * BLOCK * PER_TOKEN) / 2**20
    assert abs(s["A"]["held_mb"] - want) < 1e-9
    # A request vLLM stops running (preempted) holds no KV after two steps.
    a_rid = next(rid for rid, e in loop._running.items() if e[0].task == "A")
    rt.paused.add(a_rid)
    for _ in range(2):
        loop.run_once()
    loop._kv_snap_t = 0.0
    loop.maybe_snapshot()
    s = loop.kv_snapshot
    assert s["A"]["n"] == 2                  # still in the engine
    held_tokens = 100 + 5
    want = (-(-held_tokens // BLOCK) * BLOCK * PER_TOKEN) / 2**20
    assert abs(s["A"]["held_mb"] - want) < 1e-9, (s["A"], want)


def test_no_stats_no_tracking():
    """Without budgets and before anyone asks for stats: nothing tracked."""
    loop, rt, q, *_ = make_loop()
    for k in range(4):
        push(q, loop.policy, "A", t=k)
    for _ in range(3):
        loop.run_once()
    assert not loop._tok_step and loop._out_steps == 0 and not loop.kv_snapshot


def test_memstats_kv_roundtrip():
    arr = memstats.new_kv_array(mp.get_context("spawn"), 3)
    memstats.write_kv(arr, {"weights_mb": 6000.0, "kv_pool_mb": 20000.0, "kv_bytes_per_token": 36864,
                            "kv_block": 16, "kv_source": "v1"},
                      {0: {"kv_allow_mb": 10000.0, "kv_reserved_mb": 1.5, "kv_held_mb": 1.0,
                           "kv_n": 2, "kv_queued_n": 7},
                       2: {"kv_allow_mb": None}})
    h = memstats.read_kv_head(arr)
    assert h["weights_mb"] == 6000.0 and h["kv_source"] == "v1" and h["age_s"] is not None
    l0, l1, l2 = (memstats.read_kv_lane(arr, i) for i in range(3))
    assert l0 == {"kv_allow_mb": 10000.0, "kv_reserved_mb": 1.5, "kv_held_mb": 1.0,
                  "kv_n": 2.0, "kv_queued_n": 7.0}
    assert l1["kv_allow_mb"] == 0.0 and l2["kv_allow_mb"] is None


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
