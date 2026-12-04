import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class RequestEnvelope:
    req_id: int
    task: str
    x: Any
    mask: Any
    question: Any
    enqueued_at: float
    future: Any
    virtual_start: float = 0.0


def _request_shape(request: RequestEnvelope):
    """Return a comparable shape key for batch compatibility checks.

    LLM requests carry prompt text (question) and have x=None.
    Treat those as shape-compatible with each other by using None as key.
    """
    return None if request.x is None else request.x.shape


def _same_batch_shape(a: RequestEnvelope, b: RequestEnvelope) -> bool:
    return _request_shape(a) == _request_shape(b)


class FifoPolicy:
    """Simple cross-task FIFO baseline."""

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        picked: list[RequestEnvelope] = []
        while len(picked) < max_batch_size:
            next_item = None
            next_task = None
            for task, queue in queues.items():
                if not queue:
                    continue
                candidate = queue[0]
                # Keep batch homogeneous by input shape; for LLM requests x=None,
                # and None is considered compatible with None.
                if picked and not _same_batch_shape(candidate, picked[0]):
                    continue
                if next_item is None or candidate.enqueued_at < next_item.enqueued_at:
                    next_item = candidate
                    next_task = task
            if next_item is None or next_task is None:
                break
            picked.append(queues[next_task].popleft())
        return picked


class RoundRobinPolicy:
    """Fair cross-task scheduling via round-robin over task queues.

    Rotates through tasks in a fixed order, taking at most one request per
    task per round. Each task gets an equal number of batch slots regardless
    of its queue depth, so a high-RPS aggressor cannot starve a low-RPS
    victim.

    Shape constraint: once the first request in a batch fixes the shape,
    tasks whose head request has a different shape are skipped for this batch
    (same rule as FifoPolicy).
    """

    def __init__(self):
        # Tracks which task to start from in the next select() call so that
        # no task always gets priority at the start of a new batch.
        self._last_task_index: int = 0

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        task_names = [t for t in queues if queues[t]]   # only non-empty queues
        if not task_names:
            return []

        # Rotate starting task so no single task always leads the batch.
        start = self._last_task_index % len(task_names)
        ordered = task_names[start:] + task_names[:start]

        picked: list[RequestEnvelope] = []
        # Keep cycling through tasks until the batch is full or all queues
        # are exhausted / shape-incompatible.
        made_progress = True
        while len(picked) < max_batch_size and made_progress:
            made_progress = False
            for task in ordered:
                if len(picked) >= max_batch_size:
                    break
                queue = queues[task]
                if not queue:
                    continue
                candidate = queue[0]
                if picked and not _same_batch_shape(candidate, picked[0]):
                    continue
                picked.append(queue.popleft())
                made_progress = True

        if task_names:
            self._last_task_index = (start + 1) % len(task_names)

        return picked


class WFQPolicy:
    """Weighted Fair Queuing across task queues.

    Each task is assigned a weight (default 1.0 for all tasks).  The scheduler
    maintains a virtual finish time (VFT) per task and always picks the request
    from the task with the smallest VFT.  After picking a request its VFT is
    advanced by 1/weight, so high-weight tasks get proportionally more slots.

    Effect on noisy-neighbor:
      - All tasks equal weight (default): each task gets slots proportional to
        its queue depth but victim wait is bounded to O(1/weight) aggressor
        batches regardless of aggressor RPS.
      - With explicit weights = target RPS ratios: aggressor gets more slots
        but victim wait is still bounded, maximising GPU utilisation.
    """

    def __init__(self, weights: Dict[str, float] | None = None):
        # weights: {task: weight}  — missing tasks default to 1.0
        self._weights: Dict[str, float] = weights or {}
        # virtual finish time per task — starts at 0, advances per request served
        self._vft: Dict[str, float] = {}

    def set_weight(self, task: str, weight: float) -> None:
        self._weights[task] = max(weight, 1e-6)

    def _weight(self, task: str) -> float:
        return self._weights.get(task, 1.0)

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        picked: list[RequestEnvelope] = []

        while len(picked) < max_batch_size:
            best_task = None
            best_vft  = None

            for task, queue in queues.items():
                if not queue:
                    continue
                candidate = queue[0]
                if picked and not _same_batch_shape(candidate, picked[0]):
                    continue
                vft = self._vft.get(task, 0.0)
                if best_task is None or vft < best_vft:
                    best_task = task
                    best_vft  = vft

            if best_task is None:
                break

            req = queues[best_task].popleft()
            picked.append(req)
            # Advance VFT by 1/weight.
            # weight = 1/rps so high-RPS tasks get weight=small → VFT advances
            # fast → they get fewer slots per unit time, preserving fairness.
            # Low-RPS victim has high weight → VFT advances slowly → stays
            # near front of queue and is served promptly.
            self._vft[best_task] = best_vft + 1.0 / self._weight(best_task)

        return picked


class STFQPolicy:
    """Start-time Fair Queuing (STFQ) across task queues.

    Each request gets a virtual start time S_i and finish time F_i:
        S_i = max(V, F_i_prev)   where V is the virtual clock
        F_i = S_i + 1/w_i        (weight-based increment, no size estimate)

    Dispatch: always pick the request with the smallest S_i.
    Virtual clock V advances to S_i of the just-dispatched request.

    Weights = 1/rps of each task (same convention as WFQPolicy). Low-RPS
    victim gets high weight → 1/w is small → F advances slowly → task stays
    near front of virtual timeline → served promptly even under aggressor load.
    High-RPS aggressor gets low weight → F advances quickly → served less
    often per unit virtual time, proportional to its share.

    Idle flow reset: if a task had no pending requests, F_i_prev is stale.
    On its next arrival, S_i = max(V, F_i_prev) naturally resets to V
    (current virtual time) if F_i_prev < V, preventing backlog priority.
    """

    def __init__(self, weights: Dict[str, float] | None = None):
        self._weights: Dict[str, float] = weights or {}
        # Virtual finish time of the last request served/assigned per task
        self._vft: Dict[str, float] = {}
        # System virtual clock — updated to S_i of each dispatched request
        self._v: float = 0.0
        # S_i of the last dispatched request per task — used for post-execution correction
        self._last_dispatch_s: Dict[str, float] = {}

    def assign_start_time(self, request: RequestEnvelope) -> None:
        """Assign virtual_start eagerly at enqueue time and advance _vft speculatively."""
        s = max(self._v, self._vft.get(request.task, 0.0))
        request.virtual_start = s
        self._vft[request.task] = s + 1.0 / self._weight(request.task)

    def set_weight(self, task: str, weight: float) -> None:
        self._weights[task] = max(weight, 1e-6)

    def _weight(self, task: str) -> float:
        return self._weights.get(task, 1.0)

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        picked: list[RequestEnvelope] = []

        # Clear per-batch tracking at the start of each select() call
        self._last_dispatch_s = {}

        while len(picked) < max_batch_size:
            best_task = None
            best_s = None

            for task, queue in queues.items():
                if not queue:
                    continue
                candidate = queue[0]
                if picked and not _same_batch_shape(candidate, picked[0]):
                    continue
                # S_i was frozen at enqueue time — just read it
                s = candidate.virtual_start
                if best_task is None or s < best_s:
                    best_task = task
                    best_s = s

            if best_task is None:
                break

            req = queues[best_task].popleft()
            picked.append(req)

            # Store LAST S_i per task — the tail of the dispatched chain for
            # this task. Queued requests re-chain off this in update_after_execution,
            # preserving each task's virtual timeline correctly.
            # (Alternative: store FIRST S_i only — uncomment below and comment above)
            # if best_task not in self._last_dispatch_s:
            #     self._last_dispatch_s[best_task] = best_s
            self._last_dispatch_s[best_task] = best_s

            # _v advances to the largest S_i picked — represents how far through
            # the virtual timeline this batch has consumed.
            self._v = best_s

        return picked

    def update_after_execution(
        self,
        tasks: list[str],
        actual_duration_s: float,
        queues: dict,
    ) -> None:
        """Correct VFT and re-chain queued requests for tasks that just ran.

        Only tasks present in the batch need correction — other task queues
        were not affected by this batch's speculative VFT assignments.

        For each affected task:
          1. Recompute real finish time: F = S_dispatched + actual_duration / w
          2. Re-chain all still-queued requests using STFQ formula:
               S_i = max(V, F_{i-1})
               F_i = S_i + 1/w
          3. Update _vft[task] to F of the last queued request (for next arrival)
        """
        for task in set(tasks):
            s_dispatched = self._last_dispatch_s.get(task)
            if s_dispatched is None:
                continue
            w = self._weight(task)
            # Corrected finish time of the dispatched request
            corrected_f = s_dispatched + actual_duration_s / w
            # Re-chain remaining queued requests for this task
            running_f = corrected_f
            for req in list(queues.get(task, [])):
                s_i = max(self._v, running_f)
                req.virtual_start = s_i
                running_f = s_i + 1.0 / w
            # Update _vft so next arrival chains off the corrected end
            self._vft[task] = running_f


class TokenBucketPolicy:
    """Credit-based fair scheduling across task queues.

    Each task accrues credits at its registered credit rate over wall time.
    The scheduler always picks from the task with the most accumulated credit,
    so a victim at 10 rps is always served before an aggressor at 100 rps when
    both have queued requests — regardless of queue depths.

    This works even when max_batch_wait_ms=1 because credit is tracked ACROSS
    batches, not just within a single batch window.  The aggressor burns its
    credit fast; the victim's credit accumulates until it arrives.

    Usage:
        policy = TokenBucketPolicy()
        # credit_rate = 1/rps so low-RPS tenants accrue more credit
        policy.set_rate("ecgclass",     1.0 / 10.0)    # victim @ 10 rps
        policy.set_rate("gestureclass", 1.0 / 100.0)   # aggressor @ 100 rps
    """

    def __init__(self):
        self._rates:   Dict[str, float] = {}   # task -> registered rps
        self._credits: Dict[str, float] = {}   # task -> accumulated credit
        self._last_update: float = time.monotonic()

    def set_rate(self, task: str, credit_rate: float) -> None:
        self._rates[task]   = max(credit_rate, 1e-6)
        self._credits.setdefault(task, 0.0)

    def _accrue(self) -> None:
        now = time.monotonic()
        dt  = now - self._last_update
        self._last_update = now
        for task, rate in self._rates.items():
            self._credits[task] = self._credits.get(task, 0.0) + rate * dt

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        self._accrue()
        picked: list[RequestEnvelope] = []

        while len(picked) < max_batch_size:
            best_task   = None
            best_credit = None

            for task, queue in queues.items():
                if not queue:
                    continue
                candidate = queue[0]
                if picked and not _same_batch_shape(candidate, picked[0]):
                    continue
                # Unknown tasks (not registered) get credit=0 — treated fairly
                credit = self._credits.get(task, 0.0)
                if best_task is None or credit > best_credit:
                    best_task   = task
                    best_credit = credit

            if best_task is None:
                break

            req = queues[best_task].popleft()
            picked.append(req)
            # Deduct one credit per slot consumed
            self._credits[best_task] = self._credits.get(best_task, 0.0) - 1.0

        return picked


class SABAPolicy:
    """SLO-Aware Batch slot Allocator (SABA).

    Allocates batch slots in proportion to each task's registered arrival rate,
    guaranteeing the victim gets exactly enough slots to drain its queue at
    steady state while giving surplus capacity to the aggressor.

    Per-batch allocation:
      need[t] = round(rps[t] * estimated_batch_duration_s), capped at queue depth
      If sum(need) <= B: allocate need[t] each, fill spare from deepest queue
      If sum(need) >  B: scale down proportionally (each task gets >= 1 slot)

    Batch duration is tracked via an exponential moving average updated after
    every executed batch by calling update_batch_duration(seconds).

    Why this is FM-specific:
      The batch is the atomic unit of GPU execution — you cannot preempt
      mid-batch. SABA decides the entire batch composition upfront based on
      throughput targets rather than scheduling requests one-at-a-time (WFQ)
      or alternating tasks blindly (RR).
    """

    def __init__(self, rates: Dict[str, float], initial_batch_duration_s: float = 0.035):
        # rates: {task: rps} — registered arrival rates
        self._rates: Dict[str, float] = dict(rates)
        self._batch_duration_s: float = initial_batch_duration_s

    def update_batch_duration(self, duration_s: float) -> None:
        """EMA update called after each executed batch."""
        self._batch_duration_s = 0.8 * self._batch_duration_s + 0.2 * duration_s

    def set_rate(self, task: str, rps: float) -> None:
        self._rates[task] = max(rps, 1e-6)

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        B = max_batch_size

        # Determine reference shape from first available request
        ref_shape = None
        eligible: dict[str, deque] = {}
        for task, queue in queues.items():
            if not queue:
                continue
            if ref_shape is None:
                ref_shape = _request_shape(queue[0])
            if _request_shape(queue[0]) == ref_shape:
                eligible[task] = queue

        if not eligible:
            return []

        # Step 1: compute how many slots each task needs this batch
        need: dict[str, int] = {}
        for task, queue in eligible.items():
            rps = self._rates.get(task, 1.0)
            raw = rps * self._batch_duration_s
            need[task] = min(max(1, round(raw)), len(queue))

        total_need = sum(need.values())

        # Step 2: scale down proportionally if over budget
        if total_need <= B:
            alloc = dict(need)
            spare = B - total_need
        else:
            # Scale proportionally, guarantee at least 1 slot per task
            alloc = {}
            for task, n in need.items():
                alloc[task] = max(1, int(n * B / total_need))
            # Re-check after rounding — trim from largest if still over budget
            while sum(alloc.values()) > B:
                heaviest = max(alloc, key=lambda t: alloc[t])
                if alloc[heaviest] <= 1:
                    break
                alloc[heaviest] -= 1
            # Guarantee each protectable task's throughput covers its arrival
            # rate.  A task is "protectable" if its steady-state need fits within
            # B slots (rps * batch_duration_s <= B) — i.e. it is a low-rate
            # tenant that proportional scaling may have under-served.  High-rate
            # tasks whose need already exceeds B are inherently limited and are
            # not candidates for this correction.
            for task in list(alloc.keys()):
                rps = self._rates.get(task, 1.0)
                steady_need = rps * self._batch_duration_s
                if steady_need > B:
                    continue  # cannot fully serve this task in one batch anyway
                if alloc[task] / self._batch_duration_s < rps:
                    donor = max(
                        (t for t in alloc if t != task and alloc[t] > 1
                         and self._rates.get(t, 1.0) * self._batch_duration_s > B),
                        key=lambda t: alloc[t],
                        default=None,
                    )
                    if donor is not None:
                        alloc[donor] -= 1
                        alloc[task]  += 1
                    elif sum(alloc.values()) < B:
                        alloc[task] += 1
            spare = max(0, B - sum(alloc.values()))

        # Step 3: pick allocated slots (FIFO within each task)
        picked: list[RequestEnvelope] = []
        for task, slots in alloc.items():
            queue = eligible[task]
            for _ in range(slots):
                if queue:
                    picked.append(queue.popleft())

        # Step 4: fill spare slots from the deepest queue
        if spare > 0:
            by_depth = sorted(eligible.items(), key=lambda kv: -len(kv[1]))
            for task, queue in by_depth:
                while spare > 0 and queue:
                    picked.append(queue.popleft())
                    spare -= 1

        return picked


class DeadlineSplitPolicy:
    """Deadline-driven batch splitting for FM serving.

    Core idea: instead of mixing victim requests into a large aggressor batch
    (which inflates exec time to ~54ms), fire a small dedicated victim-only
    batch on a timer, interleaved between full aggressor batches.

    Per select() call:
      - Track when each task last had a batch fired for it.
      - If a protected task (rps[t] <= split_rps_threshold) has requests queued
        AND its deadline has elapsed (now >= last_fired[t] + 1/rps[t]):
            → fire a small batch of up to split_max_size requests for that task only
      - Otherwise:
            → fire a full aggressor batch of max_batch_size

    Result at phase4 (victim=20rps, aggressor=300rps, bsize=8):
      - Victim batch: size~1, exec~9ms, fires every ~50ms  → victim latency ~9ms
      - Aggressor batch: size~8, exec~54ms, fires in between → aggressor gets
        ~41ms of GPU time per 50ms cycle = ~82% of max throughput
      - Victim latency stays at single-batch baseline regardless of aggressor load

    Parameters:
      rates             : {task: rps} — registered arrival rates
      split_rps_threshold: tasks with rps <= this are "protected" (get dedicated batches)
      split_max_size    : max requests in a dedicated victim batch (default 2)
    """

    def __init__(
        self,
        rates: Dict[str, float],
        split_rps_threshold: float = 50.0,
        split_max_size: int = 2,
    ):
        self._rates = dict(rates)
        self._split_rps_threshold = split_rps_threshold
        self._split_max_size = split_max_size
        # Wall time of last batch fired per task (0 = never fired)
        self._last_fired: Dict[str, float] = {}

    def _is_protected(self, task: str) -> bool:
        return self._rates.get(task, 1.0) <= self._split_rps_threshold

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        now = time.monotonic()

        # Determine reference shape from first available request
        ref_shape = None
        for queue in queues.values():
            if queue:
                ref_shape = _request_shape(queue[0])
                break
        if ref_shape is None:
            return []

        # Check if any protected task has hit its deadline
        for task, queue in queues.items():
            if not queue or not self._is_protected(task):
                continue
            if _request_shape(queue[0]) != ref_shape:
                continue
            rps = self._rates.get(task, 1.0)
            deadline_interval = 1.0 / rps
            last = self._last_fired.get(task, 0.0)
            if now >= last + deadline_interval:
                # Fire a small dedicated batch for this task only
                picked: list[RequestEnvelope] = []
                while queue and len(picked) < self._split_max_size:
                    picked.append(queue.popleft())
                self._last_fired[task] = now
                return picked

        # No protected task is overdue — fire a full aggressor batch
        picked = []
        # Fill from non-protected (high-rate) queues first, then protected if room
        for protected in [False, True]:
            for task, queue in queues.items():
                if not queue:
                    continue
                if self._is_protected(task) != protected:
                    continue
                candidate = queue[0]
                if picked and not _same_batch_shape(candidate, picked[0]):
                    continue
                while queue and len(picked) < max_batch_size:
                    if _request_shape(queue[0]) != ref_shape:
                        break
                    picked.append(queue.popleft())
                if len(picked) >= max_batch_size:
                    break

        if picked:
            # Record fire time for all tasks present
            tasks_fired = {r.task for r in picked}
            for task in tasks_fired:
                self._last_fired[task] = now

        return picked


class TokenSTFQPolicy:
    """Token-level STFQ for LLM engines driven step by step (device/llm_loop.py).

    lora_fair_share's BFQ-STFQ (fault.py:Stfq) behind the select() interface
    the other policies use. Each task t has a finish tag F_t, the system a
    virtual clock V:
        pick       the ready task with the smallest start tag S_t = max(V, F_t)
                   (ties rotate); V <- S_t
        admission  F_t = S_t + prompt_tokens x prefill_cost / w_t
        each step  F_t += decoded_tokens x decode_cost / w_t   (on_decode)
    So a task is charged for the tokens the engine actually serves it, not a
    flat amount per request. Costs default to VTC's (prefill 1, decode 2 per
    token); weights follow STFQPolicy's convention (w = 1/rps when task rates
    are given, else 1).

    A request's prompt length comes from its envelope's n_prompt attribute
    (set by whoever queues it; 0 if missing).
    """

    def __init__(self, weights: Dict[str, float] | None = None,
                 prefill_cost: float = 1.0, decode_cost: float = 2.0):
        self._weights: Dict[str, float] = weights or {}
        self.prefill_cost = prefill_cost
        self.decode_cost = decode_cost
        self._f: Dict[str, float] = {}
        self._v: float = 0.0
        self._order: list[str] = []      # tasks in first-seen order, for tie rotation
        self._rr: int = 0

    def _weight(self, task: str) -> float:
        return max(self._weights.get(task, 1.0), 1e-9)

    def set_weight(self, task: str, weight: float) -> None:
        self._weights[task] = max(weight, 1e-6)

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        picked: list[RequestEnvelope] = []
        while len(picked) < max_batch_size:
            ready = [t for t, q in queues.items() if q]
            if not ready:
                break
            for t in ready:
                if t not in self._f:
                    self._f[t] = 0.0
                    self._order.append(t)
            n = len(self._order)
            rank = {t: (self._order.index(t) - self._rr) % n for t in ready}
            start = {t: max(self._v, self._f[t]) for t in ready}
            t = min(ready, key=lambda c: (start[c], rank[c]))
            req = queues[t].popleft()
            picked.append(req)
            self._v = start[t]
            self._rr = (self._order.index(t) + 1) % n
            n_prompt = getattr(req, "n_prompt", 0) or 0
            self._f[t] = start[t] + n_prompt * self.prefill_cost / self._weight(t)
        return picked

    def on_decode(self, task: str, n_tokens: int, b: int | None = None) -> None:
        """Charge n_tokens decoded for task in a step whose decode batch had b
        requests (b is unused here: VTC's cost per token is a constant)."""
        if n_tokens > 0 and task in self._f:
            self._f[task] += n_tokens * self.decode_cost / self._weight(task)


class VTCPolicy:
    """Virtual Token Counter (VTC; Sheng et al., OSDI'24) for step-driven LLM
    engines (device/llm_loop.py).

    Each task t has a counter c_t of the service it has received:
        pick       the task with queued requests and the smallest c_t
                   (ties rotate)
        admission  c_t += prompt_tokens x prefill_cost / w_t
        each step  c_t += decoded_tokens x decode_cost / w_t   (on_decode)
        lift       a task that starts queueing again after its queue was
                   empty gets c_t = max(c_t, min c_u over tasks still
                   queued); if none is queued, max(c_t, the counter of the
                   task that left the queue last). So an idle task cannot
                   bank credit and starve the others when it returns.
    Costs are VTC's defaults (prefill 1, decode 2 per token). Weights follow
    STFQPolicy's convention (w = 1/rps when task rates are given, else 1).

    Unlike TokenSTFQPolicy (STFQ start tags with VTC's costs) this is VTC's own
    counter rule. "Queued" is this policy's view at its last select() call:
    the per-task queues waiting for admission.
    """

    def __init__(self, weights: Dict[str, float] | None = None,
                 prefill_cost: float = 1.0, decode_cost: float = 2.0):
        self._weights: Dict[str, float] = dict(weights or {})
        self.prefill_cost = prefill_cost
        self.decode_cost = decode_cost
        self._c: Dict[str, float] = {}
        self._queued: set[str] = set()       # tasks queued after the last select()
        self._last_left: float | None = None  # counter of the task that left the queue last
        self._order: list[str] = []
        self._rr: int = 0

    def _weight(self, task: str) -> float:
        return max(self._weights.get(task, 1.0), 1e-9)

    def set_weight(self, task: str, weight: float) -> None:
        self._weights[task] = max(weight, 1e-6)

    def counters(self) -> Dict[str, float]:
        return dict(self._c)

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        ready = [t for t, q in queues.items() if q]
        if not ready:
            self._note_queued(queues)
            return []
        # Lift tasks that (re)joined the queue since the last call.
        still = [self._c[u] for u in self._queued if u in self._c and queues.get(u)]
        floor = min(still) if still else self._last_left
        for t in ready:
            if t not in self._c:
                self._c[t] = 0.0
                self._order.append(t)
            if t not in self._queued and floor is not None:
                self._c[t] = max(self._c[t], floor)

        picked: list[RequestEnvelope] = []
        n = len(self._order)
        while len(picked) < max_batch_size:
            cand = [t for t, q in queues.items() if q]
            if not cand:
                break
            rank = {t: (self._order.index(t) - self._rr) % n for t in cand}
            t = min(cand, key=lambda c: (self._c[c], rank[c]))
            req = queues[t].popleft()
            picked.append(req)
            self._rr = (self._order.index(t) + 1) % n
            n_prompt = getattr(req, "n_prompt", 0) or 0
            self._c[t] += n_prompt * self.prefill_cost / self._weight(t)
        self._note_queued(queues)
        return picked

    def _note_queued(self, queues: dict[str, deque]) -> None:
        now = {t for t, q in queues.items() if q}
        for t in self._queued - now:
            if t in self._c:
                self._last_left = self._c[t]
        self._queued = now

    def on_decode(self, task: str, n_tokens: int, b: int | None = None) -> None:
        if n_tokens > 0 and task in self._c:
            self._c[task] += n_tokens * self.decode_cost / self._weight(task)


class LLMTokenCostModel:
    """Profiled costs of an LLM backbone pass, in ms, for token BFQ.

    A pass (engine step) costs a fixed part c0, paid once per pass (mainly
    reading the weights), plus c_p per prompt token and c_d per output token
    in it, plus c_kv per token of context each decoding sequence attends over
    (reading its KV cache): a decode token at context C costs c_d + c_kv*C.
    Fitted from experiments/lora_cost_attribution raw.jsonl files (several,
    comma-separated, are merged), in which each run is one batch of b requests
    with prompt_len L and output_len O:
        c0, c_d, c_kv  least squares of the decode step time (tpot_ms_median)
                  against c0 + c_d*b + c_kv*b*C, C = L + O/2 the mean context
                  of a decode step. c_kv needs runs at >= 2 prompt lengths
                  (a context sweep); with one prompt length c_kv = 0 and
                  c0, c_d are the line against b, as before.
        c_p       slope of the prefill step time (TTFT) against its prompt
                  tokens b*L, over steps of >= min_prefill_tokens tokens.
                  Smaller prefills are dominated by the engine's first-token
                  latency, not by GPU work, so they are left out.
    Only runs timed per engine step (tpot_source "step") fit c_kv: the older
    "finished_time" timing counts other requests' prefill in a request's
    decode time, which grows with L and would inflate c_kv.
    The config chosen (default C: rank-8 engine, every request on a rank-8
    adapter) is the backbone the costs describe; a vFM's adapter cost beyond
    that is a_i (TokenBFQPolicy, adapter_ms).
    """

    def __init__(self, c0: float, c_p: float, c_d: float, label: str = "",
                 c_kv: float = 0.0, c_pq: float = 0.0):
        self.c0 = float(c0)
        self.c_p = float(c_p)
        self.c_d = float(c_d)
        self.c_kv = float(c_kv)
        self.c_pq = float(c_pq)     # prompt of L tokens: L x (c_p + c_pq x L) (attention)
        self.label = label

    def prompt_ms(self, n_prompt: int) -> float:
        return n_prompt * (self.c_p + self.c_pq * n_prompt)

    @classmethod
    def from_costs_json(cls, path: str, config: str) -> "LLMTokenCostModel":
        """A costs.json written by experiments/fair_share/llm_real
        fit_server_profile.py (or fit_profile.py): configs.<config>.{c0, c_p,
        c_d, c_kv}."""
        import json
        with open(path) as f:
            cfgs = json.load(f)["configs"]
        if config not in cfgs:
            raise ValueError(f"BFQ costs {path}: no config {config!r} (has {sorted(cfgs)})")
        c = cfgs[config]
        return cls(c["c0"], c["c_p"], c["c_d"], label=f"{path}:{config}", c_kv=c.get("c_kv", 0.0),
                   c_pq=c.get("c_pq", 0.0))

    @classmethod
    def load(cls, path: str, config: str) -> "LLMTokenCostModel":
        """costs.json (fitted) or raw.jsonl profile(s), by extension."""
        if str(path).endswith(".json"):
            return cls.from_costs_json(path, config)
        return cls.from_jsonl(path, config)

    @classmethod
    def from_jsonl(cls, path: str, config: str = "C", model: str | None = None,
                   min_prefill_tokens: int = 2048) -> "LLMTokenCostModel":
        import json
        import statistics

        paths = [p.strip() for p in str(path).split(",") if p.strip()]
        rows = []
        for p in paths:
            with open(p) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("config") != config or r.get("k"):
                        continue
                    if model and r.get("model") != model:
                        continue
                    rows.append(r)
        if not rows:
            raise ValueError(f"BFQ profile {path}: no rows for config={config!r}"
                             + (f" model={model!r}" if model else ""))

        def ttft(r):   # per-rep medians, as lora_fair_share/cost_model.py reads them
            if r.get("ttft_ms_median") is not None:
                return float(r["ttft_ms_median"])
            return statistics.median(x["ttft_ms_median"] for x in r["reps"])

        # One point per (batch size, prompt length, output length).
        by_pt: Dict[tuple, list] = {}
        for r in rows:
            key = (int(r["batch_size"]), int(r["prompt_len"]), int(r.get("output_len", 0)))
            by_pt.setdefault(key, []).append(r)
        sizes = sorted({b for b, _, _ in by_pt})
        if len(sizes) < 2:
            raise ValueError(f"BFQ profile {path}: need >= 2 batch sizes, have {sizes}")

        # Decode: c0 + c_d*b + c_kv*b*C, over step-timed points.
        step_pts = {(b, L, O): rs for (b, L, O), rs in by_pt.items()
                    if all(r.get("tpot_source") == "step" for r in rs)}
        ctx_pts = [(b, b * (L + O / 2.0), statistics.median(r["tpot_ms_median"] for r in rs))
                   for (b, L, O), rs in sorted(step_pts.items())]
        n_lens = len({L for _, L, _ in step_pts})
        n_b = len({b for b, _, _ in step_pts})
        fitted = False
        if n_lens >= 2 and n_b >= 2:
            c0, c_d, c_kv = _fit_plane(ctx_pts)
            fitted = c_kv >= 0 and c_d >= 0
        if not fitted:
            # No usable context sweep: the line against b at the shortest prompt.
            l_min = min(L for _, L, _ in by_pt)
            line = {}
            for (b, L, O), rs in by_pt.items():
                if L == l_min:
                    line.setdefault(b, []).extend(r["tpot_ms_median"] for r in rs)
            c_d, c0 = _fit_line([(b, statistics.median(v)) for b, v in sorted(line.items())])
            c_kv = 0.0

        def prefill_slope(points: Dict[tuple, list]) -> float:
            pre = [(b * L, statistics.median(ttft(r) for r in rs))
                   for (b, L, O), rs in points.items()]
            big = [p for p in pre if p[0] >= min_prefill_tokens]
            if len(big) < 2:
                big = sorted(pre)[-2:]   # too few large prefills: the two largest
            return _fit_line(big)[0] if len(big) >= 2 else 0.0

        # Prefill: step-timed runs if they span >= 2 sizes (timings of
        # different methods do not mix), else all; a non-positive slope
        # (mixed or noisy sweeps) falls back to the shortest prompt's runs.
        c_p = prefill_slope(step_pts) if len({b * L for b, L, _ in step_pts}) >= 2 else 0.0
        if c_p <= 0:
            c_p = prefill_slope(by_pt)
        if c_p <= 0:
            l_min = min(L for _, L, _ in by_pt)
            c_p = prefill_slope({k: v for k, v in by_pt.items() if k[1] == l_min})
        label = f"{rows[0].get('model', '?')}/config={config}"
        return cls(c0, c_p, c_d, label=label, c_kv=c_kv)


def _fit_line(points: list) -> tuple[float, float]:
    """Least-squares (slope, intercept) of y against x for [(x, y), ...]."""
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    slope = sum((x - mx) * (y - my) for x, y in points) / sxx if sxx else 0.0
    return slope, my - slope * mx


def _fit_plane(points: list) -> tuple[float, float, float]:
    """Least-squares (a, b, c) of z = a + b*x + c*y for [(x, y, z), ...]."""
    import numpy as np
    A = np.array([[1.0, x, y] for x, y, _ in points])
    z = np.array([z for _, _, z in points])
    a, b, c = np.linalg.lstsq(A, z, rcond=None)[0]
    return float(a), float(b), float(c)


class TokenBFQPolicy:
    """Batch-aware Fair Queueing for step-driven LLM engines (token BFQ).

    STFQ tags as TokenSTFQPolicy, charged with the profiled cost of a pass
    (LLMTokenCostModel: c0 per pass, c_p per prompt token, c_d per output
    token, c_kv per token of context) and each vFM's adapter cost, in three
    parts (adapter_ms: task -> (a_p, a_d, a_s), or one number a for (a, a, 0)):
    a_p per prompt token, a_d per output token, a_s per pass it is in:
        pick       the ready task with the smallest start tag S = max(V, F_t)
                   (ties rotate); V <- S
        admission  F_t = S + L x (c_p + a_p) / w_t, L = prompt tokens: the
                   prompt's own cost, known now and seen by the next pick
        each pass  (on_step) every token in the pass pays its share c0/n of
                   the fixed part, n = tokens in the pass, every output
                   token also pays c_d + a_d, and c_kv x its context (the
                   KV it attends over: prompt + tokens so far); a_s, the
                   adapter's fixed cost per pass (kernel launches: paid in
                   full if any of its requests is in the pass), is charged
                   to the adapter's tasks in the pass by adapter_pass:
                     "tenant"  all of it, split among them by their tokens
                               (the pass's charges add up to its profiled cost)
                     "own"     each pays a_s x its tokens / n: its own tokens'
                               share, what it pays per token alone (a full
                               pass of its own); the rest of a_s is not charged
                     "proportional"  a_s is spread across ALL tokens in the pass
                               (adapter and plain alike), each paying a_s/n;
                               reflects that a_s lengthens the step for everyone
    Weights: w = 1/rps from task rates, else 1.
    """

    def __init__(self, cost: LLMTokenCostModel, weights: Dict[str, float] | None = None,
                 adapter_ms: Dict[str, object] | None = None, adapter_pass: str = "tenant"):
        if adapter_pass not in ("tenant", "own", "proportional"):
            raise ValueError(f"adapter_pass must be 'tenant', 'own' or 'proportional', not {adapter_pass!r}")
        self.adapter_pass = adapter_pass
        self.cost = cost
        self._weights: Dict[str, float] = dict(weights or {})
        # task -> (a_p per prompt token, a_d per output token, a_s per pass); default 0
        self.adapter_ms: Dict[str, tuple] = {
            t: (tuple(float(x) for x in v) if isinstance(v, (tuple, list)) else (float(v), float(v), 0.0))
            for t, v in (adapter_ms or {}).items()}
        self._f: Dict[str, float] = {}
        self._v: float = 0.0
        self._order: list[str] = []
        self._rr: int = 0
        self.service_ms: Dict[str, float] = {}   # unweighted profiled ms charged per task

    def _weight(self, task: str) -> float:
        return max(self._weights.get(task, 1.0), 1e-9)

    def set_weight(self, task: str, weight: float) -> None:
        self._weights[task] = max(weight, 1e-6)

    def finish_tags(self) -> Dict[str, float]:
        return dict(self._f)

    def _charge(self, task: str, ms: float) -> None:
        self._f[task] += ms / self._weight(task)
        self.service_ms[task] = self.service_ms.get(task, 0.0) + ms

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        picked: list[RequestEnvelope] = []
        while len(picked) < max_batch_size:
            ready = [t for t, q in queues.items() if q]
            if not ready:
                break
            for t in ready:
                if t not in self._f:
                    self._f[t] = 0.0
                    self._order.append(t)
            n = len(self._order)
            rank = {t: (self._order.index(t) - self._rr) % n for t in ready}
            start = {t: max(self._v, self._f[t]) for t in ready}
            t = min(ready, key=lambda c: (start[c], rank[c]))
            req = queues[t].popleft()
            picked.append(req)
            self._v = start[t]
            self._rr = (self._order.index(t) + 1) % n
            self._f[t] = start[t]
            n_prompt = getattr(req, "n_prompt", 0) or 0
            self._charge(t, self.cost.prompt_ms(n_prompt) + n_prompt * self._a(t)[0])
        return picked

    def on_step(self, output_tokens: Dict[str, int], prompt_tokens: Dict[str, int],
                context_tokens: Dict[str, int] | None = None) -> None:
        """Charge one pass: output_tokens / prompt_tokens per task that ran in
        it; context_tokens per task, the summed context of its output tokens
        (each decode token's prompt + tokens before it), for c_kv."""
        n = sum(output_tokens.values()) + sum(prompt_tokens.values())
        if n <= 0:
            return
        share = self.cost.c0 / n
        ctx = context_tokens or {}
        tasks = [t for t in set(output_tokens) | set(prompt_tokens) if t in self._f]
        # The adapter's fixed cost per pass: paid once if any task using it is
        # in the pass (the largest a_s among them), split by their tokens.
        lora = {t: output_tokens.get(t, 0) + prompt_tokens.get(t, 0)
                for t in tasks if self._a(t)[2] > 0}
        a_s = max((self._a(t)[2] for t in lora), default=0.0)
        n_lora = sum(lora.values())
        for t in tasks:
            k_out = output_tokens.get(t, 0)
            k_all = k_out + prompt_tokens.get(t, 0)
            ms = (k_all * share + k_out * (self.cost.c_d + self._a(t)[1])
                  + self.cost.c_kv * ctx.get(t, 0))
            if a_s > 0 and n_lora > 0:
                if self.adapter_pass == "tenant":
                    if t in lora:
                        ms += a_s * lora[t] / n_lora
                elif self.adapter_pass == "own":
                    if t in lora:
                        ms += a_s * lora[t] / n
                else:  # proportional
                    ms += a_s * k_all / n
            self._charge(t, ms)

    def _a(self, task: str) -> tuple:
        return self.adapter_ms.get(task, (0.0, 0.0, 0.0))


class BatchCostModel:
    """Profiled backbone batch time base(b), in ms, for one backbone on one GPU.

    Read from a planner/profiler CSV (combined_metrics_*.csv): rows matching
    (backbone, device, tpc_count), median backbone_mean_ms per
    inference_batch_size across tasks (backbone time does not depend on the
    task's decoder). Between profiled sizes base(b) is interpolated linearly;
    above the largest it grows at the largest size's per-request cost, so a
    profile with only b=1 means base(b) = b * base(1), i.e. no amortization.
    """

    def __init__(self, batch_sizes: list[int], batch_ms: list[float], label: str = ""):
        if not batch_sizes or len(batch_sizes) != len(batch_ms):
            raise ValueError("BatchCostModel needs one batch time per batch size")
        pts = sorted(zip(batch_sizes, batch_ms))
        self.batch_sizes = [int(b) for b, _ in pts]
        self.batch_ms_list = [float(ms) for _, ms in pts]
        self.label = label

    @classmethod
    def from_csv(cls, path: str, backbone: str, device_name: str | None = None,
                 tpc_count: int | None = None) -> "BatchCostModel":
        import csv
        import statistics

        if device_name is None:
            import os
            import torch
            dev = os.environ.get("CUDA_DEVICE") or "cuda:0"
            device_name = torch.cuda.get_device_name(torch.device(dev))
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if r.get("backbone", "").strip() == backbone
                    and r.get("device", "").strip() == device_name.strip()
                    and r.get("backbone_mean_ms")]
        if not rows:
            raise ValueError(f"BFQ profile {path}: no rows for backbone={backbone!r} "
                             f"device={device_name!r}")
        tpcs = sorted({int(r["tpc_count"]) for r in rows if r.get("tpc_count")})
        if tpc_count is None:
            tpc_count = tpcs[-1] if tpcs else None   # full GPU = most TPCs profiled
        if tpc_count is not None:
            rows = [r for r in rows if r.get("tpc_count") and int(r["tpc_count"]) == tpc_count]
            if not rows:
                raise ValueError(f"BFQ profile {path}: backbone={backbone!r} device={device_name!r} "
                                 f"has no rows for tpc_count={tpc_count} (profiled: {tpcs})")
        by_b: Dict[int, list[float]] = {}
        for r in rows:
            by_b.setdefault(int(r["inference_batch_size"]), []).append(float(r["backbone_mean_ms"]))
        sizes = sorted(by_b)
        model = cls(sizes, [statistics.median(by_b[b]) for b in sizes],
                    label=f"{backbone}/{device_name}/tpc={tpc_count}")
        if len(sizes) == 1:
            print(f"[BFQ] WARNING: profile for {model.label} has only batch size {sizes[0]}; "
                  f"charging without amortization (base(b) = b x base({sizes[0]}))")
        return model

    def batch_ms(self, b: int) -> float:
        """Profiled backbone time of a batch of b requests."""
        bs, ms = self.batch_sizes, self.batch_ms_list
        if b <= bs[0]:
            return ms[0] * b / bs[0]
        if b >= bs[-1]:
            return ms[-1] * b / bs[-1]
        for i in range(1, len(bs)):
            if b <= bs[i]:
                frac = (b - bs[i - 1]) / (bs[i] - bs[i - 1])
                return ms[i - 1] + frac * (ms[i] - ms[i - 1])
        return ms[-1]

    def per_request_ms(self, b: int) -> float:
        """Amortized service time of one request in a batch of b: base(b) / b."""
        b = max(1, int(b))
        return self.batch_ms(b) / b


class BFQPolicy:
    """Batch-aware Fair Queueing (BFQ) for request-level (non-LLM) backbones.

    STFQ over tasks, charged with the profiled batch-amortized backbone cost.
    Each task t has a finish tag F_t, the scheduler a virtual clock V:
        pick       the ready task with the smallest start tag S_t = max(V, F_t)
                   (ties rotate); V <- S_t
        charge     F_t += l(b) / w_t for every request of t admitted to the
                   batch, where l(b) = base(b) / b is the profiled backbone
                   time per request at the batch's size b
    A task with k_t requests in a batch is charged k_t * base(b) / b, so the
    charges of one batch add up to its profiled backbone time. Charges are
    final at dispatch: there is no start tag at enqueue and no correction
    after execution (STFQPolicy does both). Task-side work (decoders) runs
    outside the backbone and is not charged.

    The batch size is known before picking: the policy is work-conserving, so
    b = min(max_batch_size, shape-compatible requests queued). If the shape
    rule ends the batch earlier, the charges are redone with the real size.

    Weights follow STFQPolicy's convention (w = 1/rps from task_rates; 1.0
    for a task without one).
    """

    def __init__(self, cost_model: BatchCostModel, weights: Dict[str, float] | None = None):
        self.cost = cost_model
        self._weights: Dict[str, float] = dict(weights or {})
        self._f: Dict[str, float] = {}
        self._v: float = 0.0
        self._order: list[str] = []      # tasks in first-seen order, for tie rotation
        self._rr: int = 0
        # Profiled backbone ms charged per task (unweighted), for logging/plots.
        self.service_ms: Dict[str, float] = {}

    def set_weight(self, task: str, weight: float) -> None:
        self._weights[task] = max(weight, 1e-6)

    def _weight(self, task: str) -> float:
        return max(self._weights.get(task, 1.0), 1e-9)

    def finish_tags(self) -> Dict[str, float]:
        return dict(self._f)

    def select(self, queues: dict[str, deque], max_batch_size: int) -> list[RequestEnvelope]:
        ready = [t for t, q in queues.items() if q]
        if not ready or max_batch_size <= 0:
            return []
        for t in ready:
            if t not in self._f:
                self._f[t] = 0.0
                self._order.append(t)
        n = len(self._order)

        def start(t: str) -> float:
            return max(self._v, self._f[t])

        def rank(t: str) -> int:
            return (self._order.index(t) - self._rr) % n

        # The first pick fixes the batch's shape; b counts what can join it.
        first = min(ready, key=lambda t: (start(t), rank(t)))
        ref_shape = _request_shape(queues[first][0])
        compatible = sum(sum(1 for r in queues[t] if _request_shape(r) == ref_shape)
                         for t in ready if _request_shape(queues[t][0]) == ref_shape)
        b_est = max(1, min(max_batch_size, compatible))
        c_est = self.cost.per_request_ms(b_est)

        picked: list[RequestEnvelope] = []
        k: Dict[str, int] = {}
        while len(picked) < max_batch_size:
            cand = [t for t, q in queues.items()
                    if q and t in self._f and _request_shape(q[0]) == ref_shape]
            if not cand:
                break
            t = min(cand, key=lambda c: (start(c), rank(c)))
            s = start(t)
            picked.append(queues[t].popleft())
            k[t] = k.get(t, 0) + 1
            self._v = s
            self._rr = (self._order.index(t) + 1) % n
            self._f[t] = s + c_est / self._weight(t)

        # Shape rule ended the batch early: recharge at the real size.
        b = len(picked)
        c = self.cost.per_request_ms(b) if b else c_est
        if b and b != b_est:
            for t, kt in k.items():
                self._f[t] += kt * (c - c_est) / self._weight(t)
        for t, kt in k.items():
            self.service_ms[t] = self.service_ms.get(t, 0.0) + kt * c
        return picked


class TenantQueues:
    """Holds one logical queue per task and exposes batch selection."""

    def __init__(self):
        self._queues: dict[str, deque] = {}

    def push(self, request: RequestEnvelope):
        self._queues.setdefault(request.task, deque()).append(request)

    def pending_count(self) -> int:
        return sum(len(queue) for queue in self._queues.values())

    def select_batch(self, policy: "FifoPolicy | RoundRobinPolicy", max_batch_size: int) -> list[RequestEnvelope]:
        return policy.select(self._queues, max_batch_size)

    def snapshot_depths(self) -> dict[str, int]:
        return {task: len(queue) for task, queue in self._queues.items() if queue}
