"""llm_loop.py — the step-driven LLM engine loop, shared by both isolation modes.

We drive vLLM's LLMEngine ourselves (add_request / step), as
experiments/lora_fair_share does, instead of letting AsyncLLMEngine run it.
That puts admission and charging in our hands at every step:

    admit   while the engine holds fewer than max_running + queue_k requests,
            the policy (scheduler.py: FifoPolicy, TokenSTFQPolicy, ...) picks
            the next request from the per-task queues and it is added to the
            engine. vLLM's own waiting queue never holds more than queue_k, so
            its FCFS order cannot override the policy, and the engine's batch
            is kept full (work conserving).
    step    one engine iteration, then its accounting: the policy's
            on_step(output_tokens, prompt_tokens) per task (token BFQ:
            charges the whole pass), or else on_decode(task, n_tokens, b)
            for each task's output tokens (VTC, token STFQ). A request's first
            output token comes out of its prompt pass and counts with the
            prompt. Finished requests are handed to on_done.

Per-app KV budgets (process mode with --task-mem-mb; backbone_proc.py sets
kv_allow): an app's requests may reserve at most kv_allow[app] bytes of KV.
A request reserves its prompt plus its longest output (whole blocks) when it
enters the engine and frees it when it finishes or is aborted, so what it
reserves covers all the KV it can ever hold. admit() offers the policy only
the apps whose next request fits in what is left of their budget, one
request at a time; an app at its budget waits, the others go on. Since the
budgets add up to no more than vLLM's KV pool (backbone_proc.py checks),
vLLM never runs out of KV for them. An app at its budget is left out of the
policy's queues while it waits, so a policy that lifts a returning app (VTC,
token STFQ / BFQ start tags) treats it as an app that was idle: it cannot
save up credit while its own budget holds it back. Without budgets
(kv_allow None, the default) admission is as before.

KV per app for Control("stats") (kv_snapshot, kv_source): refreshed every
KV_SNAPSHOT_S once kv_stats is set (by the stats reader in shared mode,
with budgets on in process mode). "held" is read from vLLM's scheduler when
it is in this process (runtime.llm_kv_held_tokens: a preempted request holds
none); else ("estimate", e.g. V1 with its EngineCore in its own process) it
is prompt + tokens so far of each request that got a token in one of the
engine's last two steps with outputs (a request waiting in vLLM or
preempted gets none).

The loop does not own a thread. Shared mode runs it in a thread of its own
(runtime.VLLMRuntime); process mode runs it as the backbone process's main
loop (backbone_proc.py), fed from the lanes' slots. Requests are
RequestEnvelopes in a TenantQueues; how a request's prompt ids are read
(prompt_of) and where results go (on_done / on_error) is the caller's.

Step log (diagnostics): with FMVISOR_STEP_LOG=<path> in the environment,
every step() appends one JSON line to <path>:
    t        s since the loop started (at the end of llm_step)
    ts       the same moment, wall clock (time.time(), to align with clients)
    wait_ms  time blocked in llm_step (waiting for the engine's output)
    gap_ms   time since the previous llm_step returned (our own work:
             outputs, on_done, policy, admission)
    k_max    most tokens one request got in this step: the engine core
             steps it covers (> 1: the engine ran ahead of the loop)
    outs     outputs returned   unfinished  requests in the engine
    running  requests we track  pending     requests in our queues
    admitted requests added since the previous step
    dec, pre, ctx, seqs   per task: decode tokens, prompt tokens of prompts
             finished, summed decode context (as on_step), requests that
             decoded
    pre2     per task: sum of squared prompt lengths of prompts finished
    pre_wip  per task: estimated prompt tokens processed for prompts whose
             last chunk has NOT yet run (non-final chunked-prefill steps).
             Derived from the engine's max_num_batched_tokens budget minus
             decode and finished-prefill tokens, distributed proportionally
             across in-flight prefills. Zero when no non-final chunks ran.
             These steps are otherwise invisible: pre={} but wait_ms is high.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict

# A request the engine stops reporting for this many consecutive steps while
# it has nothing unfinished is lost (should not happen): fail it, don't hang.
_LOST_AFTER_STEPS = 200
MB = 2 ** 20
KV_SNAPSHOT_S = 0.25     # kv_snapshot refresh period, when kv_stats is on


class LLMStepLoop:

    def __init__(self, runtime, policy, queues, max_running: int, queue_k: int,
                 prompt_of, on_done, on_error, name: str = "LLMStepLoop",
                 image_of=None, kv_allow: dict | None = None):
        """
        runtime    VLLMRuntime loaded with engine="step" (llm_add, llm_step, ...)
        policy     a scheduler.py policy; on_step or on_decode is called if it has one
        queues     TenantQueues of RequestEnvelopes (task, n_prompt attribute)
        prompt_of  env -> prompt token ids (list of int)
        on_done    (env, token_ids, admit_ns, end_ns) for a finished request
        on_error   (envs, why) for requests that failed
        image_of   env -> the request's image (VLM backbones), or None
        kv_allow   task -> bytes of KV its requests may reserve (the caller
                   may add and remove tasks as they come and go; a task not
                   in it has no budget), or None: no budgets at all
        """
        self.image_of = image_of
        self.runtime = runtime
        self.policy = policy
        self.queues = queues
        self.max_running = max(1, int(max_running))
        self.queue_k = max(0, int(queue_k))
        self.prompt_of = prompt_of
        self.on_done = on_done
        self.on_error = on_error
        self.name = name
        self._running: dict = {}      # engine request id -> [env, admit_ns, n_tokens_seen]
        self._next_id = 0
        self._idle_steps = 0
        # pre_wip step-log support: lazily resolved per-step token budget and
        # per-request count of prompt tokens already scheduled in prior chunks.
        self._token_budget: int | None = None
        self._tokens_pre_done: dict[str, int] = {}
        # Per-app KV budgets (module docstring).
        self.kv_allow = kv_allow
        self.kv_reserved: dict = defaultdict(int)  # task -> bytes its requests in the engine reserve
        self._kv_of: dict = {}                     # engine request id -> (task, bytes reserved)
        self.kv_stats = kv_allow is not None
        self.kv_snapshot: dict = {}                # task -> {n, held_mb, queued_n[, reserved_mb]}
        self.kv_source = ""
        self._kv_snap_t = 0.0
        self._out_steps = 0                        # steps that returned outputs (kv_stats only)
        self._tok_step: dict = {}                  # engine request id -> last such step it got a token
        print(f"[{name}] policy={type(policy).__name__} max_running={self.max_running} "
              f"queue_k={self.queue_k}" + (" kv_budgets=on" if kv_allow is not None else ""))
        # Step log (see the module docstring); off unless FMVISOR_STEP_LOG is set.
        self._log = None
        self._log_t0 = time.perf_counter()
        self._log_last_end = None
        self._log_last_flush = self._log_t0
        self._admitted = 0
        path = os.environ.get("FMVISOR_STEP_LOG")
        if path:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                self._log = open(path, "a", buffering=1 << 16)
                print(f"[{name}] step log -> {path}")
            except OSError as exc:
                print(f"[{name}] step log disabled: {exc}")

    # -- state ---------------------------------------------------------------

    def has_work(self) -> bool:
        return bool(self._running) or self.queues.pending_count() > 0

    def n_running(self) -> int:
        return len(self._running)

    # -- one iteration ---------------------------------------------------------

    def admit(self) -> None:
        """Top the engine up to max_running + queue_k, in policy order. With
        per-app KV budgets, only within them (_admit_within_kv)."""
        room = self.max_running + self.queue_k - self.runtime.llm_num_unfinished()
        if self.kv_allow is not None:
            self._admit_within_kv(room)
            return
        while room > 0 and self.queues.pending_count() > 0:
            picked = self.queues.select_batch(self.policy, room)
            if not picked:
                return
            for env in picked:
                self._add(env)
            room -= len(picked)

    def _add(self, env):
        """Hand one request to the engine; its engine request id, or None if
        adding it failed (it is failed then)."""
        rid = f"r{self._next_id}"
        self._next_id += 1
        try:
            ids = self.prompt_of(env)
            # Per-request output length, if the request carries one.
            extra = {}
            if getattr(env, "max_new_tokens", None):
                extra["max_new_tokens"] = env.max_new_tokens
            if self.image_of is not None:
                self.runtime.llm_add(rid, ids, env.task, image=self.image_of(env), **extra)
            else:
                self.runtime.llm_add(rid, ids, env.task, **extra)
        except Exception as exc:
            self.on_error([env], f"admit_error: {str(exc)[:200]}")
            return None
        self._running[rid] = [env, time.time_ns(), 0]
        self._admitted += 1
        return rid

    # -- per-app KV budgets (module docstring) ----------------------------------

    def kv_need(self, env) -> int:
        """Bytes of KV a request can hold at most: its prompt plus its longest
        output (its own max_new_tokens, at most the server's; else the
        server's), in whole blocks."""
        per_token, block = self.runtime.kv_layout
        block = block or 16
        cap = self.runtime.max_new_tokens
        n_out = getattr(env, "max_new_tokens", None) or 0
        n_out = min(n_out, cap) if n_out > 0 else cap
        tokens = (getattr(env, "n_prompt", 0) or 0) + n_out
        return -(-tokens // block) * block * per_token

    def _kv_fitting_queues(self) -> dict:
        """The tasks' queues whose next request fits in what is left of the
        task's KV budget (a task without one always fits). A request larger
        than its task's whole budget never fits: it fails here."""
        fit = {}
        for task, q in list(self.queues._queues.items()):
            while q:
                allow = self.kv_allow.get(task)
                if allow is None:
                    fit[task] = q
                    break
                need = self.kv_need(q[0])
                if need > allow:
                    self.on_error([q.popleft()], f"kv_too_large: needs {need / MB:.0f} MB "
                                                 f"of KV, over the app's {allow / MB:.0f} MB")
                    continue
                if self.kv_reserved.get(task, 0) + need <= allow:
                    fit[task] = q
                break
        return fit

    def _admit_within_kv(self, room: int) -> None:
        """admit() with budgets: one request at a time (an app may stop
        fitting after one), from the apps whose next request fits."""
        while room > 0:
            fit = self._kv_fitting_queues()
            if not fit:
                return
            picked = self.policy.select(fit, 1)
            if not picked:
                return
            env = picked[0]
            need = self.kv_need(env)
            rid = self._add(env)
            if rid is not None:
                self._kv_of[rid] = (env.task, need)
                self.kv_reserved[env.task] += need
            room -= 1

    def _kv_release(self, rid: str) -> None:
        """A request left the engine: free what it reserved (no-op without budgets)."""
        self._tok_step.pop(rid, None)
        got = self._kv_of.pop(rid, None)
        if got is not None:
            task, need = got
            self.kv_reserved[task] -= need
            if self.kv_reserved[task] <= 0:
                del self.kv_reserved[task]

    def maybe_snapshot(self) -> None:
        """Refresh kv_snapshot if kv_stats is on and KV_SNAPSHOT_S has passed.
        Called by run_once / step, and by an idle caller (process mode)."""
        if not self.kv_stats:
            return
        now = time.perf_counter()
        if now - self._kv_snap_t < KV_SNAPSHOT_S:
            return
        self._kv_snap_t = now
        try:
            self._take_kv_snapshot()
        except Exception as exc:          # stats only: never stop serving for them
            print(f"[{self.name}] KV snapshot failed, stats off: {exc}")
            self.kv_stats = False

    def _take_kv_snapshot(self) -> None:
        per_token, block = self.runtime.kv_layout
        block = block or 16
        held, source = None, ""
        if self._running:
            held, source = self.runtime.llm_kv_held_tokens()
        if held is None:
            # Estimate: a request that got a token in one of the engine's last
            # two steps with outputs is running and holds its prompt and its
            # tokens so far; one that got none is waiting in vLLM or was
            # preempted (no KV). Its prompt's KV before its first token is
            # left out.
            last = self._out_steps - 1
            held = {rid: (getattr(e[0], "n_prompt", 0) or 0) + e[2]
                    for rid, e in self._running.items()
                    if e[2] > 0 and self._tok_step.get(rid, -9) >= last}
            source = "estimate" if self._running else self.kv_source
        snap = {task: {"n": 0, "held_mb": 0.0, "queued_n": len(q)}
                for task, q in list(self.queues._queues.items())}
        for rid, e in list(self._running.items()):
            d = snap.setdefault(e[0].task, {"n": 0, "held_mb": 0.0, "queued_n": 0})
            d["n"] += 1
            tok = held.get(rid, 0)
            if tok > 0:
                d["held_mb"] += -(-tok // block) * block * per_token / MB
        for task, b in list(self.kv_reserved.items()):
            snap.setdefault(task, {"n": 0, "held_mb": 0.0, "queued_n": 0})["reserved_mb"] = b / MB
        self.kv_snapshot = snap
        self.kv_source = source

    def step(self) -> None:
        """One engine step, if anything is in flight."""
        if not self._running:
            return
        t_call = time.perf_counter()
        try:
            outs = self.runtime.llm_step()
        except Exception as exc:
            print(f"[{self.name}] Engine step error: {exc}")
            self.fail_all(f"engine_error: {str(exc)[:200]}")
            return
        t_ret = time.perf_counter()
        end_ns = time.time_ns()
        if self._log is not None:
            seqs = defaultdict(int)
            k_max = 0
            for o in outs:
                entry = self._running.get(o.request_id)
                if entry is None:
                    continue
                k = len(o.outputs[0].token_ids) - max(entry[2], 1)
                if k > 0:
                    seqs[entry[0].task] += 1
                    k_max = max(k_max, k)
        # Decode tokens per task in this step, request by request. A request's
        # first token comes out of its prefill, which the policy charged at
        # admission (prompt tokens), so it is not charged again; every later
        # token is decode and is charged, also in steps where other requests
        # were prefilling (V1 mixes prefill and decode in one step, so
        # skipping whole steps that contain a prefill, as lora_fair_share did
        # on V0, would leave most decode tokens uncharged).
        decoded = defaultdict(int)     # output tokens per task (first token excluded)
        prompted = defaultdict(int)    # prompt tokens per task of prompts done in this step
        prompted2 = defaultdict(int)   # their squared lengths (step log)
        context = defaultdict(int)     # summed context of the decode tokens per task (c_kv)
        n_decoding = 0
        track = self.kv_stats and bool(outs)
        if track:
            self._out_steps += 1
        for o in outs:
            entry = self._running.get(o.request_id)
            if entry is None:
                continue
            env, admit_ns, seen = entry
            ids = o.outputs[0].token_ids
            n = len(ids)
            if track and n > seen:
                self._tok_step[o.request_id] = self._out_steps
            if seen == 0 and n > 0:
                # Its prompt ran (its last chunk did, under chunked prefill:
                # the whole prompt is counted in this step).
                prompted[env.task] += getattr(env, "n_prompt", 0) or 0
                prompted2[env.task] += (getattr(env, "n_prompt", 0) or 0) ** 2
            k = n - max(seen, 1)
            if k > 0:
                decoded[env.task] += k
                n_decoding += 1
                # Decode token j (j = max(seen,1) .. n-1) attends over the
                # prompt and the j tokens before it.
                j0 = max(seen, 1)
                context[env.task] += k * (getattr(env, "n_prompt", 0) or 0) + (j0 + n - 1) * k // 2
            entry[2] = n
            if o.finished:
                del self._running[o.request_id]
                self._kv_release(o.request_id)
                self.on_done(env, list(ids), admit_ns, end_ns)
        # Token BFQ charges the whole pass (on_step: prompt and output tokens);
        # VTC / token STFQ charge output tokens (on_decode, b = requests that
        # decoded in this step).
        on_step = getattr(self.policy, "on_step", None)
        on_decode = getattr(self.policy, "on_decode", None)
        if on_step is not None:
            if decoded or prompted:
                on_step(dict(decoded), dict(prompted), dict(context))
        elif on_decode is not None and n_decoding:
            for task, k in decoded.items():
                on_decode(task, k, n_decoding)
        if self._log is not None:
            pre_wip = self._compute_pre_wip(outs, sum(decoded.values()),
                                            sum(prompted.values()))
            self._write_step_log(t_call, t_ret, len(outs), k_max, decoded, prompted,
                                 context, seqs, prompted2, pre_wip)
        # Safety net: requests we track but the engine no longer has.
        if self._running and not outs and self.runtime.llm_num_unfinished() == 0:
            self._idle_steps += 1
            if self._idle_steps >= _LOST_AFTER_STEPS:
                envs = [e[0] for e in self._running.values()]
                for rid in list(self._running):
                    self._kv_release(rid)
                self._running.clear()
                self._idle_steps = 0
                self.on_error(envs, "lost_in_engine")
        else:
            self._idle_steps = 0

    def _compute_pre_wip(self, outs: list, decode_total: int,
                         prompted_total: int) -> defaultdict:
        """Estimate prompt tokens processed for non-final chunked-prefill requests.

        For each request in this step whose prompt has not finished yet (pre=0
        for that request because its last chunk hasn't run), estimate how many
        prompt tokens the engine processed based on the total token budget minus
        the decode and finished-prefill tokens already counted. Updates
        self._tokens_pre_done per request across steps so successive chunks
        accumulate correctly.
        """
        pre_wip: defaultdict = defaultdict(int)
        # Lazily resolve the engine's per-step token budget on first step.
        if self._token_budget is None:
            try:
                engine = self.runtime._llm_engine()
                self._token_budget = (
                    engine.scheduler_config.max_num_batched_tokens
                    if engine is not None else 0)
            except Exception:
                self._token_budget = 0
        if not self._token_budget:
            return pre_wip
        # Clean up tracking for requests that have moved past prefill (their
        # first output token appeared this step, or they finished outright).
        for rid in list(self._tokens_pre_done):
            e = self._running.get(rid)
            if e is None or e[2] > 0:   # gone or now decoding
                del self._tokens_pre_done[rid]
        # Find non-final-chunk requests in this step: appeared in outs and
        # entry[2] is still 0 (no output tokens have been produced yet).
        wip: list = []  # (rid, task, remaining_tokens)
        for o in outs:
            e = self._running.get(o.request_id)
            if e is None or e[2] != 0:
                continue
            env = e[0]
            n_prompt = getattr(env, "n_prompt", 0) or 0
            done = self._tokens_pre_done.get(o.request_id, 0)
            remaining = max(0, n_prompt - done)
            if remaining > 0:
                wip.append((o.request_id, env.task, remaining))
        if not wip:
            return pre_wip
        # Distribute the available prefill budget proportionally to remaining
        # prompt tokens across all in-flight non-final-chunk requests.
        available = max(0, self._token_budget - decode_total - prompted_total)
        total_remaining = sum(r[2] for r in wip)
        for rid, task, remaining in wip:
            chunk = min(remaining,
                        available * remaining // max(total_remaining, 1))
            pre_wip[task] += chunk
            self._tokens_pre_done[rid] = self._tokens_pre_done.get(rid, 0) + chunk
        return pre_wip

    def _write_step_log(self, t_call, t_ret, n_outs, k_max, decoded, prompted,
                        context, seqs, prompted2, pre_wip) -> None:
        try:
            unfinished = self.runtime.llm_num_unfinished()
        except Exception:
            unfinished = -1
        row = {
            "t": round(t_ret - self._log_t0, 4),
            "ts": round(time.time(), 4),
            "wait_ms": round((t_ret - t_call) * 1e3, 3),
            "gap_ms": (round((t_call - self._log_last_end) * 1e3, 3)
                       if self._log_last_end is not None else None),
            "k_max": k_max, "outs": n_outs, "unfinished": unfinished,
            "running": len(self._running), "pending": self.queues.pending_count(),
            "admitted": self._admitted,
            "dec": dict(decoded), "pre": dict(prompted), "ctx": dict(context),
            "seqs": dict(seqs), "pre2": dict(prompted2),
            "pre_wip": dict(pre_wip),
        }
        self._admitted = 0
        self._log_last_end = t_ret
        try:
            self._log.write(json.dumps(row, separators=(",", ":")) + "\n")
            if t_ret - self._log_last_flush > 1.0:    # survive a kill: lose <= 1 s
                self._log.flush()
                self._log_last_flush = t_ret
        except (OSError, ValueError):
            self._log = None

    def run_once(self) -> bool:
        """admit + step. Returns False if there was nothing to do."""
        self.maybe_snapshot()
        if not self.has_work():
            return False
        self.admit()
        self.step()
        return True

    # -- failure ---------------------------------------------------------------

    def abort_where(self, pred) -> list:
        """Abort in-flight requests whose envelope matches pred (their KV
        blocks are freed); return their envelopes. No callback is made."""
        rids = [rid for rid, e in self._running.items() if pred(e[0])]
        if rids:
            try:
                self.runtime.llm_abort(rids)
            except Exception as exc:
                print(f"[{self.name}] abort error: {exc}")
        for rid in rids:
            self._kv_release(rid)
        return [self._running.pop(rid)[0] for rid in rids]

    def fail_all(self, why: str) -> None:
        envs = self.abort_where(lambda env: True)
        if envs:
            self.on_error(envs, why)
