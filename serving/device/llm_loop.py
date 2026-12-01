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

The loop does not own a thread. Shared mode runs it in a thread of its own
(runtime.VLLMRuntime); process mode runs it as the backbone process's main
loop (backbone_proc.py), fed from the lanes' slots. Requests are
RequestEnvelopes in a TenantQueues; how a request's prompt ids are read
(prompt_of) and where results go (on_done / on_error) is the caller's.
"""
from __future__ import annotations

import time
from collections import defaultdict

# A request the engine stops reporting for this many consecutive steps while
# it has nothing unfinished is lost (should not happen): fail it, don't hang.
_LOST_AFTER_STEPS = 200


class LLMStepLoop:

    def __init__(self, runtime, policy, queues, max_running: int, queue_k: int,
                 prompt_of, on_done, on_error, name: str = "LLMStepLoop",
                 image_of=None):
        """
        runtime    VLLMRuntime loaded with engine="step" (llm_add, llm_step, ...)
        policy     a scheduler.py policy; on_step or on_decode is called if it has one
        queues     TenantQueues of RequestEnvelopes (task, n_prompt attribute)
        prompt_of  env -> prompt token ids (list of int)
        on_done    (env, token_ids, admit_ns, end_ns) for a finished request
        on_error   (envs, why) for requests that failed
        image_of   env -> the request's image (VLM backbones), or None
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
        print(f"[{name}] policy={type(policy).__name__} max_running={self.max_running} "
              f"queue_k={self.queue_k}")

    # -- state ---------------------------------------------------------------

    def has_work(self) -> bool:
        return bool(self._running) or self.queues.pending_count() > 0

    def n_running(self) -> int:
        return len(self._running)

    # -- one iteration ---------------------------------------------------------

    def admit(self) -> None:
        """Top the engine up to max_running + queue_k, in policy order."""
        room = self.max_running + self.queue_k - self.runtime.llm_num_unfinished()
        while room > 0 and self.queues.pending_count() > 0:
            picked = self.queues.select_batch(self.policy, room)
            if not picked:
                return
            for env in picked:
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
                    continue
                self._running[rid] = [env, time.time_ns(), 0]
            room -= len(picked)

    def step(self) -> None:
        """One engine step, if anything is in flight."""
        if not self._running:
            return
        try:
            outs = self.runtime.llm_step()
        except Exception as exc:
            print(f"[{self.name}] Engine step error: {exc}")
            self.fail_all(f"engine_error: {str(exc)[:200]}")
            return
        end_ns = time.time_ns()
        # Decode tokens per task in this step, request by request. A request's
        # first token comes out of its prefill, which the policy charged at
        # admission (prompt tokens), so it is not charged again; every later
        # token is decode and is charged, also in steps where other requests
        # were prefilling (V1 mixes prefill and decode in one step, so
        # skipping whole steps that contain a prefill, as lora_fair_share did
        # on V0, would leave most decode tokens uncharged).
        decoded = defaultdict(int)     # output tokens per task (first token excluded)
        prompted = defaultdict(int)    # prompt tokens per task of prompts done in this step
        n_decoding = 0
        for o in outs:
            entry = self._running.get(o.request_id)
            if entry is None:
                continue
            env, admit_ns, seen = entry
            ids = o.outputs[0].token_ids
            n = len(ids)
            if seen == 0 and n > 0:
                # Its prompt ran (its last chunk did, under chunked prefill:
                # the whole prompt is counted in this step).
                prompted[env.task] += getattr(env, "n_prompt", 0) or 0
            k = n - max(seen, 1)
            if k > 0:
                decoded[env.task] += k
                n_decoding += 1
            entry[2] = n
            if o.finished:
                del self._running[o.request_id]
                self.on_done(env, list(ids), admit_ns, end_ns)
        # Token BFQ charges the whole pass (on_step: prompt and output tokens);
        # VTC / token STFQ charge output tokens (on_decode, b = requests that
        # decoded in this step).
        on_step = getattr(self.policy, "on_step", None)
        on_decode = getattr(self.policy, "on_decode", None)
        if on_step is not None:
            if decoded or prompted:
                on_step(dict(decoded), dict(prompted))
        elif on_decode is not None and n_decoding:
            for task, k in decoded.items():
                on_decode(task, k, n_decoding)
        # Safety net: requests we track but the engine no longer has.
        if self._running and not outs and self.runtime.llm_num_unfinished() == 0:
            self._idle_steps += 1
            if self._idle_steps >= _LOST_AFTER_STEPS:
                envs = [e[0] for e in self._running.values()]
                self._running.clear()
                self._idle_steps = 0
                self.on_error(envs, "lost_in_engine")
        else:
            self._idle_steps = 0

    def run_once(self) -> bool:
        """admit + step. Returns False if there was nothing to do."""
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
        return [self._running.pop(rid)[0] for rid in rids]

    def fail_all(self, why: str) -> None:
        envs = self.abort_where(lambda env: True)
        if envs:
            self.on_error(envs, why)
