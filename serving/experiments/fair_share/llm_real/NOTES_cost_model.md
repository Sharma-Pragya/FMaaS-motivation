# Handoff: why BFQ's LLM cost model misses ~20–25% of step time

For: a Claude Code session on the GPU machine (RTX PRO 4500 Blackwell), started in
`serving/`. Goal: find out **why the token cost model under-explains real
traffic**, confirm or reject the leading hypothesis with measurements, and
propose a fix. **Report findings and proposed changes before editing anything
under `device/`, or any existing script.** New scratch scripts and new result
dirs are fine. Don't delete results.

## Setup

- Repo: `/NFS/FMaaS-motivation/serving` (run everything from here).
- Python: `conda run --no-capture-output -n fmtk-bw python ...` (Python 3.10, vLLM 0.10.0, V1 engine).
  The system `python3` is 3.8 and can't import `device/scheduler.py`.
- GPU: `cuda:0`. The FMVisor server runs on port 8000; `server_lib.sh` starts and stops it.
  Kill leftovers with `pkill -f "[d]evice/main.py"`.
- Model: Qwen2.5-3B-Instruct. Adapters in `/NFS/FMTK/models/llm/finetuned/`
  (`qwenA_r64`, `qwenA_r256`: all 7 linear layers, alpha = 2r).
- Always use these engine settings (as the experiments do): `MAX_NUM_SEQS=128 FM_SLOTS=512`,
  prefix caching off, `max_num_batched_tokens` 2048 (vLLM default), chunked prefill,
  `--llm-queue-k 1`, `--ignore-eos`. vLLM picks the FlashAttention backend
  (FlashInfer is not installed).

## What the cost model is

BFQ (`device/scheduler.py`, `LLMTokenCostModel` and `TokenBFQPolicy`) charges each
server step:

```
step ms = c0 (if the step has tokens) + c_d·decode tokens + c_kv·decode context
        + c_p·prompt tokens + c_pq·Σ prompt_len²
```

Plus adapter extras a_p (per prompt token), a_d (per decode token) and a_s (per step
with LoRA work). The costs come from a **server profile**:

- `experiments/fair_share/llm_real/profile_server.sh` starts the FMVisor server (FCFS,
  step log on).
- `profile_server.py` drives it through 10 fixed-size closed-loop points:
  - `dec16..256`: L=64, O=256;
  - `ctx1024/2048/4096`: O=128, 64 in flight;
  - `pre512/1536/3072`: O=16.
- `fit_server_profile.py` fits the formula on windows of 10 step-log rows (non-negative
  least squares, relative error) and writes `rtxpro4500/server_profile/costs.json`.
- Configs:
  - B: plain model on a rank-64 engine;
  - C: rank-8;
  - D: rank-64;
  - E: half D, half plain;
  - B256, D256, E256: the same on a rank-256 engine.

**Step log** (`FMVISOR_STEP_LOG`, written by `device/llm_loop.py`): one JSON row per
loop iteration (one engine step) with:

- `wait_ms`, `gap_ms`: time blocked in `llm_step`, and the loop's own work;
- per task `dec` (decode tokens), `pre` (prompt tokens of prompts **finished** in this
  step), `ctx` (summed decode context), `pre2` (Σ prompt_len²);
- `unfinished` (requests in the engine), `pending` (the policy's queue), `ts` (wall clock).

A long prompt is split into chunks across steps, but its tokens are counted only in
the step where its last chunk runs. So steps with a non-final chunk show `pre = {}`
but take about 150–180 ms.

## The problem (measured)

`analyze_steps.py` applies the costs to real traffic: each tenant alone, Azure
conversation sizes, engine full at 128.

| | measured A/B cost per token | model A/B | model explains |
|---|---|---|---|
| rank 64 (`adapter_r64_diag/alone`) | 1.130 | 1.142 | ~77% of wall time |
| rank 256 (`adapter_r256/alone`) | 1.346 | 1.423 | 76–80% |

The missing time is about the same per token for both tenants (27–30 µs/token). A
missing cost that both tenants pay inflates the adapter's *relative* cost, so BFQ
overcharges the adapter tenant and overcorrects. At rank 256, BFQ's charge is A/B =
1.50–1.64 vs the true 1.35.

```
conda run -n fmtk-bw python experiments/fair_share/llm_real/analyze_steps.py \
  --profile experiments/fair_share/llm_real/rtxpro4500/server_profile/costs.json \
  --run A:D256=experiments/fair_share/llm_real/rtxpro4500/adapter_r256/alone/logs/device_alone_qwenA.steps.jsonl \
  --run B:B256=experiments/fair_share/llm_real/rtxpro4500/adapter_r256/alone/logs/device_alone_qwenB.steps.jsonl
```

### Where the missing time is (rank-256 alone B, 5,772 steps)

- **Decode-only steps** (about 51%): median 25.5 ms, model 28.5. Fine (the model is
  slightly high).
- **Steps that run a prompt chunk** (finished or not): 120–180 ms, model about 85.
  Effective prompt cost about 0.087 ms/token in real traffic vs about 0.055 in the
  profile's prefill points.
- **GPU slowdown under sustained load:** the effective prompt cost rises only from
  0.079 to 0.087 over the 480 s run, and the profile points show no drift. So this is
  at most about 10% of the gap. Not checked with nvidia-smi yet.
- **Engine settings are identical** in the profile and the real runs (prefix caching
  off, budget 2048, FlashAttention, chunked prefill). `n_prompt` is the real token
  count in both.

### Leading hypothesis (not yet confirmed)

Fitting the formula **on the real alone steps**, with the context cost split by step
type:

| per context token | B plain | A rank-256 |
|---|---|---|
| steps that only decode | 0.00015 ms | 0.00014 ms |
| **steps that also run a prompt chunk** | **0.00058 ms** | **0.00051 ms** |
| the profile's single c_kv | 0.000088 ms | |

Here "steps with a prompt" means `pre > 0` or `wait_ms > 60`. This regression is
collinear: treat the numbers as indicative.

So in mixed steps (about 127 decodes at ~1,200 context, plus a prompt chunk), decode
attention seems to cost about 4× more. One possibility is that vLLM V1's FlashAttention
runs mixed batches through one varlen kernel and the decodes lose the decode-only path.
The profile never has this regime:

- prefill points carry 10–50 decodes with short contexts;
- context points carry 32–64 decodes;
- decode points carry no prompts.

So the fit learns a c_kv dominated by cheap decode-only steps.

## What to check (in order; keep each run short)

1. **Confirm the mixed-step penalty directly.** Write a small script (new file) that
   drives the FMVisor server, or a plain `vllm.LLMEngine` with the same settings, with:
   - (a) about 120 long-running decodes at context ~1,000–2,000, no new prompts;
   - (b) the same, plus a steady trickle of prompts (~1,000 tokens, O=1);
   - (c) prompts only.

   Compare step times: is (b) − (a) much larger than (c)'s cost for the same prompt
   tokens? Vary the decode context (500 / 1,000 / 2,000) to see whether the extra time
   scales with context (penalty on attention) or with decode count.
2. **Is it the attention backend?** Repeat 1(b) with `VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1`
   (and any other V1 backend that works on sm_120). Record the FlashAttention version
   vLLM uses on Blackwell.
3. **GPU clocks and power** during a sustained run (e.g. 2 min of 1(b)):
   `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active --format=csv -lms 500`.
   Is the SM clock lower than during a 15 s profile point?
4. **Other unmodelled costs** in prompt steps: chunk continuation (a later chunk attends
   to the earlier chunks' KV), several prompts per step, the `gap_ms` loop work when
   many requests finish. Check whether any of these explain the residual after 1.
5. **Proposed fix, to validate (propose it; don't apply it to `device/` without asking):**
   - **(a)** Add realistic profile points to `profile_server.py`: Azure conversation sizes
     (`run.py`'s `load_service` / `draw_sizes`), closed loop at 128 in flight. Refit, then
     rerun `analyze_steps.py`. Targets: model A/B within ~1–2% of measured (1.346 for
     rank 256, 1.10–1.13 for rank 64), and model ≥ ~95% of wall time.
   - **(b)** If the penalty depends on whether a prompt is in the step, say whether
     `llm_loop.py` can tell that per step (it sees a prompt only when it finishes), and
     whether an extra term is worth it vs. averaging it into c_kv.

## Useful files

| file | what |
|---|---|
| `device/scheduler.py` | `LLMTokenCostModel` (`from_costs_json`, `prompt_ms`), `TokenBFQPolicy.on_step` / `select` |
| `device/llm_loop.py` | the step loop, the step log, and how prompt/decode/context are counted |
| `experiments/fair_share/llm_real/profile_server.{sh,py}` | the profile (POINTS list in the .py) |
| `experiments/fair_share/llm_real/fit_server_profile.py` | the fit; prints per-point error, the mixed (E) check, adapter costs |
| `experiments/fair_share/llm_real/analyze_steps.py` | applies costs to a real run's step log |
| `experiments/fair_share/llm_real/server_lib.sh` | `start_device` (same server as the experiments) |
| `experiments/fair_share/llm_real/run.py` | Azure sizes (`load_service`, `draw_sizes`), `PromptBuilder`, `deploy` |
| `rtxpro4500/server_profile/<cfg>/` | `device.steps.jsonl`, `points.json` per config |
| `rtxpro4500/adapter_r256/alone/logs/*.steps.jsonl` | real traffic, each tenant alone (rank-256 engine) |
| `rtxpro4500/adapter_r256/seed7/logs/*.steps.jsonl` | real traffic, both tenants (FCFS, VTC) |

All paths after the first rows are under `experiments/fair_share/llm_real/`.

## What to report back

- Confirmed or rejected: the mixed-step penalty, with step times for 1(a), 1(b), 1(c)
  and how the penalty scales with context.
- Backend and clock findings (2, 3).
- How much of the 20–25% gap each cause explains.
- The proposed change to the profile and/or cost model, and the `analyze_steps.py`
  result with it (A/B ratio and % of wall time explained, for rank 64 and rank 256).
