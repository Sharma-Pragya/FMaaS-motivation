#!/usr/bin/env bash
# fair_share/llm_real — FMVisor with FCFS, VTC and BFQ on real LLM request
# sizes (Azure LLM inference trace 2023, data/azure2023/), Qwen2.5-3B.
#
# Two tenants qwenA (A) and qwenB (B) share one FMVisor server. Each request's
# prompt and output length is drawn from an Azure service (run.py); arrivals
# are Poisson at a constant rate above the tenant's fair share, so both stay
# backlogged and the policy decides the split. CASE picks the tenants:
#
#   CASE         A                           B                           shows
#   same         conversation, rank-8 LoRA   conversation, rank-8 LoRA   same costs: BFQ ~ VTC
#   adapter      conversation, rank-8 LoRA   conversation, plain model   adapter cost a_i (rank 8)
#   adapter_r64  conversation, rank-64 LoRA  conversation, plain model   adapter cost a_i (rank 64)
#   adapter_r256 conversation, rank-256 LoRA conversation, plain model   adapter cost a_i (rank 256)
#   shapes       code, rank-8 LoRA           conversation, rank-8 LoRA   request shapes (prompt vs decode)
#
# Steps:
#   2  bash profile_server.sh             -> <gpu>/server_profile/costs.json (costs
#        measured through this same server; the offline profile.sh is the fallback)
#   3  CONDITIONS=alone bash run.sh       -> <gpu>/<case>/alone/alone_{qwenA,qwenB}
#        each tenant alone at ALONE_RPS (saturating): its capacity, the
#        ground truth of GPU-time fairness (never used by BFQ)
#   5  bash run.sh                        -> <gpu>/<case>/seed<SEED>/{fmvisor_fcfs,
#        fmvisor_vtc_1_1, fmvisor_1_1}; one rate for both, RATE_FRAC x the mean alone
#        capacity of the two (step 4), unless RPS_A / RPS_B are given
#   6  python plot.py --results <gpu>/<case>/seed<SEED>
#
# Arms (one server each, process isolation, GPU staging, --vllm-driver step):
#   fmvisor_fcfs           fifo
#   fmvisor_vtc_<a>_<b>    vtc (prompt 1, output 2 per token)
#   fmvisor_own_<a>_<b>    bfq, BFQ_ADAPTER_PASS=own: an adapter tenant pays its own tokens'
#                          share of the adapter's cost per pass (as alone), not all of it
#   fmvisor_<a>_<b>        bfq: costs of BFQ_LORA_CONFIG from BFQ_PROFILE (c0, c_p,
#                          c_d, c_kv, c_pq), adapter costs (a_p:a_d:a_s) from costs.json
#   alone_<task>           fifo, that tenant only
# <a>_<b> is w_A:w_B, passed as --task-rates (w = 1/rps). Finished arms
# (latencies.csv present) are skipped.
#
# Run (from anywhere):
#   CASE=adapter_r64 CONDITIONS=alone bash experiments/fair_share/llm_real/run.sh
#   CASE=adapter_r64 bash experiments/fair_share/llm_real/run.sh
#   CASE=adapter_r64 SEED=8 bash experiments/fair_share/llm_real/run.sh
#
# Environment (optional):
#   CASE same|adapter|adapter_r64|shapes      SERVICES, ADAPTERS override the case
#   CONDITIONS alone,fmvisor_fcfs,fmvisor_vtc,fmvisor (+ fmvisor_own)   WEIGHT_RATIOS 1:1
#   RPS_A, RPS_B (unset = RATE_FRAC x mean alone capacity, both)  RATE_FRAC 0.7
#   ALONE_RPS 20   ALONE_SEED 7   DURATION 180   MAX_PROMPT 4096   MAX_OUTPUT 1024   SEED 7
#   MAX_MODEL_LEN 5200   MAX_NUM_SEQS (vLLM's 256)   GPU_MEM_UTIL 0.85
#   MAX_LORA_RANK (64 for adapter_r64, 256 for adapter_r256, else 8)
#   FM_SLOTS (2 x MAX_NUM_SEQS)   FM_BACKLOG_CAP 102400   FM_MAX_PROMPT_LEN 4200
#   BFQ_PROFILE <gpu>/server_profile/costs.json if present, else <gpu>/profile/raw.jsonl
#   BFQ_LORA_CONFIG (B for adapter cases: the plain backbone; else C: rank-8)
#   BFQ_ADAPTER_MS ("task=a_p:a_d:a_s" or "task=ms"; default for adapter cases:
#     qwenA's from the profile's costs.json)   BFQ_CKV_MS (unset = fitted from the profile)
#   VLLM_ENGINE v1   VLLM_V1_MP 1   VLLM_PREFIX_CACHING off   LLM_QUEUE_K 1
#   STEP_LOG 0 (1: per-step timing log of the server loop; analyze_steps.py reads it)
#   WARMUP_BURST_SECS 15   DEVICE_STARTUP_WAIT 300   DEPLOY_TIMEOUT 1800
#   GPU_TAG (default from nvidia-smi, gpu_tag.sh)   CONDA_ENV fmtk-bw
#   CUDA_DEVICE cuda:0   DEVICE_PORT 8000

set -euo pipefail

SERVING_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$SERVING_DIR"
EXP="experiments/fair_share/llm_real"

# Environment, server/engine settings, start_device / stop_devices: shared
# with profile_server.sh, so the profile and the arms run the same server.
source "$SERVING_DIR/$EXP/server_lib.sh"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CASE="${CASE:-same}"
TASK_A=qwenA; TASK_B=qwenB
case "$CASE" in
    plain)       D_SERVICES="$TASK_A=conversation,$TASK_B=conversation"; D_ADAPTERS="$TASK_A=none,$TASK_B=none";      D_RANK=8;  D_CFG=B ;;
    same)        D_SERVICES="$TASK_A=conversation,$TASK_B=conversation"; D_ADAPTERS="$TASK_A=qwenA,$TASK_B=qwenB";   D_RANK=8;  D_CFG=C ;;
    adapter)     D_SERVICES="$TASK_A=conversation,$TASK_B=conversation"; D_ADAPTERS="$TASK_A=qwenA,$TASK_B=none";    D_RANK=8;  D_CFG=B ;;
    adapter_r64) D_SERVICES="$TASK_A=conversation,$TASK_B=conversation"; D_ADAPTERS="$TASK_A=qwenA_r64,$TASK_B=none"; D_RANK=64; D_CFG=B ;;
    adapter_r256) D_SERVICES="$TASK_A=conversation,$TASK_B=conversation"; D_ADAPTERS="$TASK_A=qwenA_r256,$TASK_B=none"; D_RANK=256; D_CFG=B256 ;;
    shapes)      D_SERVICES="$TASK_A=code,$TASK_B=conversation";         D_ADAPTERS="$TASK_A=qwenA,$TASK_B=qwenB";   D_RANK=8;  D_CFG=C ;;
    *) echo "ERROR: CASE must be plain, same, adapter, adapter_r64, adapter_r256 or shapes" >&2; exit 1 ;;
esac
SERVICES="${SERVICES:-$D_SERVICES}"
ADAPTERS="${ADAPTERS:-$D_ADAPTERS}"

WEIGHT_RATIOS="${WEIGHT_RATIOS:-1:1}"
CONDITIONS="${CONDITIONS:-alone,fmvisor_fcfs,fmvisor_vtc,fmvisor}"
RATE_FRAC="${RATE_FRAC:-0.7}"
ALONE_RPS="${ALONE_RPS:-20}"
ALONE_SEED="${ALONE_SEED:-7}"
DURATION="${DURATION:-180}"
MAX_PROMPT="${MAX_PROMPT:-4096}"
MAX_OUTPUT="${MAX_OUTPUT:-1024}"
SEED="${SEED:-7}"

MAX_LORA_RANK="${MAX_LORA_RANK:-$D_RANK}"
WARMUP_BURST_SECS="${WARMUP_BURST_SECS:-15}"

# Results: <gpu>/<case>/alone (step 3, one seed) and <gpu>/<case>/seed<SEED> (arms).
CASE_DIR="${CASE_DIR:-$EXP/$GPU_TAG/$CASE}"
ALONE_BASE="$CASE_DIR/alone"
RESULTS_BASE="${RESULTS_BASE:-$CASE_DIR/seed$SEED}"

IFS=',' read -ra COND_LIST <<< "$CONDITIONS"
IFS=',' read -ra RATIO_LIST <<< "$WEIGHT_RATIOS"
want() { local c; for c in "${COND_LIST[@]}"; do [[ "$c" == "$1" ]] && return 0; done; return 1; }
want_arms() { want fmvisor_fcfs || want fmvisor_vtc || want fmvisor || want fmvisor_own || want fmvisor_prop; }

# BFQ costs (step 2): this GPU's server profile (profile_server.sh ->
# server_profile/costs.json) if there is one, else the offline profile
# (profile.sh -> profile/raw.jsonl, a_i from profile/costs.json).
SERVER_COSTS="$EXP/$GPU_TAG/server_profile/costs.json"
if [[ -f "$SERVING_DIR/$SERVER_COSTS" ]]; then PROFILE_DIR="$EXP/$GPU_TAG/server_profile"; D_PROFILE="$SERVER_COSTS"
else PROFILE_DIR="$EXP/$GPU_TAG/profile"; D_PROFILE="$PROFILE_DIR/raw.jsonl"; fi
BFQ_PROFILE="${BFQ_PROFILE:-$D_PROFILE}"
_resolved=()
IFS=',' read -ra _profiles <<< "$BFQ_PROFILE"
for _p in "${_profiles[@]}"; do
    [[ "$_p" = /* ]] || _p="$SERVING_DIR/$_p"
    _resolved+=("$_p")
done
BFQ_PROFILE="$(IFS=','; echo "${_resolved[*]}")"
BFQ_LORA_CONFIG="${BFQ_LORA_CONFIG:-$D_CFG}"
BFQ_CKV_MS="${BFQ_CKV_MS:-}"
if want fmvisor || want fmvisor_own || want fmvisor_prop; then
    for _p in "${_resolved[@]}"; do
        [[ -f "$_p" ]] || { echo "ERROR: BFQ_PROFILE not found: $_p (run profile_server.sh first)" >&2; exit 1; }
    done
    if [[ -z "${BFQ_ADAPTER_MS:-}" && "$CASE" == adapter* ]]; then
        case "$CASE" in adapter_r64) _rank=r64 ;; adapter_r256) _rank=r256 ;; *) _rank=r8 ;; esac
        _costs="$SERVING_DIR/$PROFILE_DIR/costs.json"
        [[ -f "$_costs" ]] || { echo "ERROR: $_costs not found (run profile_server.sh, or set BFQ_ADAPTER_MS)" >&2; exit 1; }
        # server profile: "a_p:a_d:a_s" (bfq_adapter); offline profile: one a_i (adapter_ms)
        _ai=$($PYTHON -c "import json; c=json.load(open('$_costs')); print(c['bfq_adapter']['$_rank'] if 'bfq_adapter' in c else c['adapter_ms']['$_rank'])" | tail -1)
        BFQ_ADAPTER_MS="$TASK_A=$_ai"
    fi
fi
BFQ_ADAPTER_MS="${BFQ_ADAPTER_MS:-}"
client() {   # client EXP_DIR LABEL [extra args]
    local dir="$1" label="$2"; shift 2
    $PYTHON -u "$EXP/run.py" --device-url "localhost:${DEVICE_PORT}" --backbone "$BACKBONE" \
        --tasks "$TASK_A,$TASK_B" --services "$SERVICES" --adapters "$ADAPTERS" \
        --duration "$DURATION" --max-prompt "$MAX_PROMPT" --max-output "$MAX_OUTPUT" --seed "$SEED" \
        --warmup-burst-secs "$WARMUP_BURST_SECS" --deploy-timeout "$DEPLOY_TIMEOUT" \
        --condition "$label" --exp-dir "$dir" "$@"
}

write_config() {   # write_config DIR RATES
    local dir="$1" rates="$2"
    mkdir -p "$dir"
    {
        [[ -s "$dir/config.txt" ]] && printf '\n----------------------------------------------------------------\n'
        echo "Experiment config - $(date)"
        echo "GPU: $GPU_TAG ($(nvidia-smi -i "${CUDA_DEVICE##*:}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1))"
        echo "Case: $CASE   services: $SERVICES   adapters: $ADAPTERS"
        echo "Backbone: $BACKBONE   rates: $rates"
        echo "Duration ${DURATION}s   caps prompt<=$MAX_PROMPT output<=$MAX_OUTPUT   seed $SEED"
        echo "Conditions: $CONDITIONS   weight ratios (A:B): $WEIGHT_RATIOS"
        echo "vLLM $VLLM_ENGINE max_model_len $MAX_MODEL_LEN max_num_seqs ${MAX_NUM_SEQS:-256} gpu_mem $GPU_MEM_UTIL max_lora_rank $MAX_LORA_RANK"
        echo "FMVisor: slots/task $FM_SLOTS backlog $FM_BACKLOG_CAP max prompt $FM_MAX_PROMPT_LEN"
        echo "BFQ profile: $BFQ_PROFILE (config $BFQ_LORA_CONFIG)  adapter ms: ${BFQ_ADAPTER_MS:-none}  c_kv ms: ${BFQ_CKV_MS:-profile}"
        echo "Results base: $dir"
    } | tee -a "$dir/config.txt"
}

run_arm() {   # run_arm BASE RUN_NAME LABEL SCHED RATES [client args]
    local base="$1" name="$2" label="$3" sched="$4" rates="$5"; shift 5
    printf '\n================================================================\n  %s (%s: %s, rates %s)\n================================================================\n' \
        "$name" "$label" "$sched" "$rates"
    if [[ -f "$base/$name/latencies.csv" ]]; then echo "[run.sh] Skipping $name — results exist"; return 0; fi
    mkdir -p "$base/logs"
    stop_devices
    if ! start_device "$sched" "$rates" "$base/logs/device_${name}.log"; then
        echo "[run.sh] FAILURE: $name did not start" >&2; stop_devices; return 0
    fi
    client "$base/$name" "$label" --trace-file "$base/trace.json" "$@" \
        || echo "[run.sh] WARNING: client failed for $name"
    stop_devices
}

# ---------------------------------------------------------------------------
# Step 3: each tenant alone, saturated (own trace at ALONE_RPS, seed ALONE_SEED)
# ---------------------------------------------------------------------------
if want alone; then
    _rps="$TASK_A=$ALONE_RPS,$TASK_B=$ALONE_RPS"
    write_config "$ALONE_BASE" "$_rps (alone)"
    SEED_SAVE="$SEED"; SEED="$ALONE_SEED"
    run_arm "$ALONE_BASE" "alone_$TASK_A" "Alone-A" fifo "$TASK_A:1,$TASK_B:1" --rps "$_rps" --only-task "$TASK_A"
    run_arm "$ALONE_BASE" "alone_$TASK_B" "Alone-B" fifo "$TASK_A:1,$TASK_B:1" --rps "$_rps" --only-task "$TASK_B"
    SEED="$SEED_SAVE"
fi
want_arms || { echo ""; echo "[run.sh] Done. Results in $CASE_DIR"; exit 0; }

# ---------------------------------------------------------------------------
# Step 4: rates, one for both tenants: RATE_FRAC x mean alone capacity (unless given)
# ---------------------------------------------------------------------------
if [[ -z "${RPS_A:-}" || -z "${RPS_B:-}" ]]; then
    read -r CAP_A CAP_B < <($PYTHON - "$ALONE_BASE" "$TASK_A" "$TASK_B" "$DURATION" <<'EOF' | tail -1
import csv, sys
from pathlib import Path
base, ta, tb, dur = Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
lo, hi = dur / 3, dur
caps = []
for t in (ta, tb):
    f = base / f"alone_{t}" / "requests.csv"
    if not f.exists():
        sys.exit(f"ERROR: {f} missing: run CONDITIONS=alone first (or give RPS_A, RPS_B)")
    rows = [r for r in csv.DictReader(f.open()) if r["task"] == t]
    done = [float(r["send_s"]) + float(r["latency_ms"]) / 1e3 for r in rows if r["status"] == "ok"]
    served = sum(lo <= d < hi for d in done) / (hi - lo)
    if served >= 0.95 * len(rows) / dur:
        sys.exit(f"ERROR: alone_{t} not saturated (served {served:.2f} rps of {len(rows) / dur:.2f}): raise ALONE_RPS")
    caps.append(served)
print(f"{caps[0]:.3f} {caps[1]:.3f}")
EOF
    )
    [[ -n "${CAP_B:-}" ]] || exit 1
    # The same rate for both tenants (so FCFS splits requests 1:1, like VTC):
    # RATE_FRAC x the mean of the two alone capacities. Each must stay above
    # its fair share (about half its alone capacity) to remain backlogged.
    _rate=$(awk -v a="$CAP_A" -v b="$CAP_B" -v f="$RATE_FRAC" 'BEGIN{printf "%.2f", f*(a+b)/2}')
    RPS_A="${RPS_A:-$_rate}"
    RPS_B="${RPS_B:-$_rate}"
    echo "[run.sh] alone capacity A=$CAP_A B=$CAP_B rps -> rate $RPS_A each (x$RATE_FRAC of the mean)"
    awk -v r="$_rate" -v a="$CAP_A" -v b="$CAP_B" 'BEGIN{ if (r < 0.6*a || r < 0.6*b)
        print "[run.sh] WARNING: rate below 0.6 x a tenant alone capacity: it may not stay backlogged; raise RATE_FRAC" }'
fi
RPS="$TASK_A=$RPS_A,$TASK_B=$RPS_B"
write_config "$RESULTS_BASE" "$RPS (alone capacity A=${CAP_A:-?} B=${CAP_B:-?} rps, x$RATE_FRAC)"

# ---------------------------------------------------------------------------
# Step 5: policy arms
# ---------------------------------------------------------------------------
if want fmvisor_fcfs; then run_arm "$RESULTS_BASE" fmvisor_fcfs FMVisor-FCFS fifo "$TASK_A:1,$TASK_B:1" --rps "$RPS"; fi
for ratio in "${RATIO_LIST[@]}"; do
    WA="${ratio%%:*}"; WB="${ratio##*:}"; tag="${WA}_${WB}"
    rates="$TASK_A:$WB,$TASK_B:$WA"          # w = 1/rps
    if want fmvisor_vtc; then run_arm "$RESULTS_BASE" "fmvisor_vtc_$tag" FMVisor-VTC vtc "$rates" --rps "$RPS"; fi
    if want fmvisor;     then run_arm "$RESULTS_BASE" "fmvisor_$tag"     FMVisor-BFQ bfq "$rates" --rps "$RPS"; fi
    if want fmvisor_own; then
        BFQ_ADAPTER_PASS=own run_arm "$RESULTS_BASE" "fmvisor_own_$tag" FMVisor-BFQ-own bfq "$rates" --rps "$RPS"
    fi
    if want fmvisor_prop; then
        BFQ_ADAPTER_PASS=proportional run_arm "$RESULTS_BASE" "fmvisor_prop_$tag" FMVisor-BFQ-prop bfq "$rates" --rps "$RPS"
    fi
done

echo ""
echo "[run.sh] Done. Results in $RESULTS_BASE"
