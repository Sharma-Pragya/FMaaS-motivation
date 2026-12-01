#!/usr/bin/env bash
# fair_share/llm_real — FMVisor with FCFS, VTC and BFQ on real LLM request
# sizes (Azure LLM inference trace 2023, data/azure2023/), Qwen2.5-3B.
#
# Two tenants qwenA (A) and qwenB (B) share one FMVisor server. Each request's
# prompt and output length is drawn from an Azure service (run.py); arrivals
# are Poisson at a constant rate that overloads the server, so both tenants
# stay backlogged and the policy decides the split. CASE picks the tenants:
#
#   CASE      A                          B                          shows
#   same      conversation, rank-8 LoRA  conversation, rank-8 LoRA  same distribution: BFQ ~ VTC
#   adapter   conversation, rank-8 LoRA  conversation, plain model  adapter cost (a_i)
#   shapes    code, rank-8 LoRA          conversation, rank-8 LoRA  request shapes
#
# Arms (one server each, process isolation, GPU staging, --vllm-driver step):
#   fmvisor_fcfs           fifo
#   fmvisor_vtc_<a>_<b>    vtc (prompt 1, output 2 per token)
#   fmvisor_<a>_<b>        bfq (profiled costs, BFQ_PROFILE; adapter costs BFQ_ADAPTER_MS)
#   alone_<task>           fifo, that tenant only, same trace and sizes: its
#                          throughput alone, the baseline of GPU-time fairness
# <a>_<b> is w_A:w_B, passed as --task-rates (w = 1/rps).
#
# Rates: a capacity probe (closed loop, PROBE_CONCURRENCY in flight, real sizes
# of the case) runs first unless RPS_A/RPS_B are given; each tenant then sends
# RPS_FRAC x capacity (default 0.85, together 1.7x: overloaded). The trace and
# the sizes drawn (trace.json, sizes.json) are made once and replayed by every
# arm. Finished arms (latencies.csv present) are skipped.
#
# Run (from anywhere):
#   CASE=same bash experiments/fair_share/llm_real/run.sh
#
# Environment (optional):
#   CASE same|adapter|shapes          SERVICES, ADAPTERS override the case
#   WEIGHT_RATIOS 1:1                 CONDITIONS fmvisor_fcfs,fmvisor_vtc,fmvisor,alone
#   RPS_A, RPS_B (unset = probe)      RPS_FRAC 0.85   PROBE_SECS 60   PROBE_CONCURRENCY 256
#   DURATION 180   MAX_PROMPT 4096   MAX_OUTPUT 1024   SEED 7
#   MAX_MODEL_LEN 5200   MAX_NUM_SEQS (vLLM's 256)   GPU_MEM_UTIL 0.85   MAX_LORA_RANK 8
#   FM_SLOTS (2 x MAX_NUM_SEQS)   FM_BACKLOG_CAP 102400   FM_MAX_PROMPT_LEN 4200
#   BFQ_PROFILE experiments/lora_cost_attribution/results_l40s_r8/raw.jsonl
#   BFQ_LORA_CONFIG C   BFQ_ADAPTER_MS ("task=ms,..." per-token adapter cost, a_i)
#   VLLM_ENGINE v1   VLLM_V1_MP 1   VLLM_PREFIX_CACHING off   LLM_QUEUE_K 1
#   WARMUP_BURST_SECS 15   DEVICE_STARTUP_WAIT 300   DEPLOY_TIMEOUT 1800
#   RESULTS_BASE experiments/fair_share/llm_real/results_<gpu>_<case>
#   CONDA_ENV fmtk-bw   CUDA_DEVICE cuda:0   DEVICE_PORT 8000

set -euo pipefail

SERVING_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$SERVING_DIR"
EXP="experiments/fair_share/llm_real"

FMTK_DIR="${FMTK_DIR:-../../FMTK}"
FMAAS_DIR="${FMAAS_DIR:-..}"
if [[ ! "$FMTK_DIR" = /* ]]; then
    if [[ -d "$SERVING_DIR/$FMTK_DIR" ]]; then FMTK_DIR="$SERVING_DIR/$FMTK_DIR"
    elif [[ -d "$(dirname "$SERVING_DIR")/../FMTK" ]]; then FMTK_DIR="$(cd "$(dirname "$SERVING_DIR")/../FMTK" && pwd)"; fi
fi
if [[ ! "$FMAAS_DIR" = /* ]]; then
    if [[ -d "$SERVING_DIR/$FMAAS_DIR" ]]; then FMAAS_DIR="$SERVING_DIR/$FMAAS_DIR"
    elif [[ -d "$(dirname "$SERVING_DIR")" ]]; then FMAAS_DIR="$(dirname "$SERVING_DIR")"; fi
fi
[[ -d "$FMTK_DIR" ]]  || { echo "ERROR: FMTK_DIR not found at: $FMTK_DIR"; exit 1; }
[[ -d "$FMAAS_DIR" ]] || { echo "ERROR: FMAAS_DIR not found at: $FMAAS_DIR"; exit 1; }
export PYTHONPATH="${SERVING_DIR}:${FMTK_DIR}/src:${FMAAS_DIR}:${PYTHONPATH:-}"

CONDA_ENV="${CONDA_ENV:-fmtk-bw}"
if command -v conda &> /dev/null; then
    PYTHON="${PYTHON:-conda run --no-capture-output -n ${CONDA_ENV} python}"
else
    PYTHON="${PYTHON:-python}"
fi

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CASE="${CASE:-same}"
TASK_A=qwenA; TASK_B=qwenB
case "$CASE" in
    same)    D_SERVICES="$TASK_A=conversation,$TASK_B=conversation"; D_ADAPTERS="$TASK_A=qwenA,$TASK_B=qwenB" ;;
    adapter) D_SERVICES="$TASK_A=conversation,$TASK_B=conversation"; D_ADAPTERS="$TASK_A=qwenA,$TASK_B=none" ;;
    shapes)  D_SERVICES="$TASK_A=code,$TASK_B=conversation";         D_ADAPTERS="$TASK_A=qwenA,$TASK_B=qwenB" ;;
    *) echo "ERROR: CASE must be same, adapter or shapes" >&2; exit 1 ;;
esac
SERVICES="${SERVICES:-$D_SERVICES}"
ADAPTERS="${ADAPTERS:-$D_ADAPTERS}"

DEVICE_PORT="${DEVICE_PORT:-8000}"
CUDA_DEVICE="${CUDA_DEVICE:-cuda:0}"
BACKBONE="${BACKBONE:-qwen2.5-3b}"
WEIGHT_RATIOS="${WEIGHT_RATIOS:-1:1}"
CONDITIONS="${CONDITIONS:-fmvisor_fcfs,fmvisor_vtc,fmvisor,alone}"
RPS_FRAC="${RPS_FRAC:-0.85}"
PROBE_SECS="${PROBE_SECS:-60}"
PROBE_CONCURRENCY="${PROBE_CONCURRENCY:-256}"
DURATION="${DURATION:-180}"
MAX_PROMPT="${MAX_PROMPT:-4096}"
MAX_OUTPUT="${MAX_OUTPUT:-1024}"
SEED="${SEED:-7}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-5200}"        # MAX_PROMPT + MAX_OUTPUT + margin
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
MAX_LORA_RANK="${MAX_LORA_RANK:-8}"
VLLM_ENGINE="${VLLM_ENGINE:-v1}"
VLLM_V1_MP="${VLLM_V1_MP:-1}"
VLLM_PREFIX_CACHING="${VLLM_PREFIX_CACHING:-off}"   # filler prompts would share prefixes
LLM_QUEUE_K="${LLM_QUEUE_K:-1}"
FM_SLOTS="${FM_SLOTS:-$(( 2 * ${MAX_NUM_SEQS:-256} ))}"   # slots never bind (queued + running)
FM_BACKLOG_CAP="${FM_BACKLOG_CAP:-102400}"
FM_MAX_PROMPT_LEN="${FM_MAX_PROMPT_LEN:-4200}"            # >= MAX_PROMPT (templated)
BFQ_PROFILE="${BFQ_PROFILE:-experiments/lora_cost_attribution/results_l40s_r8/raw.jsonl}"
[[ "$BFQ_PROFILE" = /* ]] || BFQ_PROFILE="$SERVING_DIR/$BFQ_PROFILE"
BFQ_LORA_CONFIG="${BFQ_LORA_CONFIG:-C}"
BFQ_ADAPTER_MS="${BFQ_ADAPTER_MS:-}"
WARMUP_BURST_SECS="${WARMUP_BURST_SECS:-15}"
DEVICE_STARTUP_WAIT="${DEVICE_STARTUP_WAIT:-300}"
DEPLOY_TIMEOUT="${DEPLOY_TIMEOUT:-1800}"

if [[ -z "${RESULTS_BASE:-}" ]]; then
    _gpu_name=$(nvidia-smi -i "${CUDA_DEVICE##*:}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    case "$_gpu_name" in
        *T4*) GPU_TAG=t4 ;; *A10*) GPU_TAG=a10 ;; *L40S*) GPU_TAG=l40s ;; *L4*) GPU_TAG=l4 ;;
        *"RTX PRO 6000"*) GPU_TAG=rtxpro6000 ;;
        *) GPU_TAG=$(echo "${_gpu_name:-gpu}" | awk '{print tolower($NF)}') ;;
    esac
    RESULTS_BASE="$EXP/results_${GPU_TAG}_${CASE}"
fi
LOG_DIR="$RESULTS_BASE/logs"
mkdir -p "$LOG_DIR"
TRACE_FILE="$RESULTS_BASE/trace.json"

IFS=',' read -ra COND_LIST <<< "$CONDITIONS"
IFS=',' read -ra RATIO_LIST <<< "$WEIGHT_RATIOS"
want() { local c; for c in "${COND_LIST[@]}"; do [[ "$c" == "$1" ]] && return 0; done; return 1; }
if want fmvisor && [[ ! -f "$BFQ_PROFILE" ]]; then
    echo "ERROR: BFQ_PROFILE not found: $BFQ_PROFILE" >&2; exit 1
fi

# ---------------------------------------------------------------------------
# Servers
# ---------------------------------------------------------------------------
DEVICE_PIDS=()
ACTIVE_PORTS=()
stop_devices() {
    local pids=()
    for pid in "${DEVICE_PIDS[@]:-}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then kill "$pid" 2>/dev/null || true; pids+=("$pid"); fi
    done
    local deadline=$((SECONDS + 20))
    for pid in "${pids[@]:-}"; do
        [[ -n "$pid" ]] || continue
        while kill -0 "$pid" 2>/dev/null; do
            if [[ $SECONDS -ge $deadline ]]; then kill -9 "$pid" 2>/dev/null || true; break; fi
            sleep 0.5
        done
        wait "$pid" 2>/dev/null || true
    done
    for pid in "${DEVICE_PIDS[@]:-}"; do     # setsid: reap the process group
        [[ -n "$pid" ]] || continue
        if pgrep -g "$pid" >/dev/null 2>&1; then
            kill -TERM -- "-$pid" 2>/dev/null || true; sleep 3; kill -KILL -- "-$pid" 2>/dev/null || true
        fi
    done
    for port in "${ACTIVE_PORTS[@]:-}"; do pkill -f "device/main.py.*--port ${port}" 2>/dev/null || true; done
    DEVICE_PIDS=(); ACTIVE_PORTS=()
    sleep 3
}
trap 'stop_devices' EXIT

# start_device SCHED RATES LOG
start_device() {
    local sched="$1" rates="$2" log="$3"
    pkill -f "device/main.py.*--port ${DEVICE_PORT}" 2>/dev/null || true
    sleep 1
    local extra=(--max-tasks 8 --slots-per-task "$FM_SLOTS" --task-backlog-cap "$FM_BACKLOG_CAP"
                 --llm-max-prompt-len "$FM_MAX_PROMPT_LEN")
    if [[ "$sched" == bfq ]]; then
        extra+=(--bfq-profile "$BFQ_PROFILE" --bfq-lora-config "$BFQ_LORA_CONFIG")
        if [[ -n "$BFQ_ADAPTER_MS" ]]; then extra+=(--bfq-adapter-ms "$BFQ_ADAPTER_MS"); fi
    fi
    if [[ -n "$MAX_NUM_SEQS" ]]; then extra+=(--max-num-seqs "$MAX_NUM_SEQS"); fi
    echo "[run.sh] Starting server sched=$sched rates=$rates" >&2
    setsid $PYTHON -u "$SERVING_DIR/device/main.py" \
        --port "$DEVICE_PORT" --runtime-type vllm --cuda "$CUDA_DEVICE" \
        --scheduler-policy "$sched" --task-rates "$rates" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" \
        --max-new-tokens "$MAX_OUTPUT" --ignore-eos --max-lora-rank "$MAX_LORA_RANK" \
        --vllm-driver step --vllm-engine "$VLLM_ENGINE" --vllm-v1-mp "$VLLM_V1_MP" \
        --vllm-prefix-caching "$VLLM_PREFIX_CACHING" --llm-queue-k "$LLM_QUEUE_K" \
        --staging gpu --worker-mode inline --isolation-mode process \
        "${extra[@]}" > "$log" 2>&1 &
    local pid=$!
    DEVICE_PIDS+=("$pid"); ACTIVE_PORTS+=("$DEVICE_PORT")
    local waited=0
    while (( waited < DEVICE_STARTUP_WAIT )); do
        if grep -q -E "Runtime application started|application started|IsolatedApp\] Started|gRPC server.*listen" "$log" 2>/dev/null; then
            echo "[run.sh] Server ready after ${waited}s (PID=$pid, log=$log)" >&2; sleep 2; return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[run.sh] ERROR: server exited early — see $log" >&2; tail -n 30 "$log" >&2 || true; return 1
        fi
        sleep 2; waited=$(( waited + 2 ))
    done
    echo "[run.sh] WARNING: no ready line in ${DEVICE_STARTUP_WAIT}s, proceeding" >&2
}

client() {   # client EXP_DIR LABEL [extra args]
    local dir="$1" label="$2"; shift 2
    $PYTHON -u "$EXP/run.py" --device-url "localhost:${DEVICE_PORT}" --backbone "$BACKBONE" \
        --tasks "$TASK_A,$TASK_B" --services "$SERVICES" --adapters "$ADAPTERS" \
        --duration "$DURATION" --max-prompt "$MAX_PROMPT" --max-output "$MAX_OUTPUT" --seed "$SEED" \
        --warmup-burst-secs "$WARMUP_BURST_SECS" --deploy-timeout "$DEPLOY_TIMEOUT" \
        --condition "$label" --exp-dir "$dir" "$@"
}

# ---------------------------------------------------------------------------
# Rates: given, or from a capacity probe with this case's request sizes
# ---------------------------------------------------------------------------
if [[ -z "${RPS_A:-}" || -z "${RPS_B:-}" ]]; then
    CAP_JSON="$RESULTS_BASE/capacity/capacity.json"
    if [[ ! -f "$CAP_JSON" ]]; then
        echo "[run.sh] Capacity probe (${PROBE_CONCURRENCY} in flight, ${PROBE_SECS}s, real sizes)"
        start_device fifo "$TASK_A:1,$TASK_B:1" "$LOG_DIR/device_capacity.log"
        client "$RESULTS_BASE/capacity" probe --rps "$TASK_A=1,$TASK_B=1" \
            --probe-secs "$PROBE_SECS" --probe-concurrency "$PROBE_CONCURRENCY"
        stop_devices
    fi
    CAPACITY_RPS=$($PYTHON -c "import json; print(json.load(open('$CAP_JSON'))['capacity_rps'])" | tail -1)
    RPS_A="${RPS_A:-$(awk -v c="$CAPACITY_RPS" -v f="$RPS_FRAC" 'BEGIN{printf "%.2f", c*f}')}"
    RPS_B="${RPS_B:-$(awk -v c="$CAPACITY_RPS" -v f="$RPS_FRAC" 'BEGIN{printf "%.2f", c*f}')}"
fi
RPS="$TASK_A=$RPS_A,$TASK_B=$RPS_B"

{
    [[ -s "$RESULTS_BASE/config.txt" ]] && printf '\n----------------------------------------------------------------\n'
    echo "Experiment config - $(date)"
    echo "Case: $CASE   services: $SERVICES   adapters: $ADAPTERS"
    echo "Backbone: $BACKBONE   rates: $RPS (capacity probe: ${CAPACITY_RPS:-not measured} rps)"
    echo "Duration ${DURATION}s   caps prompt<=$MAX_PROMPT output<=$MAX_OUTPUT   seed $SEED"
    echo "Conditions: $CONDITIONS   weight ratios (A:B): $WEIGHT_RATIOS"
    echo "vLLM $VLLM_ENGINE max_model_len $MAX_MODEL_LEN max_num_seqs ${MAX_NUM_SEQS:-256} gpu_mem $GPU_MEM_UTIL max_lora_rank $MAX_LORA_RANK"
    echo "FMVisor: slots/task $FM_SLOTS backlog $FM_BACKLOG_CAP max prompt $FM_MAX_PROMPT_LEN"
    echo "BFQ profile: $BFQ_PROFILE (config $BFQ_LORA_CONFIG)  adapter ms: ${BFQ_ADAPTER_MS:-none}"
    echo "Results base: $RESULTS_BASE"
} | tee -a "$RESULTS_BASE/config.txt"

# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------
run_arm() {   # run_arm RUN_NAME LABEL SCHED RATES [client args]
    local name="$1" label="$2" sched="$3" rates="$4"; shift 4
    printf '\n================================================================\n  %s (%s: %s, rates %s)\n================================================================\n' \
        "$name" "$label" "$sched" "$rates"
    if [[ -f "$RESULTS_BASE/$name/latencies.csv" ]]; then echo "[run.sh] Skipping $name — results exist"; return 0; fi
    stop_devices
    if ! start_device "$sched" "$rates" "$LOG_DIR/device_${name}.log"; then
        echo "[run.sh] FAILURE: $name did not start" >&2; stop_devices; return 0
    fi
    client "$RESULTS_BASE/$name" "$label" --rps "$RPS" --trace-file "$TRACE_FILE" "$@" \
        || echo "[run.sh] WARNING: client failed for $name"
    stop_devices
}

if want fmvisor_fcfs; then run_arm fmvisor_fcfs FMVisor-FCFS fifo "$TASK_A:1,$TASK_B:1"; fi
for ratio in "${RATIO_LIST[@]}"; do
    WA="${ratio%%:*}"; WB="${ratio##*:}"; tag="${WA}_${WB}"
    rates="$TASK_A:$WB,$TASK_B:$WA"          # w = 1/rps
    if want fmvisor_vtc; then run_arm "fmvisor_vtc_$tag" FMVisor-VTC vtc "$rates"; fi
    if want fmvisor;     then run_arm "fmvisor_$tag"     FMVisor-BFQ bfq "$rates"; fi
done
if want alone; then
    run_arm "alone_$TASK_A" "Alone-A" fifo "$TASK_A:1,$TASK_B:1" --only-task "$TASK_A"
    run_arm "alone_$TASK_B" "Alone-B" fifo "$TASK_A:1,$TASK_B:1" --only-task "$TASK_B"
fi

echo ""
echo "[run.sh] Done. Results in $RESULTS_BASE"
