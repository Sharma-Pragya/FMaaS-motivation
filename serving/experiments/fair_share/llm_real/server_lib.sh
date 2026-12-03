# fair_share/llm_real — the FMVisor server as the experiments run it, shared by
# run.sh (fairness arms) and profile_server.sh (cost profile), so both use the
# same engine, settings and loop. Source it from serving/ after `set -euo pipefail`.
#
# Sets (unless already set): the environment (PYTHONPATH, PYTHON), the server
# and engine settings below, GPU_TAG. Defines stop_devices and start_device
# (and an EXIT trap that stops the servers). The caller sets MAX_LORA_RANK;
# for start_device ... bfq also BFQ_PROFILE, BFQ_LORA_CONFIG (and optionally
# BFQ_ADAPTER_MS, BFQ_CKV_MS, BFQ_ADAPTER_PASS tenant|own).
#
# Environment (optional):
#   DEVICE_PORT 8000   CUDA_DEVICE cuda:0   GPU_TAG (from nvidia-smi)   CONDA_ENV fmtk-bw
#   MAX_MODEL_LEN 5200   MAX_OUTPUT 1024   MAX_NUM_SEQS (vLLM's 256)   GPU_MEM_UTIL 0.85
#   VLLM_ENGINE v1   VLLM_V1_MP 1   VLLM_PREFIX_CACHING off   LLM_QUEUE_K 1
#   FM_SLOTS (2 x MAX_NUM_SEQS)   FM_BACKLOG_CAP 102400   FM_MAX_PROMPT_LEN 4200
#   STEP_LOG 0 (1: the server loop's step log, <log>.steps.jsonl)
#   DEVICE_STARTUP_WAIT 300   DEPLOY_TIMEOUT 1800   BACKBONE qwen2.5-3b

: "${SERVING_DIR:?server_lib.sh: set SERVING_DIR}"
EXP="${EXP:-experiments/fair_share/llm_real}"

# Environment.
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

# Server and engine settings.
DEVICE_PORT="${DEVICE_PORT:-8000}"
CUDA_DEVICE="${CUDA_DEVICE:-cuda:0}"
source "$SERVING_DIR/$EXP/gpu_tag.sh"
GPU_TAG="${GPU_TAG:-$(gpu_tag "${CUDA_DEVICE##*:}")}"
BACKBONE="${BACKBONE:-qwen2.5-3b}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-5200}"        # MAX_PROMPT + MAX_OUTPUT + margin
MAX_OUTPUT="${MAX_OUTPUT:-1024}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
VLLM_ENGINE="${VLLM_ENGINE:-v1}"
VLLM_V1_MP="${VLLM_V1_MP:-1}"
VLLM_PREFIX_CACHING="${VLLM_PREFIX_CACHING:-off}"   # filler prompts would share prefixes
LLM_QUEUE_K="${LLM_QUEUE_K:-1}"
FM_SLOTS="${FM_SLOTS:-$(( 2 * ${MAX_NUM_SEQS:-256} ))}"   # slots never bind (queued + running)
FM_BACKLOG_CAP="${FM_BACKLOG_CAP:-102400}"
FM_MAX_PROMPT_LEN="${FM_MAX_PROMPT_LEN:-4200}"            # >= MAX_PROMPT (templated)
STEP_LOG="${STEP_LOG:-0}"
DEVICE_STARTUP_WAIT="${DEVICE_STARTUP_WAIT:-300}"
DEPLOY_TIMEOUT="${DEPLOY_TIMEOUT:-1800}"
BFQ_ADAPTER_MS="${BFQ_ADAPTER_MS:-}"
BFQ_CKV_MS="${BFQ_CKV_MS:-}"
BFQ_ADAPTER_PASS="${BFQ_ADAPTER_PASS:-tenant}"   # who pays the adapter's cost per pass (TokenBFQPolicy)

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

# start_device SCHED RATES LOG   (the step log, if STEP_LOG=1: ${LOG%.log}.steps.jsonl)
start_device() {
    local sched="$1" rates="$2" log="$3"
    : "${MAX_LORA_RANK:?start_device: set MAX_LORA_RANK}"
    pkill -f "device/main.py.*--port ${DEVICE_PORT}" 2>/dev/null || true
    sleep 1
    local extra=(--max-tasks 8 --slots-per-task "$FM_SLOTS" --task-backlog-cap "$FM_BACKLOG_CAP"
                 --llm-max-prompt-len "$FM_MAX_PROMPT_LEN")
    if [[ "$sched" == bfq ]]; then
        extra+=(--bfq-profile "$BFQ_PROFILE" --bfq-lora-config "$BFQ_LORA_CONFIG")
        if [[ -n "$BFQ_ADAPTER_MS" ]]; then extra+=(--bfq-adapter-ms "$BFQ_ADAPTER_MS"); fi
        if [[ -n "$BFQ_CKV_MS" ]]; then extra+=(--bfq-ckv-ms "$BFQ_CKV_MS"); fi
        extra+=(--bfq-adapter-pass "$BFQ_ADAPTER_PASS")
    fi
    if [[ -n "$MAX_NUM_SEQS" ]]; then extra+=(--max-num-seqs "$MAX_NUM_SEQS"); fi
    local steplog=""
    if [[ "$STEP_LOG" == 1 ]]; then steplog="${log%.log}.steps.jsonl"; fi
    mkdir -p "$(dirname "$log")"
    echo "[server] Starting sched=$sched rates=$rates rank=$MAX_LORA_RANK${steplog:+ (step log $steplog)}" >&2
    env ${steplog:+"FMVISOR_STEP_LOG=$steplog"} setsid $PYTHON -u "$SERVING_DIR/device/main.py" \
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
            echo "[server] Ready after ${waited}s (PID=$pid, log=$log)" >&2; sleep 2; return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[server] ERROR: exited early — see $log" >&2; tail -n 30 "$log" >&2 || true; return 1
        fi
        sleep 2; waited=$(( waited + 2 ))
    done
    echo "[server] WARNING: no ready line in ${DEVICE_STARTUP_WAIT}s, proceeding" >&2
}
