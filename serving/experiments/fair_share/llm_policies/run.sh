#!/usr/bin/env bash
# fair_share/llm_policies — weighted fair share on an LLM: FMVisor with
# FCFS, VTC and BFQ, against the baselines of fair_share/tsfm.
#
# Two LoRA tasks (rank-8 adapters) over one Qwen2.5-3B, qwenA (A, weight a)
# and qwenB (B, weight b); RTVSntask/llm's requests: its 8 prompts, 32 output
# tokens forced (--ignore-eos), so every request costs the same. Not a noisy
# neighbour: both tasks send open-loop Poisson at a constant rate, each above
# its weighted share and together above capacity, so the scheduler's weights
# decide the split (3:1 -> A 0.75 C, B 0.25 C; FCFS splits by arrivals, 1:1).
# Default rates from the earlier L40S runs (fair_share/llm/results_l40s*: a
# shared Qwen2.5-3B engine served ~40 rps of these requests when overloaded):
# 35 rps each for 180 s. One trace replayed by every arm; 15 s closed-loop
# warmup.
#
# Every server: vLLM stepped by device/llm_loop.py (--vllm-driver step), the
# same engine flags as RTVSntask/llm (V1, prefix caching off, max model len
# 512), a rank-8 LoRA engine (--max-lora-rank 8, as the adapters), request
# tokens staged on the GPU (--staging gpu).
#
#   run dir               paper          servers        --isolation-mode  policy  worker
#   no_sharing            BE             2              shared            fifo    inline
#   no_sharing_tpc_<a>_<b> SP            2, TPCs a:b    shared            fifo    inline
#   fcfs                  S-BE           1              shared            fifo    threaded
#   fmvisor_fcfs          FMVisor-FCFS   1              process           fifo    task processes
#   fmvisor_vtc_<a>_<b>   FMVisor-VTC    1              process           vtc     task processes
#   fmvisor_<a>_<b>       FMVisor-BFQ    1              process           bfq     task processes
#
# <a>_<b> is the weight ratio w_A:w_B (victim:aggressor), passed through
# --task-rates (w = 1/rps) as "victim:b,aggressor:a". BE, S-BE and FMVisor-FCFS
# ignore weights and run once. BE/SP servers get half of GPU_MEM_UTIL each.
#   vtc  Virtual Token Counter: prefill 1, decode 2 per token, lift on return
#   bfq  token BFQ: prefill and decode tokens charged with the profiled cost,
#        decode base(b)/b; base(b) from BFQ_PROFILE (lora_cost_attribution
#        raw.jsonl), config BFQ_LORA_CONFIG (C = rank-8 engine, rank-8
#        adapter on every request: how these servers run qwenA/qwenB).
#        Profile on the GPU you run on (see the README line below).
#
# FMVisor slots: FM_SLOTS defaults to twice the engine's batch cap (512). A
# slot is held from queueing to completion, so with only the cap a task running
# near it has no slots left to queue in, and the policy cannot keep its share.
#
# Rates: VICTIM_RPS_PHASES / AGGRESSOR_RPS_PHASES / PHASE_DURATIONS (default
# 35 / 35 / 180, one phase). PROBE=1 instead measures capacity first (S-BE
# server, closed loop, PROBE_CONCURRENCY in flight for PROBE_SECS) and sets
# the rates to VICTIM_FRACS / AGGRESSOR_FRACS of it (default 0.85 each).
#
# BFQ profile on the L40S (rank-8 engine, prompt ~ these prompts' 32 tokens):
#   python experiments/lora_cost_attribution/make_adapters.py   # if adapters/ is missing
#   for B in 1 8 16 32 64 128 256; do
#     python experiments/lora_cost_attribution/run.py --batch-size $B --config C \
#       --prompt-len 32 --output-len 128 --reps 3 \
#       --exp-dir experiments/lora_cost_attribution/results_l40s_r8
#   done
#
# Finished runs (latencies.csv present) are skipped, so rerunning resumes; a
# server that cannot start writes failure.json and the run goes on.
#
# Run (from anywhere):
#   bash experiments/fair_share/llm_policies/run.sh
#   CONDITIONS=fmvisor_fcfs,fmvisor_vtc,fmvisor bash experiments/fair_share/llm_policies/run.sh
#
# Environment variables (all optional):
#   BACKBONE qwen2.5-3b   VICTIM_TASK qwenA   AGGRESSOR_TASK qwenB
#   VICTIM_RPS_PHASES 35   AGGRESSOR_RPS_PHASES 35   PHASE_DURATIONS 180
#   PROBE (0)   VICTIM_FRACS 0.85   AGGRESSOR_FRACS 0.85   PROBE_SECS 60   PROBE_CONCURRENCY 256
#   WEIGHT_RATIOS 3:1   MAX_LORA_RANK 8
#   CONDITIONS no_sharing,no_sharing_tpc,fcfs,fmvisor_fcfs,fmvisor_vtc,fmvisor
#   MAX_NEW_TOKENS 32   MAX_MODEL_LEN 512   GPU_MEM_UTIL 0.85   MAX_NUM_SEQS (vLLM's 256)
#   VLLM_ENGINE v1   VLLM_V1_MP 1   VLLM_PREFIX_CACHING off   LLM_QUEUE_K 1
#   FM_SLOTS (2 x MAX_NUM_SEQS, i.e. 512)   FM_BACKLOG_CAP 102400   FM_MAX_PROMPT_LEN 256
#   BFQ_PROFILE experiments/lora_cost_attribution/results_l40s_r8/raw.jsonl
#   BFQ_LORA_CONFIG C
#   WARMUP_BURST_SECS 15   DEVICE_STARTUP_WAIT 300   DEPLOY_TIMEOUT 1800
#   RESULTS_BASE experiments/fair_share/llm_policies/results_<gpu>
#   CONDA_ENV fmtk-bw   CUDA_DEVICE cuda:0   DEVICE_PORT 8000   TPC_MODE libsmctrl

set -euo pipefail

SERVING_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$SERVING_DIR"
EXP="experiments/fair_share/llm_policies"

FMTK_DIR="${FMTK_DIR:-../../FMTK}"
FMAAS_DIR="${FMAAS_DIR:-..}"
if [[ ! "$FMTK_DIR" = /* ]]; then
    if [[ -d "$SERVING_DIR/$FMTK_DIR" ]]; then
        FMTK_DIR="$SERVING_DIR/$FMTK_DIR"
    elif [[ -d "$(dirname "$SERVING_DIR")/../FMTK" ]]; then
        FMTK_DIR="$(cd "$(dirname "$SERVING_DIR")/../FMTK" && pwd)"
    fi
fi
if [[ ! "$FMAAS_DIR" = /* ]]; then
    if [[ -d "$SERVING_DIR/$FMAAS_DIR" ]]; then
        FMAAS_DIR="$SERVING_DIR/$FMAAS_DIR"
    elif [[ -d "$(dirname "$SERVING_DIR")" ]]; then
        FMAAS_DIR="$(dirname "$SERVING_DIR")"
    fi
fi
[[ -d "$FMTK_DIR" ]]  || { echo "ERROR: FMTK_DIR not found at: $FMTK_DIR"; exit 1; }
[[ -d "$FMAAS_DIR" ]] || { echo "ERROR: FMAAS_DIR not found at: $FMAAS_DIR"; exit 1; }
# SERVING_DIR first, as RTVSntask/llm: it carries sitecustomize.py, which the
# server and vLLM's spawned processes must find at startup.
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
DEVICE_PORT="${DEVICE_PORT:-8000}"
CUDA_DEVICE="${CUDA_DEVICE:-cuda:0}"
BACKBONE="${BACKBONE:-qwen2.5-3b}"
VICTIM_TASK="${VICTIM_TASK:-qwenA}"
AGGRESSOR_TASK="${AGGRESSOR_TASK:-qwenB}"
PHASE_DURATIONS="${PHASE_DURATIONS:-180}"
PROBE="${PROBE:-0}"
VICTIM_FRACS="${VICTIM_FRACS:-0.85}"
AGGRESSOR_FRACS="${AGGRESSOR_FRACS:-0.85}"
PROBE_SECS="${PROBE_SECS:-60}"
PROBE_CONCURRENCY="${PROBE_CONCURRENCY:-256}"
WEIGHT_RATIOS="${WEIGHT_RATIOS:-3:1}"
CONDITIONS="${CONDITIONS:-no_sharing,no_sharing_tpc,fcfs,fmvisor_fcfs,fmvisor_vtc,fmvisor}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-512}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
MAX_LORA_RANK="${MAX_LORA_RANK:-8}"
VLLM_ENGINE="${VLLM_ENGINE:-v1}"
VLLM_V1_MP="${VLLM_V1_MP:-1}"
VLLM_PREFIX_CACHING="${VLLM_PREFIX_CACHING:-off}"   # 8 prompts per task: a prefix cache makes prefill ~free
LLM_QUEUE_K="${LLM_QUEUE_K:-1}"
# A slot is held from queueing to completion, so a task needs more slots than the
# engine's batch cap to keep a queue behind a large running share: 2x the cap.
# With exactly the cap, a task's queue empties whenever it runs near the cap and
# its free engine slots go to the other task (BFQ fell to 1.5:1 at 3:1 weights).
FM_SLOTS="${FM_SLOTS:-$(( 2 * ${MAX_NUM_SEQS:-256} ))}"
FM_BACKLOG_CAP="${FM_BACKLOG_CAP:-102400}"           # as the shared arms' queue, so FMVisor does not shed load they keep
FM_MAX_PROMPT_LEN="${FM_MAX_PROMPT_LEN:-256}"
BFQ_PROFILE="${BFQ_PROFILE:-experiments/lora_cost_attribution/results_l40s_r8/raw.jsonl}"
[[ "$BFQ_PROFILE" = /* ]] || BFQ_PROFILE="$SERVING_DIR/$BFQ_PROFILE"
BFQ_LORA_CONFIG="${BFQ_LORA_CONFIG:-C}"
WARMUP_BURST_SECS="${WARMUP_BURST_SECS:-15}"
DEVICE_STARTUP_WAIT="${DEVICE_STARTUP_WAIT:-300}"
DEPLOY_TIMEOUT="${DEPLOY_TIMEOUT:-1800}"
TPC_MODE="${TPC_MODE:-libsmctrl}"

if [[ -z "${RESULTS_BASE:-}" ]]; then
    _gpu_name=$(nvidia-smi -i "${CUDA_DEVICE##*:}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    case "$_gpu_name" in
        *T4*)   GPU_TAG=t4 ;;
        *A10*)  GPU_TAG=a10 ;;
        *L40S*) GPU_TAG=l40s ;;
        *L4*)   GPU_TAG=l4 ;;
        *A2*)   GPU_TAG=a2 ;;
        *"RTX PRO 6000"*) GPU_TAG=rtxpro6000 ;;
        *)      GPU_TAG=$(echo "${_gpu_name:-gpu}" | awk '{print tolower($NF)}') ;;
    esac
    RESULTS_BASE="$EXP/results_${GPU_TAG}"
fi
LOG_DIR="$RESULTS_BASE/logs"
mkdir -p "$LOG_DIR"
TRACE_FILE="$RESULTS_BASE/trace.json"

IFS=',' read -ra COND_LIST <<< "$CONDITIONS"
IFS=',' read -ra RATIO_LIST <<< "$WEIGHT_RATIOS"
want() {
    local c
    for c in "${COND_LIST[@]}"; do
        if [[ "$c" == "$1" ]]; then return 0; fi
    done
    return 1
}
if want fmvisor && [[ ! -f "$BFQ_PROFILE" ]]; then
    echo "ERROR: BFQ_PROFILE not found: $BFQ_PROFILE (needed by the fmvisor arm)" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Servers (as RTVSntask/llm/run.sh)
# ---------------------------------------------------------------------------
DEVICE_PIDS=()
ACTIVE_PORTS=()

stop_devices() {
    local pids_to_wait=()
    for pid in "${DEVICE_PIDS[@]:-}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
            pids_to_wait+=("$pid")
        fi
    done
    local deadline=$((SECONDS + 20))
    for pid in "${pids_to_wait[@]:-}"; do
        [[ -n "$pid" ]] || continue
        while kill -0 "$pid" 2>/dev/null; do
            if [[ $SECONDS -ge $deadline ]]; then
                kill -9 "$pid" 2>/dev/null || true
                break
            fi
            sleep 0.5
        done
        wait "$pid" 2>/dev/null || true
    done
    # setsid in start_device: reap the server's process group (backbone and
    # task processes, V1 EngineCore), which would otherwise keep GPU memory.
    for pid in "${DEVICE_PIDS[@]:-}"; do
        [[ -n "$pid" ]] || continue
        if pgrep -g "$pid" >/dev/null 2>&1; then
            kill -TERM -- "-$pid" 2>/dev/null || true
            sleep 3
            kill -KILL -- "-$pid" 2>/dev/null || true
        fi
    done
    for port in "${ACTIVE_PORTS[@]:-}"; do
        pkill -f "device/main.py.*--port ${port}" 2>/dev/null || true
    done
    DEVICE_PIDS=()
    ACTIVE_PORTS=()
    sleep 3
}
trap 'stop_devices' EXIT

# start_device PORT GPU_MEM SCHED WORKER ISOLATION TASK_RATES LOG [TPCS]
start_device() {
    local port="$1" gpu_mem="$2" sched="$3" worker="$4" isolation="$5" rates="$6" log="$7"
    local tpcs="${8:-}"
    pkill -f "device/main.py.*--port ${port}" 2>/dev/null || true
    sleep 1
    local extra=()
    if [[ -n "$tpcs" ]]; then
        # shellcheck disable=SC2206
        extra+=(--tpc-mode "$TPC_MODE" --tpc-partition $tpcs)
    fi
    if [[ "$isolation" == process ]]; then
        extra+=(--max-tasks 8 --slots-per-task "$FM_SLOTS" --task-backlog-cap "$FM_BACKLOG_CAP"
                --llm-max-prompt-len "$FM_MAX_PROMPT_LEN")
    fi
    if [[ "$sched" == bfq ]]; then
        extra+=(--bfq-profile "$BFQ_PROFILE" --bfq-lora-config "$BFQ_LORA_CONFIG")
    fi
    if [[ -n "$MAX_NUM_SEQS" ]]; then extra+=(--max-num-seqs "$MAX_NUM_SEQS"); fi
    echo "[run.sh] Starting server port=$port sched=$sched worker=$worker isolation=$isolation" \
         "gpu_mem=$gpu_mem rates=$rates${tpcs:+ tpcs=[$tpcs]}" >&2
    setsid $PYTHON -u "$SERVING_DIR/device/main.py" \
        --port                   "$port"                 \
        --runtime-type           vllm                    \
        --cuda                   "$CUDA_DEVICE"          \
        --scheduler-policy       "$sched"                \
        --task-rates             "$rates"                \
        --gpu-memory-utilization "$gpu_mem"              \
        --max-model-len          "$MAX_MODEL_LEN"        \
        --max-new-tokens         "$MAX_NEW_TOKENS"       \
        --ignore-eos                                     \
        --max-lora-rank          "$MAX_LORA_RANK"        \
        --vllm-driver            step                    \
        --vllm-engine            "$VLLM_ENGINE"          \
        --vllm-v1-mp             "$VLLM_V1_MP"           \
        --vllm-prefix-caching    "$VLLM_PREFIX_CACHING"  \
        --llm-queue-k            "$LLM_QUEUE_K"          \
        --staging                gpu                     \
        --worker-mode            "$worker"               \
        --isolation-mode         "$isolation"            \
        ${extra[@]+"${extra[@]}"} \
        > "$log" 2>&1 &
    local pid=$!
    DEVICE_PIDS+=("$pid")
    ACTIVE_PORTS+=("$port")
    local waited=0
    while (( waited < DEVICE_STARTUP_WAIT )); do
        if grep -q -E "Runtime application started|application started|IsolatedApp\] Started|gRPC server.*listen" "$log" 2>/dev/null; then
            echo "[run.sh] Server ready after ${waited}s (PID=$pid, log=$log)" >&2
            sleep 2
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[run.sh] ERROR: server exited early — see $log" >&2
            tail -n 30 "$log" >&2 || true
            return 1
        fi
        sleep 2; waited=$(( waited + 2 ))
    done
    echo "[run.sh] WARNING: no ready line in ${DEVICE_STARTUP_WAIT}s, proceeding" >&2
}

record_failure() {   # record_failure RUN_NAME STAGE LOG
    local out="$RESULTS_BASE/$1"
    mkdir -p "$out"
    local tail_txt=""
    [[ -f "$3" ]] && tail_txt=$(tail -n 25 "$3" | sed 's/\\/\\\\/g; s/"/\\"/g' | awk '{printf "%s\\n", $0}')
    printf '{\n  "run": "%s",\n  "stage": "%s",\n  "device_log": "%s",\n  "log_tail": "%s"\n}\n' \
        "$1" "$2" "$3" "$tail_txt" > "$out/failure.json"
    echo "[run.sh] FAILURE: $1 ($2) -> $out/failure.json" >&2
}

half_mem() { awk -v m="$GPU_MEM_UTIL" 'BEGIN{printf "%.3f", m/2}'; }

# ---------------------------------------------------------------------------
# Rates: given, or from a capacity probe on the S-BE server
# ---------------------------------------------------------------------------
if [[ "$PROBE" != 1 ]]; then
    VICTIM_RPS_PHASES="${VICTIM_RPS_PHASES:-35}"
    AGGRESSOR_RPS_PHASES="${AGGRESSOR_RPS_PHASES:-35}"
fi
if [[ -z "${VICTIM_RPS_PHASES:-}" || -z "${AGGRESSOR_RPS_PHASES:-}" ]]; then
    CAP_JSON="$RESULTS_BASE/capacity/capacity.json"
    if [[ -z "${CAPACITY_RPS:-}" && ! -f "$CAP_JSON" ]]; then
        echo "[run.sh] Capacity probe: S-BE server, ${PROBE_CONCURRENCY} in flight, ${PROBE_SECS}s"
        start_device "$DEVICE_PORT" "$GPU_MEM_UTIL" fifo threaded shared \
            "${VICTIM_TASK}:1,${AGGRESSOR_TASK}:1" "$LOG_DIR/device_capacity.log"
        $PYTHON -u "$EXP/run.py" --device-url "localhost:${DEVICE_PORT}" \
            --backbone "$BACKBONE" --victim-task "$VICTIM_TASK" --aggressor-task "$AGGRESSOR_TASK" \
            --probe-secs "$PROBE_SECS" --probe-concurrency "$PROBE_CONCURRENCY" \
            --warmup-burst-secs "$WARMUP_BURST_SECS" --deploy-timeout "$DEPLOY_TIMEOUT" \
            --exp-dir "$RESULTS_BASE/capacity"
        stop_devices
    fi
    if [[ -z "${CAPACITY_RPS:-}" ]]; then
        CAPACITY_RPS=$($PYTHON -c "import json; print(json.load(open('$CAP_JSON'))['capacity_rps'])" | tail -1)
    fi
    scale() { awk -v c="$CAPACITY_RPS" -v f="$1" 'BEGIN{n=split(f,a,","); for(i=1;i<=n;i++){printf "%s%.1f", (i>1?",":""), a[i]*c}}'; }
    VICTIM_RPS_PHASES="${VICTIM_RPS_PHASES:-$(scale "$VICTIM_FRACS")}"
    AGGRESSOR_RPS_PHASES="${AGGRESSOR_RPS_PHASES:-$(scale "$AGGRESSOR_FRACS")}"
fi

{
    [[ -s "$RESULTS_BASE/config.txt" ]] && printf '\n----------------------------------------------------------------\n'
    echo "Experiment config - $(date)"
    echo "Backbone: $BACKBONE   victim (A): $VICTIM_TASK   aggressor (B): $AGGRESSOR_TASK"
    IFS=',' read -ra _V <<< "$VICTIM_RPS_PHASES"
    IFS=',' read -ra _A <<< "$AGGRESSOR_RPS_PHASES"
    IFS=',' read -ra _D <<< "$PHASE_DURATIONS"
    for i in "${!_A[@]}"; do
        echo "  Phase $((i+1)) (${_D[$i]:-${_D[0]}}s): A @ ${_V[$i]} rps, B @ ${_A[$i]} rps"
    done
    echo "Capacity (S-BE probe): ${CAPACITY_RPS:-not measured} rps"
    echo "Conditions: $CONDITIONS   weight ratios (A:B): $WEIGHT_RATIOS"
    echo "Output: ${MAX_NEW_TOKENS} tokens (ignore_eos)   max_model_len $MAX_MODEL_LEN   gpu_mem $GPU_MEM_UTIL   max_lora_rank $MAX_LORA_RANK"
    echo "vLLM $VLLM_ENGINE (mp=$VLLM_V1_MP) prefix_caching=$VLLM_PREFIX_CACHING max_num_seqs=${MAX_NUM_SEQS:-256} queue_k=$LLM_QUEUE_K"
    echo "FMVisor: slots/task $FM_SLOTS  backlog $FM_BACKLOG_CAP  max prompt $FM_MAX_PROMPT_LEN"
    echo "BFQ profile: $BFQ_PROFILE (config $BFQ_LORA_CONFIG)"
    echo "Warmup burst: ${WARMUP_BURST_SECS}s   TPC mode: $TPC_MODE"
    echo "Results base: $RESULTS_BASE"
} | tee -a "$RESULTS_BASE/config.txt"

# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------
run_client() {   # run_client RUN_NAME LABEL URL_ARGS...
    local run_name="$1" label="$2"; shift 2
    $PYTHON -u "$EXP/run.py" \
        --backbone             "$BACKBONE"             \
        --victim-task          "$VICTIM_TASK"          \
        --aggressor-task       "$AGGRESSOR_TASK"       \
        --victim-rps-phases    "$VICTIM_RPS_PHASES"    \
        --aggressor-rps-phases "$AGGRESSOR_RPS_PHASES" \
        --phase-durations      "$PHASE_DURATIONS"      \
        --condition            "$label"                \
        --warmup-burst-secs    "$WARMUP_BURST_SECS"    \
        --deploy-timeout       "$DEPLOY_TIMEOUT"       \
        --trace-file           "$TRACE_FILE"           \
        --exp-dir              "$RESULTS_BASE/$run_name" \
        "$@" \
    || echo "[run.sh] WARNING: client failed for $run_name — continuing"
}

write_run_config() {   # write_run_config RUN_NAME KEY=VALUE...
    local run_name="$1"; shift
    local out="$RESULTS_BASE/$run_name/run_config.json"
    mkdir -p "$(dirname "$out")"
    {
        echo "{"
        echo "  \"run\": \"$run_name\","
        echo "  \"backbone\": \"$BACKBONE\","
        echo "  \"victim_rps_phases\": \"$VICTIM_RPS_PHASES\","
        echo "  \"aggressor_rps_phases\": \"$AGGRESSOR_RPS_PHASES\","
        echo "  \"phase_durations\": \"$PHASE_DURATIONS\","
        echo "  \"max_new_tokens\": $MAX_NEW_TOKENS,"
        echo "  \"ignore_eos\": true,"
        echo "  \"staging\": \"gpu\","
        echo "  \"vllm_engine\": \"$VLLM_ENGINE\","
        echo "  \"max_lora_rank\": $MAX_LORA_RANK,"
        local kv
        for kv in "$@"; do echo "  \"${kv%%=*}\": \"${kv#*=}\","; done
        echo "  \"cuda_device\": \"$CUDA_DEVICE\""
        echo "}"
    } > "$out"
}

done_already() {
    if [[ -f "$RESULTS_BASE/$1/latencies.csv" ]]; then
        echo "[run.sh] Skipping $1 — results exist"
        return 0
    fi
    return 1
}

banner() { printf '\n================================================================\n  %s\n================================================================\n' "$*"; }

# One server for both tasks.
run_shared() {   # run_shared RUN_NAME LABEL SCHED WORKER ISOLATION RATES
    local run_name="$1" label="$2" sched="$3" worker="$4" isolation="$5" rates="$6"
    banner "$run_name ($label: $sched, $isolation, $worker, rates=$rates)"
    if done_already "$run_name"; then return 0; fi
    stop_devices
    local log="$LOG_DIR/device_${run_name}.log"
    if ! start_device "$DEVICE_PORT" "$GPU_MEM_UTIL" "$sched" "$worker" "$isolation" "$rates" "$log"; then
        record_failure "$run_name" device_start "$log"; stop_devices; return 0
    fi
    run_client "$run_name" "$label" --device-url "localhost:${DEVICE_PORT}"
    write_run_config "$run_name" "condition=$label" "scheduler=$sched" "isolation_mode=$isolation" \
        "worker_mode=$worker" "task_rates=$rates" \
        "bfq_profile=$([[ "$sched" == bfq ]] && echo "$BFQ_PROFILE ($BFQ_LORA_CONFIG)")"
    stop_devices
}

# One server per task (BE, SP).
run_no_sharing() {   # run_no_sharing RUN_NAME LABEL [V_TPCS A_TPCS]
    local run_name="$1" label="$2" v_tpcs="${3:-}" a_tpcs="${4:-}"
    banner "$run_name ($label: 2 servers${v_tpcs:+, TPCs A=[$v_tpcs] B=[$a_tpcs]})"
    if done_already "$run_name"; then return 0; fi
    stop_devices
    local mem; mem=$(half_mem)
    local v_port="$DEVICE_PORT" a_port=$((DEVICE_PORT + 1))
    local vlog="$LOG_DIR/device_${run_name}_victim.log" alog="$LOG_DIR/device_${run_name}_aggressor.log"
    if ! start_device "$v_port" "$mem" fifo inline shared "${VICTIM_TASK}:1" "$vlog" "$v_tpcs"; then
        record_failure "$run_name" device_start_victim "$vlog"; stop_devices; return 0
    fi
    if ! start_device "$a_port" "$mem" fifo inline shared "${AGGRESSOR_TASK}:1" "$alog" "$a_tpcs"; then
        record_failure "$run_name" device_start_aggressor "$alog"; stop_devices; return 0
    fi
    run_client "$run_name" "$label" \
        --victim-url "localhost:${v_port}" --aggressor-url "localhost:${a_port}"
    write_run_config "$run_name" "condition=$label" "scheduler=fifo" "isolation_mode=shared" \
        "worker_mode=inline" "gpu_mem_per_server=$mem" "victim_tpcs=$v_tpcs" "aggressor_tpcs=$a_tpcs"
    stop_devices
}

if want no_sharing; then run_no_sharing no_sharing BE; fi
if want fcfs; then
    run_shared fcfs S-BE fifo threaded shared "${VICTIM_TASK}:1,${AGGRESSOR_TASK}:1"
fi
if want fmvisor_fcfs; then
    run_shared fmvisor_fcfs FMVisor-FCFS fifo inline process "${VICTIM_TASK}:1,${AGGRESSOR_TASK}:1"
fi

TOTAL_TPCS=""
for ratio in "${RATIO_LIST[@]}"; do
    WA="${ratio%%:*}"; WB="${ratio##*:}"
    tag="${WA}_${WB}"
    rates="${VICTIM_TASK}:${WB},${AGGRESSOR_TASK}:${WA}"   # w = 1/rps

    if want no_sharing_tpc; then
        if [[ -z "$TOTAL_TPCS" ]]; then
            TOTAL_TPCS=$($PYTHON -c "
import torch
print(torch.cuda.get_device_properties('${CUDA_DEVICE}').multi_processor_count // 2)
" | tail -1)
            echo "[run.sh] TPCs on the GPU: $TOTAL_TPCS"
        fi
        V_TPC=$(( TOTAL_TPCS * WA / (WA + WB) ))
        if (( V_TPC <= 0 )); then V_TPC=1; fi
        if (( V_TPC >= TOTAL_TPCS )); then V_TPC=$(( TOTAL_TPCS - 1 )); fi
        run_no_sharing "no_sharing_tpc_${tag}" SP \
            "$(seq -s ' ' 0 $((V_TPC - 1)))" "$(seq -s ' ' "$V_TPC" $((TOTAL_TPCS - 1)))"
    fi
    if want fmvisor_vtc; then
        run_shared "fmvisor_vtc_${tag}" FMVisor-VTC vtc inline process "$rates"
    fi
    if want fmvisor; then
        run_shared "fmvisor_${tag}" FMVisor-BFQ bfq inline process "$rates"
    fi
done

echo ""
echo "[run.sh] Done. Results in $RESULTS_BASE"
echo "[run.sh] Plot: python experiments/fair_share/tsfm/plot_fmvisor_policies.py --results-base $RESULTS_BASE --victim-task $VICTIM_TASK --aggressor-task $AGGRESSOR_TASK"
