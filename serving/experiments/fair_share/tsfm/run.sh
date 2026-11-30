#!/usr/bin/env bash
# fair_share/tsfm — Three-phase weighted fair-share experiment
#
# Both clients send Poisson open-loop. The aggressor stays near GPU capacity
# the whole run; the victim's load varies (low → high → low). The victim is
# the higher-weight client (w_A : w_B = 1:1, 2:1, 3:1).
#
# Phase 1: aggressor near limit, victim quiet. Aggressor uses spare capacity.
# Phase 2: victim ramps to near limit. Over-saturated; weights decide shares.
# Phase 3: victim drops back. Aggressor reclaims capacity.
#
# Arms — same setup as experiments/sharing_benefit/tpc (every arm stages
# inputs on the GPU, --staging gpu; max batch 32, batch wait 0 ms; 15 s
# closed-loop warmup; one trace shared by all arms):
#
#   run dir                 paper          servers           --isolation-mode  policy  batch  worker
#   no_sharing              BE             2                 shared            fifo    32     inline
#   no_sharing_tpc_<a>_<b>  SP             2, TPCs a:b       shared            fifo    32     inline
#   fcfs                    S-BE           1                 shared            fifo    32     threaded
#   stfq_<a>_<b>            S-STFQ         1                 shared            stfq    1      threaded
#   fmvisor_old_<a>_<b>     FMVisor-Old    1                 shared            stfq    32     threaded
#   fmvisor_<a>_<b>         FMVisor        1                 process           bfq     32     task processes
#   fmvisor_fcfs            FMVisor-FCFS   1                 process           fifo    32     task processes
#   fmvisor_stfq_<a>_<b>    FMVisor-STFQ   1                 process           stfq    1      task processes
#
# fmvisor_fcfs and fmvisor_stfq are policy ablations of FMVisor (same process
# isolation and staging, only the scheduler changes); they are opt-in, not in
# the default CONDITIONS.
#
# <a>_<b> is the weight ratio w_A:w_B (victim:aggressor). Weights reach the
# server through --task-rates (w = 1/rps): w_A:w_B = a:b is passed as
# "victim:b,aggressor:a". BE and S-BE ignore weights and run once.
# FMVisor-Old is the previous FMVisor arm (request-level STFQPolicy, unit cost
# per request, corrected by the measured batch time, one process); FMVisor is
# the new one (BFQ charged with the profiled amortized backbone cost, task
# processes). BFQ reads its cost curve from BFQ_PROFILE (planner/profiler).
#
# Finished runs (latencies.csv present) are skipped, so rerunning resumes.
#
# Run from anywhere:
#   bash experiments/fair_share/tsfm/run.sh
#   CONDITIONS=fmvisor,fmvisor_old WEIGHT_RATIOS=3:1 bash experiments/fair_share/tsfm/run.sh
#
# Environment variables (all optional):
#   BACKBONE            momentlarge
#   VICTIM_TASK         ecgclass
#   AGGRESSOR_TASK      gestureclass
#   VICTIM_RPS_PHASES   5,60,5
#   AGGRESSOR_RPS_PHASES 60,60,60
#   PHASE_DURATIONS     60,60,60
#   WEIGHT_RATIOS       1:1,2:1,3:1
#   CONDITIONS          (empty = all) no_sharing,no_sharing_tpc,fcfs,stfq,fmvisor_old,fmvisor
#                       opt-in ablations: fmvisor_fcfs,fmvisor_stfq
#   MAX_BATCH_SIZE      32
#   MAX_BATCH_WAIT_MS   0
#   WARMUP_BURST_SECS   15
#   BFQ_PROFILE         planner/profiler/combined_metrics_t4_bfq.csv
#   FM_SLOTS, FM_BACKLOG_CAP   fmvisor slots / CPU backlog per task (server defaults)
#   RESULTS_BASE        experiments/fair_share/tsfm/results_<gpu>_bfq
#   CONDA_ENV fmtk, CUDA_DEVICE cuda:0, DEVICE_PORT 8000, TPC_MODE libsmctrl

set -euo pipefail

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SERVING_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$SERVING_DIR"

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

if [[ ! -d "$FMTK_DIR" ]]; then
    echo "ERROR: FMTK_DIR not found at: $FMTK_DIR"
    exit 1
fi
if [[ ! -d "$FMAAS_DIR" ]]; then
    echo "ERROR: FMAAS_DIR not found at: $FMAAS_DIR"
    exit 1
fi

export PYTHONPATH="${FMTK_DIR}/src:${FMAAS_DIR}:${PYTHONPATH:-}"

if command -v conda &> /dev/null; then
    CONDA_ENV="${CONDA_ENV:-fmtk}"
    # --no-capture-output is required so the device server's stdout/stderr
    # streams live to the log file. Without it, `conda run` buffers everything
    # internally and only flushes on clean child exit; since we SIGTERM the
    # device between methods, the buffer is discarded → empty log files.
    PYTHON="${PYTHON:-conda run --no-capture-output -n ${CONDA_ENV} python}"
else
    PYTHON="${PYTHON:-python}"
fi

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
DEVICE_PORT="${DEVICE_PORT:-8000}"
CUDA_DEVICE="${CUDA_DEVICE:-cuda:0}"
BACKBONE="${BACKBONE:-momentlarge}"
VICTIM_TASK="${VICTIM_TASK:-ecgclass}"
AGGRESSOR_TASK="${AGGRESSOR_TASK:-gestureclass}"

VICTIM_RPS_PHASES="${VICTIM_RPS_PHASES:-5,60,5}"
AGGRESSOR_RPS_PHASES="${AGGRESSOR_RPS_PHASES:-60,60,60}"
PHASE_DURATIONS="${PHASE_DURATIONS:-60,60,60}"

WEIGHT_RATIOS="${WEIGHT_RATIOS:-1:1,2:1,3:1}"
CONDITIONS="${CONDITIONS:-no_sharing,no_sharing_tpc,fcfs,stfq,fmvisor_old,fmvisor}"

MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"
MAX_BATCH_WAIT_MS="${MAX_BATCH_WAIT_MS:-0}"
WARMUP_BURST_SECS="${WARMUP_BURST_SECS:-15}"
TPC_MODE="${TPC_MODE:-libsmctrl}"
BFQ_PROFILE="${BFQ_PROFILE:-planner/profiler/combined_metrics_t4_bfq.csv}"
[[ "$BFQ_PROFILE" = /* ]] || BFQ_PROFILE="$SERVING_DIR/$BFQ_PROFILE"
FM_SLOTS="${FM_SLOTS:-}"
FM_BACKLOG_CAP="${FM_BACKLOG_CAP:-}"
DEVICE_STARTUP_WAIT="${DEVICE_STARTUP_WAIT:-5}"

if [[ -z "${RESULTS_BASE:-}" ]]; then
    # GPU tag from the device name, as sharing_benefit/tpc: "Tesla T4" -> t4
    _gpu_idx="${CUDA_DEVICE##*:}"
    _gpu_name=$(nvidia-smi -i "$_gpu_idx" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    case "$_gpu_name" in
        *T4*)   GPU_TAG=t4 ;;
        *A10*)  GPU_TAG=a10 ;;
        *L40S*) GPU_TAG=l40s ;;
        *L4*)   GPU_TAG=l4 ;;
        *A2*)   GPU_TAG=a2 ;;
        *)      GPU_TAG=$(echo "${_gpu_name:-gpu}" | awk '{print tolower($NF)}') ;;
    esac
    RESULTS_BASE="experiments/fair_share/tsfm/results_${GPU_TAG}_bfq"
fi

# ---------------------------------------------------------------------------
# Resolve phase count and per-phase duration list
# ---------------------------------------------------------------------------
IFS=',' read -ra AGGRESSOR_RPS_LIST <<< "$AGGRESSOR_RPS_PHASES"
NUM_PHASES="${#AGGRESSOR_RPS_LIST[@]}"

IFS=',' read -ra RAW_DURATIONS <<< "$PHASE_DURATIONS"
if [[ "${#RAW_DURATIONS[@]}" -eq 1 ]]; then
    DURATION_LIST=()
    for (( i=0; i<NUM_PHASES; i++ )); do
        DURATION_LIST+=("${RAW_DURATIONS[0]}")
    done
else
    DURATION_LIST=("${RAW_DURATIONS[@]}")
    if [[ "${#DURATION_LIST[@]}" -ne "$NUM_PHASES" ]]; then
        echo "ERROR: PHASE_DURATIONS has ${#DURATION_LIST[@]} entries but AGGRESSOR_RPS_PHASES has ${NUM_PHASES}." >&2
        exit 1
    fi
fi

TOTAL_DURATION=0
for d in "${DURATION_LIST[@]}"; do
    TOTAL_DURATION=$(( TOTAL_DURATION + d ))
done
PHASE_DURATIONS_CSV=$(IFS=','; echo "${DURATION_LIST[*]}")

IFS=',' read -ra COND_LIST <<< "$CONDITIONS"
IFS=',' read -ra RATIO_LIST <<< "$WEIGHT_RATIOS"

want() {   # want CONDITION -> true if CONDITION is in CONDITIONS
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

LOG_DIR="${RESULTS_BASE}/logs"
mkdir -p "$LOG_DIR"
abs_results="$(realpath "$RESULTS_BASE")"
TRACE_FILE="${RESULTS_BASE}/trace.json"   # one trace, replayed by every arm

CONFIG_FILE="$RESULTS_BASE/config.txt"
config_block() {
    echo "Experiment config - $(date)"
    echo "Backbone: $BACKBONE"
    echo "Client A (priority/victim): $VICTIM_TASK"
    echo "Client B (other/aggressor): $AGGRESSOR_TASK"
    echo "Number of phases: $NUM_PHASES"
    IFS=',' read -ra _VRPS <<< "$VICTIM_RPS_PHASES"
    for (( i=0; i<NUM_PHASES; i++ )); do
        echo "  Phase $(( i+1 )) (${DURATION_LIST[$i]}s): A @ ${_VRPS[$i]} rps, B @ ${AGGRESSOR_RPS_LIST[$i]} rps"
    done
    echo "Total duration: ${TOTAL_DURATION}s"
    echo "Conditions: $CONDITIONS"
    echo "Weight ratios (A:B): $WEIGHT_RATIOS"
    echo "Max batch: $MAX_BATCH_SIZE  batch wait: ${MAX_BATCH_WAIT_MS}ms  staging: gpu"
    echo "Warmup burst: ${WARMUP_BURST_SECS}s"
    echo "TPC mode: $TPC_MODE"
    echo "BFQ profile: $BFQ_PROFILE"
    echo "FMVisor slots/task: ${FM_SLOTS:-default}  backlog: ${FM_BACKLOG_CAP:-default}"
    echo "Results base: $RESULTS_BASE"
}
# Appended, not overwritten: a results dir can hold runs from several invocations.
if [[ -s "$CONFIG_FILE" ]]; then
    printf '\n----------------------------------------------------------------\n' >> "$CONFIG_FILE"
fi
config_block >> "$CONFIG_FILE"

echo "================================================================"
echo "  fair_share/tsfm — weighted fair-share experiment"
config_block | sed 's/^/  /'
echo "================================================================"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
DEVICE_PIDS=()
ACTIVE_PORTS=()

stop_devices() {
    local pids_to_wait=()
    for pid in "${DEVICE_PIDS[@]:-}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            echo "[run.sh] Stopping device PID=$pid (SIGTERM)" >&2
            kill "$pid" 2>/dev/null || true
            pids_to_wait+=("$pid")
        fi
    done
    local deadline=$((SECONDS + 12))
    for pid in "${pids_to_wait[@]:-}"; do
        while kill -0 "$pid" 2>/dev/null; do
            if [[ $SECONDS -ge $deadline ]]; then
                echo "[run.sh] WARNING: PID=$pid did not exit in 12s — sending SIGKILL" >&2
                kill -9 "$pid" 2>/dev/null || true
                break
            fi
            sleep 0.5
        done
        wait "$pid" 2>/dev/null || true
    done
    for port in "${ACTIVE_PORTS[@]:-}"; do
        pkill -f "device/main.py.*--port ${port}" 2>/dev/null || true
    done
    DEVICE_PIDS=()
    ACTIVE_PORTS=()
    sleep 2
}
trap 'stop_devices' EXIT

# start_device PORT SCHEDULER BATCH_SIZE TASK_RATES WORKER_MODE ISOLATION_MODE LOG [TPC_PARTITION]
# Every server stages inputs on the GPU (--staging gpu), as sharing_benefit/tpc.
start_device() {
    local port="$1" scheduler="$2" batch_size="$3" task_rates="$4"
    local worker_mode="$5" isolation_mode="$6" log="$7" tpc_partition="${8:-}"

    pkill -f "device/main.py.*--port ${port}" 2>/dev/null || true
    sleep 1

    local extra=()
    if [[ -n "$tpc_partition" ]]; then
        # shellcheck disable=SC2206
        extra+=(--tpc-mode "$TPC_MODE" --tpc-partition $tpc_partition)
    fi
    if [[ "$isolation_mode" == process ]]; then
        if [[ -n "$FM_SLOTS" ]]; then extra+=(--slots-per-task "$FM_SLOTS"); fi
        if [[ -n "$FM_BACKLOG_CAP" ]]; then extra+=(--task-backlog-cap "$FM_BACKLOG_CAP"); fi
    fi
    if [[ "$scheduler" == bfq ]]; then
        extra+=(--bfq-profile "$BFQ_PROFILE" --bfq-backbone "$BACKBONE")
    fi

    echo "[run.sh] Starting device port=$port scheduler=$scheduler bsize=$batch_size" \
         "isolation=$isolation_mode worker=$worker_mode rates=$task_rates${tpc_partition:+ tpcs=[$tpc_partition]}" >&2
    $PYTHON -u "$SERVING_DIR/device/main.py" \
        --port              "$port"              \
        --runtime-type      pytorch              \
        --cuda              "$CUDA_DEVICE"       \
        --scheduler-policy  "$scheduler"         \
        --max-batch-size    "$batch_size"        \
        --max-batch-wait-ms "$MAX_BATCH_WAIT_MS" \
        --task-rates        "$task_rates"        \
        --worker-mode       "$worker_mode"       \
        --isolation-mode    "$isolation_mode"    \
        --staging           gpu                  \
        ${extra[@]+"${extra[@]}"} \
        > "$log" 2>&1 &
    local pid=$!
    DEVICE_PIDS+=("$pid")
    ACTIVE_PORTS+=("$port")
    echo "[run.sh] PID=$pid  log=$log" >&2
    sleep "$DEVICE_STARTUP_WAIT"
}

# run_client RUN_NAME CONDITION_LABEL URL_ARGS...
run_client() {
    local run_name="$1" label="$2"; shift 2
    $PYTHON -u experiments/fair_share/tsfm/run.py \
        --backbone              "$BACKBONE"               \
        --victim-task           "$VICTIM_TASK"            \
        --aggressor-task        "$AGGRESSOR_TASK"         \
        --victim-rps-phases     "$VICTIM_RPS_PHASES"      \
        --aggressor-rps-phases  "$AGGRESSOR_RPS_PHASES"   \
        --phase-durations       "$PHASE_DURATIONS_CSV"    \
        --condition             "$label"                  \
        --warmup-burst-secs     "$WARMUP_BURST_SECS"      \
        --trace-file            "$TRACE_FILE"             \
        --exp-dir               "${RESULTS_BASE}/${run_name}" \
        "$@" \
    || echo "[run.sh] WARNING: run.py failed for $run_name — continuing"
}

write_run_config() {   # write_run_config RUN_NAME KEY=VALUE...
    local run_name="$1"; shift
    local out="${RESULTS_BASE}/${run_name}/run_config.json"
    mkdir -p "$(dirname "$out")"
    {
        echo "{"
        echo "  \"run\": \"${run_name}\","
        echo "  \"backbone\": \"${BACKBONE}\","
        echo "  \"victim_task\": \"${VICTIM_TASK}\","
        echo "  \"aggressor_task\": \"${AGGRESSOR_TASK}\","
        echo "  \"victim_rps_phases\": \"${VICTIM_RPS_PHASES}\","
        echo "  \"aggressor_rps_phases\": \"${AGGRESSOR_RPS_PHASES}\","
        echo "  \"phase_durations\": \"${PHASE_DURATIONS_CSV}\","
        echo "  \"max_batch_wait_ms\": ${MAX_BATCH_WAIT_MS},"
        echo "  \"staging\": \"gpu\","
        echo "  \"warmup_burst_secs\": ${WARMUP_BURST_SECS},"
        local kv
        for kv in "$@"; do
            echo "  \"${kv%%=*}\": \"${kv#*=}\","
        done
        echo "  \"cuda_device\": \"${CUDA_DEVICE}\""
        echo "}"
    } > "$out"
}

done_already() {   # done_already RUN_NAME
    if [[ -f "${RESULTS_BASE}/$1/latencies.csv" ]]; then
        echo "[run.sh] Skipping $1 — results already exist"
        return 0
    fi
    return 1
}

banner() {
    echo ""
    echo "================================================================"
    echo "  $*"
    echo "================================================================"
}

# ---------------------------------------------------------------------------
# Shared-backbone arm: one server for both tasks
#   run_shared RUN_NAME LABEL SCHEDULER BATCH WORKER ISOLATION TASK_RATES
# ---------------------------------------------------------------------------
run_shared() {
    local run_name="$1" label="$2" scheduler="$3" bsize="$4" worker="$5" isolation="$6" rates="$7"
    banner "$run_name  ($label: scheduler=$scheduler bsize=$bsize isolation=$isolation worker=$worker rates=$rates)"
    if done_already "$run_name"; then return 0; fi
    stop_devices
    start_device "$DEVICE_PORT" "$scheduler" "$bsize" "$rates" "$worker" "$isolation" \
                 "$LOG_DIR/device_${run_name}.log"
    run_client "$run_name" "$label" --device-url "localhost:${DEVICE_PORT}"
    write_run_config "$run_name" "condition=$label" "scheduler=$scheduler" "max_batch_size=$bsize" \
                     "isolation_mode=$isolation" "worker_mode=$worker" "task_rates=$rates" \
                     "bfq_profile=$([[ "$scheduler" == bfq ]] && echo "$BFQ_PROFILE")"
    stop_devices
}

# ---------------------------------------------------------------------------
# No-sharing arm: one server per task, optional TPC partition per task
#   run_no_sharing RUN_NAME LABEL [VICTIM_TPCS AGGRESSOR_TPCS]
# ---------------------------------------------------------------------------
run_no_sharing() {
    local run_name="$1" label="$2" v_tpcs="${3:-}" a_tpcs="${4:-}"
    banner "$run_name  ($label: 2 servers${v_tpcs:+, tpcs A=[$v_tpcs] B=[$a_tpcs]})"
    if done_already "$run_name"; then return 0; fi
    stop_devices
    local v_port="$DEVICE_PORT" a_port=$((DEVICE_PORT + 1))
    start_device "$v_port" fifo "$MAX_BATCH_SIZE" "${VICTIM_TASK}:1" inline shared \
                 "$LOG_DIR/device_${run_name}_victim.log" "$v_tpcs"
    start_device "$a_port" fifo "$MAX_BATCH_SIZE" "${AGGRESSOR_TASK}:1" inline shared \
                 "$LOG_DIR/device_${run_name}_aggressor.log" "$a_tpcs"
    run_client "$run_name" "$label" \
        --victim-url "localhost:${v_port}" --aggressor-url "localhost:${a_port}"
    write_run_config "$run_name" "condition=$label" "scheduler=fifo" "max_batch_size=$MAX_BATCH_SIZE" \
                     "isolation_mode=shared" "worker_mode=inline" \
                     "victim_tpcs=$v_tpcs" "aggressor_tpcs=$a_tpcs" "tpc_mode=$([[ -n "$v_tpcs" ]] && echo "$TPC_MODE" || echo none)"
    stop_devices
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# Weight-agnostic arms: once.
if want no_sharing; then run_no_sharing no_sharing BE; fi
if want fcfs; then
    run_shared fcfs S-BE fifo "$MAX_BATCH_SIZE" threaded shared "${VICTIM_TASK}:1,${AGGRESSOR_TASK}:1"
fi
if want fmvisor_fcfs; then
    run_shared fmvisor_fcfs FMVisor-FCFS fifo "$MAX_BATCH_SIZE" inline process "${VICTIM_TASK}:1,${AGGRESSOR_TASK}:1"
fi

# Weighted arms: once per ratio.
TOTAL_TPCS=""
for ratio in "${RATIO_LIST[@]}"; do
    WA="${ratio%%:*}"; WB="${ratio##*:}"
    tag="${WA}_${WB}"
    # w = 1/rps: w_A:w_B = WA:WB  <=>  rps_A:rps_B = WB:WA
    rates="${VICTIM_TASK}:${WB},${AGGRESSOR_TASK}:${WA}"

    if want no_sharing_tpc; then
        if [[ -z "$TOTAL_TPCS" ]]; then
            TOTAL_TPCS=$($PYTHON -c "
import torch
print(torch.cuda.get_device_properties('${CUDA_DEVICE}').multi_processor_count // 2)
")
            echo "[run.sh] Total TPCs on GPU: $TOTAL_TPCS"
        fi
        # TPCs split in proportion to the weights; each side gets >= 1.
        V_TPC=$(( TOTAL_TPCS * WA / (WA + WB) ))
        if (( V_TPC <= 0 )); then V_TPC=1; fi
        if (( V_TPC >= TOTAL_TPCS )); then V_TPC=$(( TOTAL_TPCS - 1 )); fi
        V_TPCS=$(seq -s ' ' 0 $((V_TPC - 1)))
        A_TPCS=$(seq -s ' ' "$V_TPC" $((TOTAL_TPCS - 1)))
        run_no_sharing "no_sharing_tpc_${tag}" SP "$V_TPCS" "$A_TPCS"
    fi
    if want stfq; then
        run_shared "stfq_${tag}"        S-STFQ      stfq 1                 threaded shared  "$rates"
    fi
    if want fmvisor_old; then
        run_shared "fmvisor_old_${tag}" FMVisor-Old stfq "$MAX_BATCH_SIZE" threaded shared  "$rates"
    fi
    if want fmvisor_stfq; then
        run_shared "fmvisor_stfq_${tag}" FMVisor-STFQ stfq 1           inline   process "$rates"
    fi
    if want fmvisor; then
        run_shared "fmvisor_${tag}"     FMVisor     bfq  "$MAX_BATCH_SIZE" inline   process "$rates"
    fi
done

echo ""
echo "[run.sh] All runs done. Results in $RESULTS_BASE"
echo "[run.sh] Plot: $PYTHON experiments/fair_share/tsfm/plot.py --results-base $RESULTS_BASE"
