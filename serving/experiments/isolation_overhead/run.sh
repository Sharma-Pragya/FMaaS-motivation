#!/usr/bin/env bash
# isolation_overhead — single-task overhead of each serving arm.
#
# One task, one server, closed loop (next request only after the previous one
# completes). Arms and their server settings match sharing_benefit/tpc/run.sh:
#
#   arm      paper    --isolation-mode  scheduler  worker    staging
#   st       ST       shared            fifo       inline    gpu   (= single_{task})
#   shared   Share    shared            fifo       threaded  gpu   (= sharing)
#   fmvisor  FMVisor  process           stfq       (task process; always stages)
#   none     -        none              -          inline    -     reference only:
#                                                                  batcher bypassed
#
# Starts a fresh device server per arm and appends one row per run to
# $EXP_DIR/summary.csv. GPU memory per run is also read from nvidia-smi (sum
# over every process on the GPU), so the GPU must not be shared during a run.
#
# Run from serving/:
#   bash experiments/isolation_overhead/run.sh
#
# Run a single arm:
#   ARMS="fmvisor" bash experiments/isolation_overhead/run.sh
#
# Sweep multiple TSFM backbones:
#   TSFM_BACKBONES="momentbase momentlarge" bash experiments/isolation_overhead/run.sh
#
# Vision only:
#   TSFM_BACKBONES="" VISION_BACKBONES="dinov2small" VISION_TASKS="nyudepth vocseg" \
#     bash experiments/isolation_overhead/run.sh
#
# Single mode, single (backbone, task):
#   TSFM_BACKBONES="momentbase" TSFM_TASKS="ecgclass" VISION_BACKBONES="" \
#     ARMS="st" bash experiments/isolation_overhead/run.sh

set -euo pipefail

SERVING_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$SERVING_DIR"

# Conda environment for Python
CONDA_ENV="${CONDA_ENV:-fmtk}"

# Project directories (can be relative or absolute)
# Default: FMTK is sibling directory of FMaaS-motivation, FMAAS_DIR is parent of serving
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
    echo "Please set: export FMTK_DIR=/path/to/FMTK"
    exit 1
fi
if [[ ! -d "$FMAAS_DIR" ]]; then
    echo "ERROR: FMAAS_DIR not found at: $FMAAS_DIR"
    echo "Please set: export FMAAS_DIR=/path/to/FMaaS-motivation"
    exit 1
fi

export PYTHONPATH="${FMTK_DIR}/src:${FMAAS_DIR}:${PYTHONPATH:-}"

# ── Config ────────────────────────────────────────────────────────────────
ARMS="${ARMS:-st shared fmvisor}"
# Sweep groups: each group runs every (backbone × task) combination.
# Override TSFM_BACKBONES/TSFM_TASKS or VISION_BACKBONES/VISION_TASKS to add/skip.
# To skip a whole modality, set its BACKBONES to "" (e.g. VISION_BACKBONES="").
TSFM_BACKBONES="${TSFM_BACKBONES:-"momentlarge papageip"}"
TSFM_TASKS="${TSFM_TASKS:-ecgclass}"
VISION_BACKBONES="${VISION_BACKBONES:-"dinobase swinlarge"}"
VISION_TASKS="${VISION_TASKS:-nyudepth}"
DEVICE_PORT="${DEVICE_PORT:-8000}"
CUDA_DEVICE="${CUDA_DEVICE:-cuda:0}"
DURATION="${DURATION:-60}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"
MAX_BATCH_WAIT_MS="${MAX_BATCH_WAIT_MS:-0}"
DEVICE_STARTUP_WAIT="${DEVICE_STARTUP_WAIT:-10}"
if [[ -z "${EXP_DIR:-}" ]]; then
    # GPU tag from the device name, as sharing_benefit/tpc does: "Tesla T4" -> t4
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
    EXP_DIR="experiments/isolation_overhead/${GPU_TAG}/results"
fi

# Python executable: prefer conda run, fall back to plain python
if command -v conda &> /dev/null; then
    PYTHON="${PYTHON:-conda run --no-capture-output -n ${CONDA_ENV} python}"
else
    PYTHON="${PYTHON:-python}"
fi

LOG_DIR="experiments/isolation_overhead/logs"
mkdir -p "$LOG_DIR"

echo "════════════════════════════════════════════════════════════════"
echo "  isolation_overhead experiment"
echo "════════════════════════════════════════════════════════════════"
echo "  Arms       : $ARMS"
echo "  TSFM       : backbones=[$TSFM_BACKBONES]  tasks=[$TSFM_TASKS]"
echo "  Vision     : backbones=[$VISION_BACKBONES]  tasks=[$VISION_TASKS]"
echo "  Duration   : ${DURATION}s"
echo "  Summary    : $EXP_DIR/summary.csv"
echo "════════════════════════════════════════════════════════════════"

DEVICE_PID=""

arm_settings() {
    # Echoes "<isolation_mode> <scheduler_policy> <worker_mode> <staging>"
    # for an arm ("-" = flag not passed). Same wiring as sharing_benefit/tpc.
    case "$1" in
        st)      echo "shared  fifo        inline   gpu" ;;
        shared)  echo "shared  fifo        threaded gpu" ;;
        fmvisor) echo "process stfq        inline   -"   ;;  # process mode always stages; --worker-mode ignored
        none)    echo "none    round_robin inline   -"   ;;  # batcher bypassed; scheduler cosmetic
        *) echo "[ERR] unknown arm: $1" >&2; exit 2 ;;
    esac
}

start_device() {
    local arm="$1"
    local iso sched worker staging
    read -r iso sched worker staging <<< "$(arm_settings "$arm")"
    local staging_args=""
    [[ "$staging" != "-" ]] && staging_args="--staging $staging"
    local log="$LOG_DIR/device_${arm}_${BACKBONE}_${TASK}.log"
    echo "[INFO] Starting device (arm=$arm isolation=$iso sched=$sched worker=$worker staging=$staging) on port $DEVICE_PORT ..."
    # shellcheck disable=SC2086
    $PYTHON -u "$SERVING_DIR/device/main.py" \
        --port              "$DEVICE_PORT"       \
        --cuda              "$CUDA_DEVICE"       \
        --runtime-type      pytorch              \
        --max-batch-size    "$MAX_BATCH_SIZE"    \
        --max-batch-wait-ms "$MAX_BATCH_WAIT_MS" \
        --scheduler-policy  "$sched"             \
        --worker-mode       "$worker"            \
        --isolation-mode    "$iso"               \
        --task-rates        "${TASK}:1"          \
        $staging_args \
        > "$log" 2>&1 &
    DEVICE_PID=$!
    echo "[INFO] Device PID=$DEVICE_PID  log=$log"
    sleep "$DEVICE_STARTUP_WAIT"
}

stop_device() {
    if [[ -n "${DEVICE_PID:-}" ]]; then
        echo "[INFO] Stopping device (PID=$DEVICE_PID)"
        kill "$DEVICE_PID" 2>/dev/null || true
        wait "$DEVICE_PID" 2>/dev/null || true
        DEVICE_PID=""
    fi
    pkill -f "device/main.py.*--port ${DEVICE_PORT}" 2>/dev/null || true
    sleep 2
    # fmvisor's backbone / task processes are children of the server and do not
    # match the pkill pattern above. Wait for the GPU to empty so the next run
    # (and its nvidia-smi memory reading) starts clean; after 30s, kill what is
    # left (only our own processes can be killed).
    local gpu_idx="${CUDA_DEVICE##*:}" left="" i
    for ((i=0; i<30; i++)); do
        left=$(nvidia-smi -i "$gpu_idx" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
        [[ -z "$left" ]] && return 0
        sleep 1
    done
    echo "[WARN] processes still on GPU $gpu_idx after stop: $(echo $left) — killing" >&2
    for pid in $left; do kill -9 "$pid" 2>/dev/null || true; done
    sleep 2
}

trap 'stop_device' EXIT

run_group() {
    # $1 = group label (tsfm/vision); $2 = backbones; $3 = tasks
    local label="$1" backbones="$2" tasks="$3"
    [[ -z "$backbones" || -z "$tasks" ]] && { echo "[INFO] Skipping $label (empty backbones or tasks)"; return; }

    for BACKBONE in $backbones; do
        for TASK in $tasks; do
            for ARM in $ARMS; do
                local iso
                read -r iso _ <<< "$(arm_settings "$ARM")"
                echo ""
                echo "════════════════════════════════════════════════════════════════"
                echo "[RUN] group=$label backbone=$BACKBONE task=$TASK arm=$ARM (isolation=$iso)"
                echo "════════════════════════════════════════════════════════════════"

                start_device "$ARM"

                $PYTHON -u experiments/isolation_overhead/run.py \
                    --device-url     "localhost:${DEVICE_PORT}" \
                    --backbone       "$BACKBONE"                \
                    --task           "$TASK"                    \
                    --duration       "$DURATION"                \
                    --arm            "$ARM"                     \
                    --isolation-mode "$iso"                     \
                    --cuda-index     "${CUDA_DEVICE##*:}"       \
                    --exp-dir        "$EXP_DIR"

                stop_device
                echo "[INFO] [$label/$BACKBONE/$TASK/$ARM] done. Pausing 3s ..."
                sleep 3
            done
        done
    done
}

run_group "tsfm"   "$TSFM_BACKBONES"   "$TSFM_TASKS"
run_group "vision" "$VISION_BACKBONES" "$VISION_TASKS"

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "[INFO] All arms complete."
echo "[INFO] Results: $EXP_DIR/summary.csv"
echo "════════════════════════════════════════════════════════════════"
