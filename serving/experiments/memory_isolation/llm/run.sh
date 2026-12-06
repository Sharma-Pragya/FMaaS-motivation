#!/usr/bin/env bash
# memory_isolation/llm — does a surging app take the victim's KV cache?
#
# Two apps on one Qwen2.5-3B backbone, each with its own LoRA: A (victim) and
# B (surging). Both send Azure conversation requests (fair_share/llm_real's
# trace and settings). A keeps VICTIM_CONC requests in flight (closed loop: it
# always wants the same KV); B sends RATE_B req/s, then from RAMP_AT ramps to
# RATE_B_MAX over RAMP_S s, far more than the GPU serves (run.py).
#
#   mode          servers                                        KV per app
#   shared        1 (isolation-mode shared), both LoRAs, FIFO     none: one pool, first come
#                                                                 first served
#   fmvisor       1 (isolation-mode process), FIFO,               a budget: --task-mem-mb
#                 --task-mem-mb FM_CAP_MB per app                 FM_CAP_MB = its slots + its KV
#                                                                 allowance (device/llm_loop.py)
#   partitioned   1 per app, each with its own copy of the        its own engine's pool
#                 weights: PART_MODE=mig (default) one MIG slice
#                 (MIG_PROFILE) each; PART_MODE=split the whole
#                 GPU, GPU_MEM_UTIL/2 each (PART_TPC=1: and half
#                 the TPCs each, libsmctrl)
#
# Every engine gets GPU_MEM_UTIL of the memory it sees (the whole GPU, or its
# slice), so vLLM sizes its KV pool from what is left after the weights and
# the runtime: run.py's stats record weights, KV pool and device memory for
# plot.py's panel (b). MAX_NUM_SEQS is set high so that KV memory, not
# vLLM's limit on running requests, is what B's surge fills.
#
# FMvisor's budgets: FM_CAP_MB per app, or (unset) sized from vLLM's KV pool:
# a process-mode server is started once without budgets to read the pool
# (run.py --probe-kv), and each of the N_APPS=2 apps gets
#   FM_CAP_MB = KV pool x FM_KV_FRACTION / 2 + its slots (FM_SLOTS x one slot)
# (FM_KV_FRACTION 0.98 leaves room for the pool coming out slightly smaller on
# the next start). FM_SLOTS = MAX_NUM_SEQS / 2: each app at most half of
# vLLM's running requests, so neither can take the other's seats either.
#
# Run from serving/:
#   bash experiments/memory_isolation/llm/run.sh
#   python experiments/memory_isolation/llm/plot.py --exp-dir experiments/memory_isolation/llm/results
#
# Overrides:
#   MODES=shared,fmvisor,partitioned  PART_MODE=mig|split  PART_TPC=0  MIG_PROFILE=1g.16gb
#   BACKBONE=qwen2.5-3b ADAPTERS=A=qwenA,B=qwenB MAX_LORA_RANK=8 SERVICE=conversation
#   MAX_PROMPT=4096 MAX_OUTPUT=1024 MAX_MODEL_LEN=5200 GPU_MEM_UTIL=0.9 MAX_NUM_SEQS=1024
#   VLLM_ENGINE=v1 VLLM_V1_MP=1 VLLM_PREFIX_CACHING=off LLM_QUEUE_K=1 SCHEDULER=fifo
#   FM_CAP_MB=(from the probe) FM_KV_FRACTION=0.98 FM_SLOTS=MAX_NUM_SEQS/2 FM_BACKLOG_CAP=102400
#   FM_MAX_PROMPT_LEN=4200
#   VICTIM_CONC=64 (0: open loop at RATE_A=4) RATE_B=1 RATE_B_MAX=30 RAMP_AT=60 RAMP_S=30
#   DURATION=240 SEED=7 WARMUP_BURST_SECS=15
#   CUDA_DEVICE=cuda:0 BASE_PORT=8100 CONDA_ENV=fmtk-bw EXP_DIR=experiments/memory_isolation/llm/results
#   MIG_MANAGE=1 (0: make / remove the slices yourself; MIG_UUIDS=MIG-...,MIG-...)
#
# MIG (as memory_isolation/vision): the other modes go first with MIG off, then
# MIG is turned on with 2 x MIG_PROFILE (nvidia-smi, sudo unless root), the
# partitioned run goes, and MIG is turned off again (also if the script stops
# early). vLLM takes a MIG slice's UUID only with serving/sitecustomize.py
# loaded (it is on PYTHONPATH here; checked before the run).

set -euo pipefail

SERVING_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$SERVING_DIR"
EXP="experiments/memory_isolation/llm"

# Environment (as fair_share/llm_real/server_lib.sh). serving/ first: device/,
# site_manager/ and sitecustomize.py (vLLM on a MIG slice).
FMTK_DIR="${FMTK_DIR:-../../FMTK}"
FMAAS_DIR="${FMAAS_DIR:-..}"
[[ "$FMTK_DIR" = /* ]] || FMTK_DIR="$(cd "$SERVING_DIR/$FMTK_DIR" && pwd)"
[[ "$FMAAS_DIR" = /* ]] || FMAAS_DIR="$(cd "$SERVING_DIR/$FMAAS_DIR" && pwd)"
export PYTHONPATH="${SERVING_DIR}:${FMTK_DIR}/src:${FMAAS_DIR}:${PYTHONPATH:-}"
CONDA_ENV="${CONDA_ENV:-fmtk-bw}"
if [[ -z "${PYTHON:-}" ]]; then
    if command -v conda &> /dev/null; then PYTHON="conda run --no-capture-output -n ${CONDA_ENV} python"
    else PYTHON=python; fi
fi

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODES="${MODES:-shared,fmvisor,partitioned}"
PART_MODE="${PART_MODE:-mig}"
PART_TPC="${PART_TPC:-0}"
VICTIM=A; SURGING=B; N_APPS=2
BACKBONE="${BACKBONE:-qwen2.5-3b}"
ADAPTERS="${ADAPTERS:-$VICTIM=qwenA,$SURGING=qwenB}"
MAX_LORA_RANK="${MAX_LORA_RANK:-8}"
SERVICE="${SERVICE:-conversation}"
MAX_PROMPT="${MAX_PROMPT:-4096}"
MAX_OUTPUT="${MAX_OUTPUT:-1024}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-5200}"            # MAX_PROMPT + MAX_OUTPUT + margin
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1024}"
VLLM_ENGINE="${VLLM_ENGINE:-v1}"
VLLM_V1_MP="${VLLM_V1_MP:-1}"
VLLM_PREFIX_CACHING="${VLLM_PREFIX_CACHING:-off}"  # filler prompts would share prefixes
LLM_QUEUE_K="${LLM_QUEUE_K:-1}"
SCHEDULER="${SCHEDULER:-fifo}"
FM_SLOTS="${FM_SLOTS:-$(( MAX_NUM_SEQS / N_APPS ))}"
FM_BACKLOG_CAP="${FM_BACKLOG_CAP:-102400}"
FM_MAX_PROMPT_LEN="${FM_MAX_PROMPT_LEN:-4200}"     # >= MAX_PROMPT (templated)
FM_KV_FRACTION="${FM_KV_FRACTION:-0.98}"
FM_CAP_MB="${FM_CAP_MB:-}"
VICTIM_CONC="${VICTIM_CONC:-64}"
RATE_A="${RATE_A:-4}"
RATE_B="${RATE_B:-1}"
RATE_B_MAX="${RATE_B_MAX:-30}"
RAMP_AT="${RAMP_AT:-60}"
RAMP_S="${RAMP_S:-30}"
DURATION="${DURATION:-240}"
SEED="${SEED:-7}"
WARMUP_BURST_SECS="${WARMUP_BURST_SECS:-15}"
CUDA_DEVICE="${CUDA_DEVICE:-cuda:0}"
GPU_INDEX="${CUDA_DEVICE##*:}"; [[ "$GPU_INDEX" =~ ^[0-9]+$ ]] || GPU_INDEX=0
BASE_PORT="${BASE_PORT:-8100}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
DEPLOY_TIMEOUT="${DEPLOY_TIMEOUT:-1800}"
MIG_MANAGE="${MIG_MANAGE:-1}"
MIG_PROFILE="${MIG_PROFILE:-1g.16gb}"
MIG_WAIT="${MIG_WAIT:-120}"
EXP_DIR="${EXP_DIR:-$EXP/results}"
LOG_DIR="$EXP_DIR/logs"
mkdir -p "$LOG_DIR"

case "$PART_MODE" in mig|split) ;; *) echo "[run.sh] PART_MODE must be mig or split"; exit 1 ;; esac
if (( FM_SLOTS < 1 )); then echo "[run.sh] FM_SLOTS must be >= 1"; exit 1; fi

echo "================================================================"
echo "  memory_isolation/llm   modes=$MODES  (partitioned: $PART_MODE)"
echo "  $BACKBONE  adapters $ADAPTERS (rank $MAX_LORA_RANK)  $SERVICE: prompt<=$MAX_PROMPT output<=$MAX_OUTPUT"
echo "  vLLM $VLLM_ENGINE (mp=$VLLM_V1_MP) gpu_mem_util=$GPU_MEM_UTIL max_num_seqs=$MAX_NUM_SEQS  sched=$SCHEDULER"
if (( VICTIM_CONC > 0 )); then _a="$VICTIM_CONC in flight"; else _a="$RATE_A req/s"; fi
echo "  $VICTIM: $_a   $SURGING: $RATE_B -> $RATE_B_MAX req/s at ${RAMP_AT}s (+${RAMP_S}s)   ${DURATION}s"
echo "  fmvisor: ${FM_CAP_MB:-auto} MB per app, $FM_SLOTS slots, backlog $FM_BACKLOG_CAP"
echo "  results: $EXP_DIR"
echo "================================================================"

# ---------------------------------------------------------------------------
# Servers
# ---------------------------------------------------------------------------
PIDS=(); PORTS=(); LOGS=()

stop_servers() {
    local pid deadline port     # local: bash functions see their callers' locals
    for pid in "${PIDS[@]:-}"; do [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true; done
    deadline=$((SECONDS + 30))
    for pid in "${PIDS[@]:-}"; do
        [[ -n "$pid" ]] || continue
        while kill -0 "$pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 1; done
        kill -9 "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        # setsid: the server's group, vLLM's EngineCore and task processes included
        if pgrep -g "$pid" >/dev/null 2>&1; then
            kill -TERM -- "-$pid" 2>/dev/null || true; sleep 3; kill -KILL -- "-$pid" 2>/dev/null || true
        fi
    done
    for port in "${PORTS[@]:-}"; do
        [[ -n "$port" ]] && pkill -f "device/main.py.*--port ${port}( |$)" 2>/dev/null || true
    done
    PIDS=(); PORTS=(); LOGS=()
    sleep 3
}
MIG_TURNED_ON=0
on_exit() { stop_servers; if [[ "$MIG_TURNED_ON" == 1 ]]; then mig_off || true; fi; }
trap on_exit EXIT

# start_server PORT LOG ISOLATION_MODE GPU_MEM_UTIL [CUDA_VISIBLE_DEVICES] [CAP_MB] [TPC_SHARE]
start_server() {
    local port="$1" log="$2" mode="$3" util="$4" visible="${5:-}" cap="${6:-}" tpc="${7:-}"
    local cuda="$CUDA_DEVICE" envs=() extra=()
    if [[ "$mode" == process ]]; then
        extra+=(--max-tasks 8 --slots-per-task "$FM_SLOTS" --task-backlog-cap "$FM_BACKLOG_CAP"
                --llm-max-prompt-len "$FM_MAX_PROMPT_LEN")
        [[ -n "$cap" ]] && extra+=(--task-mem-mb "$cap")
    fi
    [[ -n "$tpc" ]] && extra+=(--tpc-mode libsmctrl --tpc-share "$tpc")
    if [[ -n "$visible" ]]; then envs=(env "CUDA_VISIBLE_DEVICES=$visible"); cuda="cuda:0"; fi
    pkill -f "device/main.py.*--port ${port}( |$)" 2>/dev/null || true
    ${envs[@]+"${envs[@]}"} setsid $PYTHON -u "$SERVING_DIR/device/main.py" \
        --port "$port" --runtime-type vllm --cuda "$cuda" --scheduler-policy "$SCHEDULER" \
        --gpu-memory-utilization "$util" --max-model-len "$MAX_MODEL_LEN" \
        --max-new-tokens "$MAX_OUTPUT" --ignore-eos --max-lora-rank "$MAX_LORA_RANK" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --vllm-driver step --vllm-engine "$VLLM_ENGINE" --vllm-v1-mp "$VLLM_V1_MP" \
        --vllm-prefix-caching "$VLLM_PREFIX_CACHING" --llm-queue-k "$LLM_QUEUE_K" \
        --staging gpu --worker-mode inline --isolation-mode "$mode" \
        ${extra[@]+"${extra[@]}"} > "$log" 2>&1 &
    PIDS+=("$!"); PORTS+=("$port"); LOGS+=("$log")
    echo "[run.sh] server port=$port pid=$! mode=$mode util=$util${visible:+ CUDA_VISIBLE_DEVICES=$visible}${cap:+ task-mem-mb=$cap}${tpc:+ tpc=$tpc} log=$log"
}

wait_servers() {
    local deadline=$((SECONDS + STARTUP_TIMEOUT)) i
    for i in "${!PIDS[@]}"; do
        until grep -q "gRPC runtime listening" "${LOGS[$i]}" 2>/dev/null; do
            if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
                echo "[run.sh] server on port ${PORTS[$i]} exited during startup:"; tail -n 20 "${LOGS[$i]}"; return 1
            fi
            if (( SECONDS > deadline )); then
                echo "[run.sh] server on port ${PORTS[$i]} not up after ${STARTUP_TIMEOUT}s"; return 1
            fi
            sleep 2
        done
    done
}

check_servers() {
    local i
    for i in "${!PIDS[@]}"; do
        kill -0 "${PIDS[$i]}" 2>/dev/null \
            || echo "[run.sh] WARNING: server on port ${PORTS[$i]} exited during the run (see ${LOGS[$i]})"
    done
}

# ---------------------------------------------------------------------------
# MIG (memory_isolation/vision/run.sh)
# ---------------------------------------------------------------------------
mig_enabled() {
    nvidia-smi -i "$GPU_INDEX" --query-gpu=mig.mode.current --format=csv,noheader 2>/dev/null | grep -qi enabled
}
have_slices() { (( $(nvidia-smi -L 2>/dev/null | grep -c 'MIG-' || true) >= N_APPS )); }
SUDO=""; [[ "$(id -u)" == 0 ]] || SUDO=sudo

mig_on() {
    local profiles="" i n
    for ((i = 0; i < N_APPS; i++)); do profiles+="${profiles:+,}$MIG_PROFILE"; done
    echo "[run.sh] MIG on: GPU $GPU_INDEX, $N_APPS x $MIG_PROFILE"
    $SUDO nvidia-smi -i "$GPU_INDEX" -mig 1
    if ! mig_enabled; then
        echo "[run.sh] MIG mode is pending (a GPU reset or reboot may be needed); not running partitioned"
        return 1
    fi
    MIG_TURNED_ON=1
    # Slices can be made only once no process has the GPU open: wait for the
    # earlier runs' processes to go, then retry a few times.
    local deadline=$((SECONDS + MIG_WAIT)) apps try
    while :; do
        apps=$(nvidia-smi -i "$GPU_INDEX" --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)
        if [[ -z "$apps" ]]; then
            local pids
            pids=$(fuser "/dev/nvidia$GPU_INDEX" 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$' \
                   | while read -r p; do [[ "$(stat -c %U /proc/$p 2>/dev/null)" == "$USER" ]] && echo "$p"; done || true)
            [[ -n "$pids" ]] && apps=$(ps -o pid=,cmd= -p "$(paste -sd, <<< "$pids")" 2>/dev/null || true)
        fi
        [[ -z "$apps" ]] && break
        if (( SECONDS > deadline )); then echo "[run.sh] GPU still in use after ${MIG_WAIT}s by:"; echo "$apps"; break; fi
        sleep 2
    done
    for try in 1 2 3 4 5; do
        $SUDO nvidia-smi mig -i "$GPU_INDEX" -cgi "$profiles" -C && break
        echo "[run.sh] creating MIG slices failed (try $try/5); retrying in 10 s"; sleep 10
    done
    n=$(nvidia-smi -L | grep -c 'MIG-' || true)
    echo "[run.sh] $n MIG slice(s):"; nvidia-smi -L | grep 'MIG-' || true
    (( n >= N_APPS )) || { echo "[run.sh] need $N_APPS slices"; return 1; }
}

mig_off() {
    echo "[run.sh] MIG off: GPU $GPU_INDEX"
    $SUDO nvidia-smi mig -i "$GPU_INDEX" -dci 2>/dev/null || true
    $SUDO nvidia-smi mig -i "$GPU_INDEX" -dgi 2>/dev/null || true
    $SUDO nvidia-smi -i "$GPU_INDEX" -mig 0
    MIG_TURNED_ON=0
}

mig_uuids() {
    if [[ -n "${MIG_UUIDS:-}" ]]; then tr ',' ' ' <<< "$MIG_UUIDS"; return; fi
    nvidia-smi -L 2>/dev/null | grep -o 'MIG-[0-9a-fA-F-]*' | tr '\n' ' '
}

mig_shim_ok() {
    CUDA_VISIBLE_DEVICES=MIG-preflight FMAAS_MIG_COMPAT_QUIET=1 \
        $PYTHON -c 'import sitecustomize as s; raise SystemExit(0 if getattr(s, "MIG_COMPAT_ACTIVE", False) else 1)' 2>/dev/null
}

# ---------------------------------------------------------------------------
# FMvisor's per-app budget
# ---------------------------------------------------------------------------
# One slot: prompt ids (FM_MAX_PROMPT_LEN), its length, output ids (MAX_OUTPUT + 1), int32.
SLOT_MB=$(awk -v p="$FM_MAX_PROMPT_LEN" -v o="$MAX_OUTPUT" -v n="$FM_SLOTS" \
          'BEGIN { printf "%.3f", n * 4 * (p + 1 + o + 1) / 1048576 }')

probe_cap_mb() {
    local port="$BASE_PORT" log="$LOG_DIR/probe_kv_p${BASE_PORT}.log" out kv
    stop_servers
    start_server "$port" "$log" process "$GPU_MEM_UTIL"
    wait_servers || { stop_servers; return 1; }
    out=$($PYTHON -u "$EXP/run.py" --mode probe --probe-kv \
          --task-urls "$VICTIM=localhost:$port,$SURGING=localhost:$port" \
          --backbone "$BACKBONE" --adapters "$ADAPTERS" --deploy-timeout "$DEPLOY_TIMEOUT" \
          --exp-dir "$EXP_DIR" 2>&1 | tee -a "$LOG_DIR/probe_kv.log" | grep -o 'KV_POOL_MB=[0-9]*' | tail -1)
    stop_servers
    kv="${out#KV_POOL_MB=}"
    [[ -n "$kv" && "$kv" -gt 0 ]] || { echo "[run.sh] could not read vLLM's KV pool (see $LOG_DIR/probe_kv.log)"; return 1; }
    FM_CAP_MB=$(awk -v kv="$kv" -v f="$FM_KV_FRACTION" -v n="$N_APPS" -v s="$SLOT_MB" \
                'BEGIN { printf "%d", kv * f / n + s }')
    echo "[run.sh] vLLM KV pool ${kv} MB -> FM_CAP_MB=${FM_CAP_MB} per app (${SLOT_MB} MB of it slots)"
}

# ---------------------------------------------------------------------------
# One mode
# ---------------------------------------------------------------------------
run_mode() {
    local mode="$1" urls="" uuids=() util="$GPU_MEM_UTIL" isol=shared cap="" i port
    stop_servers
    case "$mode" in
        shared)
            start_server "$BASE_PORT" "$LOG_DIR/${mode}_p${BASE_PORT}.log" shared "$util"
            urls="$VICTIM=localhost:$BASE_PORT,$SURGING=localhost:$BASE_PORT"
            ;;
        fmvisor)
            isol=process
            if [[ -z "$FM_CAP_MB" ]]; then probe_cap_mb || return 1; fi
            cap="$VICTIM=$FM_CAP_MB,$SURGING=$FM_CAP_MB"
            start_server "$BASE_PORT" "$LOG_DIR/${mode}_p${BASE_PORT}.log" process "$util" "" "$cap"
            urls="$VICTIM=localhost:$BASE_PORT,$SURGING=localhost:$BASE_PORT"
            ;;
        partitioned)
            local apps=("$VICTIM" "$SURGING")
            if [[ "$PART_MODE" == mig ]]; then
                read -ra uuids <<< "$(mig_uuids)"
                (( ${#uuids[@]} >= N_APPS )) || { echo "[run.sh] ${#uuids[@]} MIG slices, need $N_APPS"; return 1; }
            else
                util=$(awk -v u="$GPU_MEM_UTIL" -v n="$N_APPS" 'BEGIN { printf "%.4f", u / n }')
            fi
            for i in "${!apps[@]}"; do
                port=$((BASE_PORT + i))
                start_server "$port" "$LOG_DIR/${mode}_p${port}.log" shared "$util" "${uuids[$i]:-}" "" \
                    "$([[ "$PART_MODE" == split && "$PART_TPC" == 1 ]] && echo "$i/$N_APPS")"
                urls+="${urls:+,}${apps[$i]}=localhost:$port"
            done
            ;;
        *) echo "[run.sh] unknown mode: $mode"; return 1 ;;
    esac
    wait_servers || { stop_servers; return 1; }
    local gpu; gpu=$(nvidia-smi -i "$GPU_INDEX" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
    # Each engine is built when run.py deploys it, one server after another.
    $PYTHON -u "$EXP/run.py" --mode "$mode" --task-urls "$urls" \
        --victim "$VICTIM" --surging "$SURGING" --backbone "$BACKBONE" --adapters "$ADAPTERS" \
        --service "$SERVICE" --max-prompt "$MAX_PROMPT" --max-output "$MAX_OUTPUT" \
        --victim-conc "$VICTIM_CONC" --rate-a "$RATE_A" --rate-b "$RATE_B" --rate-b-max "$RATE_B_MAX" \
        --ramp-at "$RAMP_AT" --ramp-s "$RAMP_S" --duration "$DURATION" --seed "$SEED" \
        --warmup-burst-secs "$WARMUP_BURST_SECS" --deploy-timeout "$DEPLOY_TIMEOUT" \
        --extra "{\"isolation_mode\": \"$isol\", \"gpu_mem_util\": $util, \"max_num_seqs\": $MAX_NUM_SEQS, \"scheduler\": \"$SCHEDULER\", \"vllm_engine\": \"$VLLM_ENGINE\", \"vllm_v1_mp\": $VLLM_V1_MP, \"part_mode\": \"$([[ $mode == partitioned ]] && echo "$PART_MODE" || echo "")\", \"part_tpc\": $PART_TPC, \"mig_profile\": \"$([[ $mode == partitioned && $PART_MODE == mig ]] && echo "$MIG_PROFILE" || echo "")\", \"fm_cap_mb\": \"${cap}\", \"fm_slots\": $FM_SLOTS, \"fm_backlog_cap\": $FM_BACKLOG_CAP, \"max_lora_rank\": $MAX_LORA_RANK, \"gpu\": \"$gpu\"}" \
        --exp-dir "$EXP_DIR" 2>&1 | tee "$LOG_DIR/run_${mode}.log" \
        || echo "[run.sh] WARNING: $mode failed"
    check_servers
    stop_servers
}

# partitioned on MIG goes last, with MIG on; the rest first, with MIG off.
IFS=',' read -ra ALL <<< "$MODES"
FIRST=(); RUN_MIG=0
for m in "${ALL[@]}"; do
    if [[ "$m" == partitioned && "$PART_MODE" == mig ]]; then RUN_MIG=1; else FIRST+=("$m"); fi
done
if [[ "$RUN_MIG" == 1 ]] && ! mig_shim_ok; then
    echo "[run.sh] ERROR: PART_MODE=mig needs serving/sitecustomize.py on PYTHONPATH (vLLM and"
    echo "         MIG slice UUIDs). PYTHONPATH=$PYTHONPATH   Or use PART_MODE=split."
    exit 1
fi
if [[ "$MIG_MANAGE" == 1 ]] && (( ${#FIRST[@]} )) && mig_enabled; then
    echo "[run.sh] MIG is on; turning it off for the non-MIG runs"; mig_off
fi
for m in "${FIRST[@]+"${FIRST[@]}"}"; do
    echo; echo "######## $m ########"
    run_mode "$m" || true
done
if [[ "$RUN_MIG" == 1 ]]; then
    if [[ "$MIG_MANAGE" != 1 ]] || have_slices || mig_on; then
        echo; echo "######## partitioned (MIG) ########"
        run_mode partitioned || true
    fi
    if [[ "$MIG_MANAGE" == 1 && "$MIG_TURNED_ON" == 1 ]]; then mig_off; fi
fi

echo
$PYTHON "$EXP/plot.py" --exp-dir "$EXP_DIR" || echo "[run.sh] plot failed; run: python $EXP/plot.py --exp-dir $EXP_DIR"
