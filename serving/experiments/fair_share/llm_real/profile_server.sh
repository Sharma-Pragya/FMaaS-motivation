#!/usr/bin/env bash
# fair_share/llm_real — Step 2 (server): profile the token costs BFQ charges
# through the FMVisor server itself — the same server, engine and settings as
# the experiment's arms (server_lib.sh) — instead of a separate offline vLLM
# engine (profile.sh). The server runs FCFS with its step log on;
# profile_server.py drives it through fixed-size load points; then
# fit_server_profile.py fits the costs from the step log and writes costs.json.
#
# Configs (one server each, adapters shaped like the experiment's):
#   B  rank-64 LoRA engine, plain model            the plain tenant
#   C  rank-8 engine, rank-8 LoRA (qwenA)          the rank-8 tenant
#   D  rank-64 engine, rank-64 LoRA (qwenA_r64)    the rank-64 tenant
#   E  rank-64 engine, qwenA_r64 + plain, half each   mixed batch
#   B256, D256, E256   the same as B, D, E on a rank-256 engine with qwenA_r256
#                      (make_adapter.py; CASE=adapter_r256)
#
# Output: <gpu>/server_profile/<cfg>/{device.log, device.steps.jsonl, points.json,
#         client.log} and <gpu>/server_profile/costs.json (run.sh reads it).
# A config whose points.json has every point is skipped (rerun resumes; delete
# the config's dir to redo it).
#
# Run (from anywhere):
#   bash experiments/fair_share/llm_real/profile_server.sh            # ~6 min per config
#   QUICK=1 bash experiments/fair_share/llm_real/profile_server.sh    # ~3.5 min per config
#
# Environment (optional): CONFIGS "B C D E" (add B256 D256 E256 for rank 256)   QUICK 0   OUT_DIR (<gpu>/server_profile)
#   plus server_lib.sh's (CUDA_DEVICE, DEVICE_PORT, GPU_MEM_UTIL, MAX_MODEL_LEN, ...)

set -euo pipefail

SERVING_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$SERVING_DIR"
EXP="experiments/fair_share/llm_real"
STEP_LOG=1
source "$SERVING_DIR/$EXP/server_lib.sh"

CONFIGS="${CONFIGS:-B C D E}"
QUICK="${QUICK:-0}"
OUT_DIR="${OUT_DIR:-$EXP/$GPU_TAG/server_profile}"
QUICK_ARG=""; if [[ "$QUICK" == 1 ]]; then QUICK_ARG=--quick; fi
N_POINTS=$($PYTHON -c "import ast,re,sys; s=open('$EXP/profile_server.py').read(); print(len(ast.literal_eval(re.search(r'POINTS = (\[.*?\n\])', s, re.S).group(1))))" | tail -1)

echo "[profile_server] GPU $GPU_TAG ($(nvidia-smi -i "${CUDA_DEVICE##*:}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1))"
echo "[profile_server] configs: $CONFIGS   quick: $QUICK   -> $OUT_DIR"

for cfg in $CONFIGS; do
    case "$cfg" in
        B) tasks=qwenB;       adapters="qwenB=none";                   MAX_LORA_RANK=64 ;;
        C) tasks=qwenA;       adapters="qwenA=qwenA";                  MAX_LORA_RANK=8 ;;
        D) tasks=qwenA;       adapters="qwenA=qwenA_r64";              MAX_LORA_RANK=64 ;;
        E) tasks=qwenA,qwenB; adapters="qwenA=qwenA_r64,qwenB=none";   MAX_LORA_RANK=64 ;;
        B256) tasks=qwenB;       adapters="qwenB=none";                 MAX_LORA_RANK=256 ;;
        D256) tasks=qwenA;       adapters="qwenA=qwenA_r256";           MAX_LORA_RANK=256 ;;
        E256) tasks=qwenA,qwenB; adapters="qwenA=qwenA_r256,qwenB=none"; MAX_LORA_RANK=256 ;;
        *) echo "ERROR: unknown config $cfg (B C D E B256 D256 E256)" >&2; exit 1 ;;
    esac
    dir="$OUT_DIR/$cfg"
    have=$($PYTHON -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$dir/points.json" 2>/dev/null | tail -1 || echo 0)
    if [[ "${have:-0}" == "$N_POINTS" ]]; then echo "[profile_server] $cfg done ($dir), skipping"; continue; fi
    printf '\n================================================================\n  config %s: tasks %s, adapters %s, max rank %s\n================================================================\n' \
        "$cfg" "$tasks" "$adapters" "$MAX_LORA_RANK"
    rm -rf "$dir"; mkdir -p "$dir"
    stop_devices
    # The task rates do not matter under fifo.
    start_device fifo "qwenA:1,qwenB:1" "$dir/device.log" || { echo "ERROR: server for $cfg did not start" >&2; exit 1; }
    $PYTHON -u "$EXP/profile_server.py" --device-url "localhost:$DEVICE_PORT" --backbone "$BACKBONE" \
        --tasks "$tasks" --adapters "$adapters" --out "$dir" \
        --deploy-timeout "$DEPLOY_TIMEOUT" $QUICK_ARG \
        2>&1 | tee "$dir/client.log"
    stop_devices
done

echo ""
$PYTHON -u "$EXP/fit_server_profile.py" --dir "$OUT_DIR"
