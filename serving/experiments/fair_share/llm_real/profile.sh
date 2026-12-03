#!/usr/bin/env bash
# fair_share/llm_real — Step 2: profile the token costs BFQ charges, on this GPU.
# (Superseded by profile_server.sh, which measures through the FMVisor server
# itself; run.sh uses its costs when present. Kept for the offline comparison.)
#
# One offline vLLM engine per point (experiments/lora_cost_attribution/run.py,
# step timing): b requests of prompt_len L, output_len O, all at once, every
# decode step at batch b. Configs (adapters of the same shape as the
# experiment's: all 7 linear layers, alpha = 2r):
#   B  LoRA engine (rank 64), no adapter      plain tenant
#   C  rank-8 engine, every request rank-8    rank-8 tenant
#   D  rank-64 engine, every request rank-64  rank-64 tenant
#   E  rank-64 engine, half plain, half r64   mixed batch: do plain requests pay?
#
# Sweeps (each config):
#   batch    L=32, O=128, b = BATCH_SIZES          -> c0, c_d   (decode vs batch)
#   context  b = CTX_BATCH_SIZES, L = CTX_PROMPT_LENS, O=128
#                                                   -> c_kv     (decode vs context)
#                                                   -> c_p      (prefill, large L)
# Then fit_profile.py fits c0, c_p, c_d, c_kv per config, the adapter cost a_i
# per token (C - B, D - B, at the Azure conversation request mix) and the
# mixed-batch share (E), and writes costs.json, which run.sh reads.
#
# Output: experiments/fair_share/llm_real/<gpu>/profile/{raw.jsonl,costs.json}
# Points already in raw.jsonl are skipped, so a rerun resumes.
#
# Run (from anywhere):
#   bash experiments/fair_share/llm_real/profile.sh
#
# Environment (optional):
#   CONFIGS "B C D E"   BATCH_SIZES "1 8 16 32 64 128 256"   OUTPUT_LEN 128
#   CTX_BATCH_SIZES "16 64"   CTX_PROMPT_LENS "512 1024 2048 4096"   REPS 3
#   GPU_MEM_UTIL 0.85   MODEL Qwen/Qwen2.5-3B   DTYPE auto   CUDA_DEVICE 0
#   PROFILE_DIR (default <gpu>/profile)   CONDA_ENV fmtk-bw

set -euo pipefail

SERVING_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$SERVING_DIR"
EXP="experiments/fair_share/llm_real"
LCA="experiments/lora_cost_attribution"
export PYTHONPATH="${SERVING_DIR}:${PYTHONPATH:-}"

CONDA_ENV="${CONDA_ENV:-fmtk-bw}"
if command -v conda &> /dev/null; then
    PYTHON="${PYTHON:-conda run --no-capture-output -n ${CONDA_ENV} python}"
else
    PYTHON="${PYTHON:-python}"
fi

source "$SERVING_DIR/$EXP/gpu_tag.sh"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE##*:}"
GPU_TAG="${GPU_TAG:-$(gpu_tag "${CUDA_DEVICE##*:}")}"

MODEL="${MODEL:-Qwen/Qwen2.5-3B}"
DTYPE="${DTYPE:-auto}"
REPS="${REPS:-3}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
CONFIGS="${CONFIGS:-B C D E}"
BATCH_SIZES="${BATCH_SIZES:-1 8 16 32 64 128 256}"
OUTPUT_LEN="${OUTPUT_LEN:-128}"
CTX_BATCH_SIZES="${CTX_BATCH_SIZES:-16 64}"
CTX_PROMPT_LENS="${CTX_PROMPT_LENS:-512 1024 2048 4096}"
PROFILE_DIR="${PROFILE_DIR:-$EXP/$GPU_TAG/profile}"
mkdir -p "$PROFILE_DIR/logs"
RAW="$PROFILE_DIR/raw.jsonl"

echo "[profile] GPU $GPU_TAG -> $PROFILE_DIR"
echo "[profile] configs: $CONFIGS  batch sweep b=[$BATCH_SIZES] L=32  context sweep b=[$CTX_BATCH_SIZES] L=[$CTX_PROMPT_LENS]  O=$OUTPUT_LEN  reps $REPS"

# Synthetic adapters of the experiment's shape (r8_0, r64_*), made once.
if [[ ! -f "$LCA/adapters/r64_15/adapter_model.safetensors" ]]; then
    $PYTHON "$LCA/make_adapters.py" --model "$MODEL" --num-r64 16
fi

have() {   # have B CONFIG L: the point is already in raw.jsonl
    [[ -f "$RAW" ]] || return 1
    $PYTHON - "$RAW" "$1" "$2" "$3" "$OUTPUT_LEN" <<'EOF' | tail -1 | grep -q yes
import json, sys
raw, b, c, L, O = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
for line in open(raw):
    if not line.strip():
        continue
    r = json.loads(line)
    if (r.get("batch_size"), r.get("config"), r.get("prompt_len"), r.get("output_len")) == (b, c, L, O) \
            and r.get("tpot_source") == "step":
        print("yes"); break
else:
    print("no")
EOF
}

point() {   # point B CONFIG L
    local b="$1" c="$2" L="$3"
    [[ "$c" == "E" && "$b" -lt 2 ]] && return 0
    if have "$b" "$c" "$L"; then echo "[profile] skip b=$b $c L=$L (done)"; return 0; fi
    echo "[profile] b=$b config=$c L=$L O=$OUTPUT_LEN"
    $PYTHON "$LCA/run.py" --model "$MODEL" --dtype "$DTYPE" --reps "$REPS" \
        --batch-size "$b" --config "$c" --prompt-len "$L" --output-len "$OUTPUT_LEN" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" --timing step --exp-dir "$PROFILE_DIR" \
        > "$PROFILE_DIR/logs/b${b}_${c}_L${L}.log" 2>&1 \
        || echo "[profile] !! failed b=$b $c L=$L (see $PROFILE_DIR/logs/b${b}_${c}_L${L}.log)"
}

for c in $CONFIGS; do
    for b in $BATCH_SIZES; do point "$b" "$c" 32; done
    for b in $CTX_BATCH_SIZES; do
        for L in $CTX_PROMPT_LENS; do point "$b" "$c" "$L"; done
    done
done

$PYTHON "$EXP/fit_profile.py" --profile "$PROFILE_DIR"
echo "[profile] done -> $PROFILE_DIR"
