#!/usr/bin/env bash
# fair_share/llm_real — everything for the adapter cases in one go:
#
#   1  rank-256 adapter qwenA_r256 (synthetic, make_adapter.py), if missing
#   2  server profile of the rank-256 configs B256 D256 E256 (profile_server.sh;
#      configs already profiled are skipped) -> <gpu>/server_profile/costs.json
#   3  per case in CASES: the alone runs (skipped if done), then for each seed
#      in SEEDS the arms FCFS, VTC, BFQ (adapter cost per pass: tenant) and
#      BFQ-own (adapter_pass own); arms with results are skipped
#   4  summarize.py per case: fairness per seed and arm, and the mean
#
# Settings fixed here for every run (see the problem list): vLLM batch cap
# 128 (MAX_NUM_SEQS, as vLLM actually ran) with FMVisor's per-task slots kept
# at 512, and the step log on (summarize.py's step-log fairness).
#
# Run (from anywhere; ~3 h with the defaults):
#   bash experiments/fair_share/llm_real/run_all.sh
#   CASES=adapter_r256 SEEDS="7" bash experiments/fair_share/llm_real/run_all.sh   # quicker look
#
# Environment (optional): CASES "adapter_r256 adapter_r64"   SEEDS "7 8 9"
#   CONDITIONS fmvisor_fcfs,fmvisor_vtc,fmvisor,fmvisor_own   PROFILE_CONFIGS "B256 D256 E256"
#   plus run.sh's and server_lib.sh's.

set -euo pipefail

SERVING_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$SERVING_DIR"
EXP="experiments/fair_share/llm_real"

export MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
export FM_SLOTS="${FM_SLOTS:-512}"
export STEP_LOG="${STEP_LOG:-1}"
CASES="${CASES:-adapter_r256 adapter_r64}"
SEEDS="${SEEDS:-7 8 9}"
ARMS="${CONDITIONS:-fmvisor_fcfs,fmvisor_vtc,fmvisor,fmvisor_own,fmvisor_prop}"
PROFILE_CONFIGS="${PROFILE_CONFIGS:-B256 D256 E256}"

# Python and paths as the experiment's (server_lib.sh), without its EXIT trap
# side effects mattering here (no server is started by this script itself).
source "$SERVING_DIR/$EXP/server_lib.sh"
LOG="$EXP/$GPU_TAG/run_all_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$EXP/$GPU_TAG"
exec > >(tee -a "$LOG") 2>&1
echo "[run_all] $(date)  GPU $GPU_TAG  cases: $CASES  seeds: $SEEDS  arms: $ARMS"
echo "[run_all] MAX_NUM_SEQS=$MAX_NUM_SEQS FM_SLOTS=$FM_SLOTS STEP_LOG=$STEP_LOG  log: $LOG"

# 1. Adapter.
if [[ " $CASES " == *" adapter_r256 "* ]]; then
    $PYTHON "$EXP/make_adapter.py" --rank 256 --name qwenA_r256 --fmtk-dir "$FMTK_DIR"
fi

# 2. Profile (each config skipped if complete; the fit always reruns).
if [[ -n "$PROFILE_CONFIGS" ]]; then
    CONFIGS="$PROFILE_CONFIGS" bash "$EXP/profile_server.sh"
fi

# 3. Runs.
for case in $CASES; do
    echo ""; echo "[run_all] ===== $case: alone ====="
    CASE="$case" CONDITIONS=alone bash "$EXP/run.sh"
    for seed in $SEEDS; do
        echo ""; echo "[run_all] ===== $case: seed $seed ====="
        CASE="$case" SEED="$seed" CONDITIONS="$ARMS" bash "$EXP/run.sh" \
            || echo "[run_all] WARNING: $case seed $seed failed, continuing"
    done
done

# 4. Summary.
for case in $CASES; do
    echo ""; echo "[run_all] ===== summary: $case ====="
    $PYTHON "$EXP/summarize.py" --case-dir "$EXP/$GPU_TAG/$case" || true
done
echo ""; echo "[run_all] done $(date). Log: $LOG"
