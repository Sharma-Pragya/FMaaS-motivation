#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
#  workload_adaptation case6: same spike, three serving arms.
#
#    shared          add_decoder → decoder thread in the running server
#    fmvisor         add_decoder → new task process (own CUDA context)
#    no_sharing_tpc  cold-start a TPC-pinned backbone with the decoder
#
#  Usage (from serving/):
#    bash experiments/workload_adaptation/run_case6.sh
#
#  Env overrides:
#    CONDITIONS   "shared fmvisor no_sharing_tpc"
#    RESULTS_DIR  experiments/workload_adaptation/results_t4/case6
#    SKIP_GEN     1   skip base-plan regeneration
#    SKIP_PLOT    1   skip plotting at the end
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVING_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$SERVING_DIR"

CONDITIONS="${CONDITIONS:-shared fmvisor no_sharing_tpc}"
RESULTS_DIR="${RESULTS_DIR:-experiments/workload_adaptation/results_t4/case6}"
SKIP_GEN="${SKIP_GEN:-0}"
SKIP_PLOT="${SKIP_PLOT:-0}"
SCENARIO="experiments/workload_adaptation/scenarios/case6.json"

if [[ "$SKIP_GEN" != "1" ]]; then
    echo "[case6] generating base plans..."
    python -m experiments.workload_adaptation.deployments.generate --case case6
fi

for cond in $CONDITIONS; do
    out="$RESULTS_DIR/$cond"
    if [[ -f "$out/request_latency_results.csv" ]]; then
        echo "[case6] $cond: results exist — skipping. Delete $out to re-run."
        continue
    fi
    mkdir -p "$out"
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "[case6] CONDITION: $cond"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    python -u -m experiments.workload_adaptation.run \
        --scenario   "$SCENARIO" \
        --condition  "$cond" \
        --output-dir "$out" \
        2>&1 | tee "$out/run.log" \
        || echo "[case6] $cond failed — continuing"
    echo "[case6] pausing 10s..."
    sleep 10
done

if [[ "$SKIP_PLOT" != "1" ]]; then
    # Per-arm plots → $RESULTS_DIR/<arm>/plots
    for cond in $CONDITIONS; do
        [[ -f "$RESULTS_DIR/$cond/request_latency_results.csv" ]] || continue
        python -m experiments.workload_adaptation.plot \
            --results-dir "$RESULTS_DIR/$cond" --cases "" \
            || echo "[case6] plot for $cond failed"
    done
    # Three-arm comparison → $RESULTS_DIR/plots
    python -m experiments.workload_adaptation.plot \
        --results-dir "$RESULTS_DIR/shared" \
        --cases shared,fmvisor,no_sharing_tpc \
        --out-dir "$RESULTS_DIR/plots" \
        --compare-only
fi
