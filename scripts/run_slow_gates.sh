#!/usr/bin/env bash
# Run the slow correctness gates (every test marked `slow`) and append one
# summary line to runs/slow_gates.log (full output: runs/slow_gates.detail.log).
# They cover the windows against the full circuit and the stream templates, the
# GPU decoder and kernels, the CPU decoder's recorded counts, and the ML
# decoders' slow tests. Re-run after any change to what they cover.
#
# Environment: SLOW_GATES_GPU, the card for the GPU tests (default 0);
# QEC_DEM_CACHE, the DEM map cache the window tests build their DEMs into on
# first use (default data/dem_maps).
#
#   scripts/run_slow_gates.sh            # detached; tail runs/slow_gates.log
#   scripts/run_slow_gates.sh --wait     # in the foreground
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
LOG=runs/slow_gates.log
GPU=${SLOW_GATES_GPU:-0}
run() {
  local t0; t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU python -m pytest -m slow -q -p no:cacheprovider tests \
    > runs/slow_gates.detail.log 2>&1
  local rc=$?
  echo "$(date -Iseconds) $(git rev-parse --short HEAD)$(git diff --quiet || echo +dirty) rc=$rc $(( $(date +%s) - t0 ))s: $(tail -1 runs/slow_gates.detail.log)" >> "$LOG"
  return $rc
}
if [ "${1:-}" = "--wait" ]; then run; else (setsid nohup bash -c "$(declare -f run); LOG=$LOG GPU=$GPU run" > /dev/null 2>&1 < /dev/null &); echo "slow gates running; see $LOG"; fi
