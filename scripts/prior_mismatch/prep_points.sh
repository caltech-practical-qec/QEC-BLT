#!/usr/bin/env bash
# Prepare shots for the oracle arms: for each memory and rate, blocks
# FIRST .. FIRST+BLOCKS-1, one prep process per point with WORKERS processes (CPU only);
# a block that exists is skipped.
#   TAG=fig3 PERS="0.0025 0.003" BASES="Z X" FIRST=0 BLOCKS=8 WORKERS=8 \
#       bash scripts/prior_mismatch/prep_points.sh
# PY: the python to run with. REVERSE=1 takes the blocks last first, so a second run of
# the same points shares the work. SEEDING: shared or point (`oracle_arms prep --seeding`).
cd "$(dirname "$0")/../.." || exit 1
set -o pipefail  # a refused or failed prep fails its point, not only grep and sed
PY=${PY:-python}
# one thread a worker process: the pool is the parallelism
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for basis in ${BASES:-Z X}; do
  for per in $PERS; do
    CUDA_VISIBLE_DEVICES= $PY -m scripts.prior_mismatch.points circuit "$basis" "$per" > /dev/null || exit 1
    CUDA_VISIBLE_DEVICES= $PY -m scripts.prior_mismatch.oracle_arms prep --tag "${TAG:-fig2}" \
      --basis "$basis" --per "$per" --first-block "${FIRST:-0}" --blocks "${BLOCKS:-2}" \
      --workers "${WORKERS:-2}" ${REVERSE:+--reverse} ${SEEDING:+--seeding $SEEDING} 2>&1 \
      | grep -a --line-buffered -E "^\[prep\]|^PREP|Error|Traceback|anchor" \
      | sed -u "s/^/$basis $per /" &
    pids+=($!)
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail = 0 ] && echo "PREP POINTS DONE" || { echo "PREP POINTS FAILED"; exit 1; }
