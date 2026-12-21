#!/usr/bin/env bash
# Launch the full-shot half of the paper's evaluation of the lossy gross
# [[144,12,12]] memory on Modal: 12-round full shots, one-bit teleportation every
# 4 rounds, both memory bases, eight PER levels (level_p below); the ML decoder
# alone, ML + BP + ML at four BP latency budgets, and BP + ML on the first
# BP_FIRST_SHOTS shots of each dataset. The stream half is
# launch_gross144_lossy_streams.sh, whose header gives the phases, the noise of a
# level and the shared environment variables; both share launch_lib.sh.
#
#   scripts/launch_gross144_lossy_full_shot.sh {plan|data|eval|collect}
#
# All cascades of a dataset decode the same shots, so two of them compare by a
# paired test. The cascades of REUSE_CASCADES share their first ML entry: REUSE_LEAD
# runs first and alone on every dataset, and the others then decode only the
# shots that entry rejected there (job.reuse=true, deploy/reuse.py). A run gets
# its eval containers from estimated GPU milliseconds per shot (eval_containers
# below), at most MAX_GPUS.
#
# Environment, beyond those of the stream script (default in brackets):
#   LEVELS             [all eight]
#   CASCADES           [DEFAULT_CASCADES; bp_relay1ms_ml_full_shot_lossy may be added]
#   REUSE_LEAD         the cascade run first on every dataset [the first selected
#                      of REUSE_CASCADES]; empty: no reuse, every run at once
#   BP_FIRST_SHOTS     a BP + ML run decodes its dataset's shots up to this one
#                      (job.num_eval) [10000000]; empty: to the last shot
#   BP_FIRST_START     and from this one (job.eval_start), into its own run
#                      directory <cascade>_from<N> when not 0 [0]
#   PART_ITEMS         [1000000]
#   CONTAINER_SECONDS  target GPU seconds of decoding per eval container [900]
#   SHOT_SECONDS       sampling seconds per shot, for datagen sizing [0.011]
# ITEMS_PER_CONTAINER is checked but unused here. CONTAINER_SECONDS, MAX_GPUS and
# BP_FIRST_SHOTS must not change between launches of one RUN_TAG.
set -euo pipefail

ALL_LEVELS="5e-4 7e-4 1e-3 1p25e-3 1p5e-3 2e-3 2p5e-3 3e-3"
DEFAULT_LEVELS=$ALL_LEVELS
REUSE_CASCADES="ml5_relay8ms_ml_full_shot_lossy ml5_relay4ms_ml_full_shot_lossy ml5_relay2ms_ml_full_shot_lossy ml5_relay1ms_ml_full_shot_lossy ml_only_full_shot_lossy"
DEFAULT_CASCADES="$REUSE_CASCADES bp_relay8ms_ml_full_shot_lossy"
BP_FIRST="bp_relay8ms_ml_full_shot_lossy bp_relay1ms_ml_full_shot_lossy"
# no colon: BP_FIRST_SHOTS= (empty) decodes to the last shot
BP_FIRST_SHOTS=${BP_FIRST_SHOTS-10000000}
BP_FIRST_START=${BP_FIRST_START:-0}
ALL_CASCADES="$REUSE_CASCADES $BP_FIRST"
DEFAULT_RUN_TAG=paper-eval-v1
DEFAULT_PART_ITEMS=1000000
# unused: eval_containers sizes the runs
DEFAULT_ITEMS_PER_CONTAINER=5000000
ITEM=shot
CONTAINER_SECONDS=${CONTAINER_SECONDS:-900}
SHOT_SECONDS=${SHOT_SECONDS:-0.011}
ML_MS=0.17

level_p() {
  case $1 in
    5e-4) echo 0.0005 ;;
    7e-4) echo 0.0007 ;;
    1e-3) echo 0.001 ;;
    1p25e-3) echo 0.00125 ;;
    1p5e-3) echo 0.0015 ;;
    2e-3) echo 0.002 ;;
    2p5e-3) echo 0.0025 ;;
    3e-3) echo 0.003 ;;
    *) echo "unknown level $1" >&2; return 2 ;;
  esac
}
# $1 level, $2 cascade. Prints the estimated H100 milliseconds of the cascade's
# BP per shot of the dataset (BP runs only on the shots ML rejected): the 2 ms
# relay's measured figure, times its budget's factor, times VOTE_BP_FACTOR.
bp_ms() {
  local base depth
  case $1 in
    5e-4 | 7e-4) base=0.005 ;;
    1e-3) base=0.01 ;;
    1p25e-3) base=0.03 ;;
    1p5e-3) base=0.1 ;;
    2e-3) base=1.8 ;;
    2p5e-3) base=11 ;;
    3e-3) base=75 ;;
  esac
  case $2 in
    ml5_relay1ms_*) depth=0.8 ;;
    ml5_relay2ms_*) depth=1 ;;
    ml5_relay4ms_*) depth=1.3 ;;
    ml5_relay8ms_*) depth=1.7 ;;
    *) depth=0 ;;
  esac
  awk -v b="$base" -v d="$depth" -v f="$VOTE_BP_FACTOR" 'BEGIN { print b * d * f }'
}
# $1 shots, $2 milliseconds per shot. Prints the containers, in [1, MAX_GPUS].
containers_for() {
  awk -v n="$1" -v ms="$2" -v t="$CONTAINER_SECONDS" -v cap="$MAX_GPUS" 'BEGIN {
    k = n * ms / 1000 / t; k = (k == int(k) ? k : int(k) + 1)
    print (k < 1 ? 1 : (k > cap ? cap : k))
  }'
}
# the shipped (largest-group vote) relay's BP cost over the first-pair relay's,
# on which the figures here were measured
VOTE_BP_FACTOR=0.87
# $1 level, $2 cascade. Prints the H100 milliseconds per shot of a BP-first
# cascade: the first-pair relay's figure, times VOTE_BP_FACTOR.
bp_first_ms() {
  awk -v m="$(bp_first_pair_ms "$@")" -v f="$VOTE_BP_FACTOR" 'BEGIN { print m * f }'
}
bp_first_pair_ms() {
  case $2:$1 in
    bp_relay?ms_*:5e-4 | bp_relay?ms_*:7e-4) echo 7.8 ;;
    bp_relay8ms_*:1e-3) echo 8.1 ;;
    bp_relay8ms_*:1p25e-3) echo 8.9 ;;
    bp_relay8ms_*:1p5e-3) echo 10.5 ;;
    bp_relay8ms_*:2e-3) echo 24 ;;
    bp_relay8ms_*:2p5e-3) echo 65 ;;
    bp_relay8ms_*:3e-3) echo 234 ;;
    bp_relay1ms_*:1e-3) echo 8.0 ;;
    bp_relay1ms_*:1p25e-3) echo 8.5 ;;
    bp_relay1ms_*:1p5e-3) echo 9.7 ;;
    bp_relay1ms_*:2e-3) echo 19 ;;
    bp_relay1ms_*:2p5e-3) echo 44 ;;
    bp_relay1ms_*:3e-3) echo 109 ;;
  esac
}
is_bp_first() { [[ " $BP_FIRST " == *" $1 "* ]]; }
eval_containers() {
  if is_bp_first "$3"; then containers_for "$1" "$(bp_first_ms "$2" "$3")"; return; fi
  containers_for "$1" "$(awk -v m="$ML_MS" -v b="$(bp_ms "$2" "$3")" 'BEGIN { print m + b }')"
}
reuse_containers() { containers_for "$1" "$(bp_ms "$2" "$3")"; }
# $1 the dataset's shots, $2 level, $3 cascade. Prints "<start> <stop>": a
# BP-first run decodes its dataset's shots from BP_FIRST_START up to
# BP_FIRST_SHOTS, every other run all of them.
eval_range() {
  local start=0 stop=$1
  if is_bp_first "$3"; then
    start=$BP_FIRST_START
    if [[ -n $BP_FIRST_SHOTS ]] && (( BP_FIRST_SHOTS < stop )); then stop=$BP_FIRST_SHOTS; fi
  fi
  echo "$start $stop"
}
data_configs() { echo "gross144_prod_onebit4_r12_dep${1}_lossy_$2"; }
runs_at() { true; }
gen_seconds() { echo "$SHOT_SECONDS"; }
# sets the shards of the larger datasets (datagen_size), and so their shots:
# another value can sample other shots at the same seed
gen_bytes() { echo 1100; }
gen_mb() { echo 1024; }

[[ $SHOT_SECONDS =~ ^[0-9]*\.?[0-9]+$ ]] && awk -v t="$SHOT_SECONDS" 'BEGIN { exit !(t > 0) }' \
  || { echo "SHOT_SECONDS must be a positive number, not '$SHOT_SECONDS'" >&2; exit 2; }
[[ -z $BP_FIRST_SHOTS || $BP_FIRST_SHOTS =~ ^[1-9][0-9]*$ ]] \
  || { echo "BP_FIRST_SHOTS must be a positive integer or empty, not '$BP_FIRST_SHOTS'" >&2; exit 2; }
[[ $BP_FIRST_START =~ ^(0|[1-9][0-9]*)$ ]] \
  || { echo "BP_FIRST_START must be a non-negative integer, not '$BP_FIRST_START'" >&2; exit 2; }
[[ $CONTAINER_SECONDS =~ ^[1-9][0-9]*$ ]] \
  || { echo "CONTAINER_SECONDS must be a positive integer, not '$CONTAINER_SECONDS'" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/launch_lib.sh"
launch_main "$@"
