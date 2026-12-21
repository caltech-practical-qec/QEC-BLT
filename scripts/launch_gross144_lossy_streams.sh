#!/usr/bin/env bash
# Launch the stream half of the paper's evaluation of the lossy gross
# [[144,12,12]] memory on Modal: sliding-window decoding of streams of 1e3 to 1e6
# rounds, one-bit teleportation every 4 rounds, both memory bases, seven PER
# levels (level_of below), the window cascades and two ML ablations. The full-shot
# half is launch_gross144_lossy_full_shot.sh; both share launch_lib.sh and, by
# default, one RUN_TAG. A level sets every Pauli and loss rate to p (idle p / 10);
# the paper's p is 2p.
#
#   scripts/launch_gross144_lossy_streams.sh {plan|data|eval|collect}
#
#   plan      print the datasets and runs of the selection with their sizes
#   data      sample the missing datasets onto DATA_VOLUME (job=datagen)
#   eval      data, then upload the ML checkpoints and launch every run without a
#             summary.json (job=eval); refuses a dirty tree, or a tree at another
#             commit than RUN_TAG's first launch
#   collect   download each finished run's results into
#             runs/production/<RUN_TAG>/<data>/<cascade>/
# `data` and `eval` print the plan and start only on a typed `yes`. Run from the
# repository root; launches are detached, so a Modal app outlives its client.
# scripts/show_acceptance.py prints the per-stage table of the collected runs.
#
# Environment (default in brackets):
#   LEVELS, BASES, CASCADES  the selection [ALL_LEVELS, "Z X", DEFAULT_CASCADES]
#   RUN_TAG                  names the run directories [paper-eval-v1]
#   ABLATION_LEVEL           the level of the two ablation cascades [1e-3]
#   DATA_VOLUME              Modal Volume of the datasets [qec-blt-eval-data]
#   GPU                      Modal GPU type [H100]
#   ITEMS_PER_CONTAINER      streams per eval container [1000]
#   MAX_GPUS                 GPU containers at once over all runs [128]
#   TIMEOUT_S                per eval container, at most 86400 [43200]
#   PART_ITEMS               streams per part of a rank, job.part_items [4096]
#   RETRIES                  Modal restarts of a failed container [3]
#   GET_PARALLEL             downloads at once in `collect` [8]
#   DATAGEN_CPUS             CPUs of a datagen worker container [32]
#   DATAGEN_MINUTES          wall-time target of each datagen [30]
#   DATAGEN_STARTUP_S        seconds of a datagen that are not sampling [120]
#   DATAGEN_MAX_CONTAINERS   most worker containers of one datagen [1000]
#   DATAGEN_TIMEOUT_S        per datagen container [7200]
#   STREAM_SECONDS           sampling seconds per 1000 rounds, for sizing [1.32]
#   PYTHON, MODAL            the interpreter and the Modal CLI [python, modal]
#   DRY_RUN=1                print every mutating command instead of running it
# PART_ITEMS and ITEMS_PER_CONTAINER must not change between launches of one
# RUN_TAG. Logs: runs/launch_logs/<RUN_TAG>/<name>.log, one per launch.
set -euo pipefail

ALL_LEVELS="5e-4 7e-4 1e-3 1p25e-3 1p5e-3 2e-3 2p5e-3"
DEFAULT_LEVELS=$ALL_LEVELS
ABLATIONS="ml_only_joint_window_lossy ml_only_no_osd_window_lossy"
DEFAULT_CASCADES="ml_only_window_lossy ml5_relay1ms_ml_window_lossy ml5_relay8ms_ml_window_lossy $ABLATIONS"
ALL_CASCADES="$DEFAULT_CASCADES ml5_relay2ms_ml_window_lossy ml5_relay4ms_ml_window_lossy"
DEFAULT_RUN_TAG=paper-eval-v1
DEFAULT_PART_ITEMS=4096
DEFAULT_ITEMS_PER_CONTAINER=1000
ITEM=stream
ABLATION_LEVEL=${ABLATION_LEVEL:-1e-3}
STREAM_SECONDS=${STREAM_SECONDS:-1.32}

# $1 level. Prints "<p> <rounds>".
level_of() {
  case $1 in
    5e-4) echo "0.0005 1000000" ;;
    7e-4) echo "0.0007 100000" ;;
    1e-3) echo "0.001 100000" ;;
    1p25e-3) echo "0.00125 10000" ;;
    1p5e-3) echo "0.0015 10000" ;;
    2e-3) echo "0.002 1000" ;;
    2p5e-3) echo "0.0025 1000" ;;
    *) echo "unknown level $1" >&2; return 2 ;;
  esac
}
rounds_of() { local p r; read -r p r <<<"$(level_of "$1")"; echo "$r"; }
level_p() { local p r; read -r p r <<<"$(level_of "$1")"; echo "$p"; }
data_configs() { echo "gross144_prod_onebit4_r$(rounds_of "$1")_dep${1}_lossy_$2"; }
# $1 level, $2 cascade, $3 basis. The ablations run at ABLATION_LEVEL only, the
# joint model on Z only.
runs_at() {
  case $2 in
    ml_only_joint_window_lossy) [[ $1 == "$ABLATION_LEVEL" && $3 == Z ]] ;;
    ml_only_no_osd_window_lossy) [[ $1 == "$ABLATION_LEVEL" ]] ;;
    *) true ;;
  esac
}
gen_seconds() { awk -v r="$(rounds_of "$1")" -v t="$STREAM_SECONDS" 'BEGIN { print r / 1000 * t }'; }
gen_bytes() { echo $(( $(rounds_of "$1") / 1000 * 61500 )); }
gen_mb() { echo $(( 1024 + $(rounds_of "$1") / 1000 )); }

[[ $STREAM_SECONDS =~ ^[0-9]*\.?[0-9]+$ ]] && awk -v t="$STREAM_SECONDS" 'BEGIN { exit !(t > 0) }' \
  || { echo "STREAM_SECONDS must be a positive number, not '$STREAM_SECONDS'" >&2; exit 2; }
[[ " $ALL_LEVELS " == *" $ABLATION_LEVEL "* ]] \
  || { echo "ABLATION_LEVEL must be one of '$ALL_LEVELS', not '$ABLATION_LEVEL'" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/launch_lib.sh"
launch_main "$@"
