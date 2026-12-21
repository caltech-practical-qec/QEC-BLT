# Shared body of the Modal launch scripts (launch_gross144_lossy_streams.sh,
# launch_gross144_lossy_full_shot.sh). Sourced, never run. The caller sets
#   ALL_LEVELS DEFAULT_LEVELS ALL_CASCADES DEFAULT_CASCADES DEFAULT_RUN_TAG
#   DEFAULT_PART_ITEMS ITEM (the word for one item: stream or shot)
#   DEFAULT_ITEMS_PER_CONTAINER (items per eval container)
# and may set
#   REUSE_CASCADES (cascades that start with the same entry; the first selected
#   is the lead, run first and alone on every dataset, and the others reuse its
#   acceptance record. Unset: one wave, no reuse)
# and defines
#   level_p LEVEL                 the PER of a level
#   data_configs LEVEL BASIS      the data config names, one per line
#   runs_at LEVEL CASCADE BASIS   true when the matrix holds that run
#   gen_seconds LEVEL             seconds per item of one sampling process
#   gen_bytes LEVEL               bytes per item on disk
#   gen_mb LEVEL                  MiB one sampling process holds
# and may define
#   eval_containers ITEMS LEVEL CASCADE
#                                 a run's eval containers, in place of
#                                 ceil(ITEMS / ITEMS_PER_CONTAINER)
#   eval_range ITEMS LEVEL CASCADE
#                                 "<start> <stop>": the run decodes its
#                                 dataset's items from start up to stop
#                                 (job.eval_start, job.num_eval), a run with
#                                 start > 0 into a directory of its own,
#                                 <cascade>_from<start>; an empty range drops
#                                 the run; undefined: every item
#   reuse_containers ITEMS LEVEL CASCADE
#                                 the containers of a run that reuses its
#                                 dataset's finished lead (job.reuse_containers);
#                                 undefined: the run counts as one container
#                                 and the orchestrator sizes it
# then calls `launch_main "$@"`. The knobs and phases are documented in the
# callers' headers.
set -euo pipefail

[[ -f deploy/main.py ]] || { echo "run from the repo root" >&2; exit 2; }

LEVELS=${LEVELS:-$DEFAULT_LEVELS}
BASES=${BASES:-"Z X"}
CASCADES=${CASCADES:-$DEFAULT_CASCADES}
RUN_TAG=${RUN_TAG:-$DEFAULT_RUN_TAG}
GPU=${GPU:-H100}
ITEMS_PER_CONTAINER=${ITEMS_PER_CONTAINER:-$DEFAULT_ITEMS_PER_CONTAINER}
MAX_GPUS=${MAX_GPUS:-128}
TIMEOUT_S=${TIMEOUT_S:-43200}
GET_PARALLEL=${GET_PARALLEL:-8}
PART_ITEMS=${PART_ITEMS:-$DEFAULT_PART_ITEMS}
REUSE_CASCADES=${REUSE_CASCADES:-}
# The first selected cascade of REUSE_CASCADES.
default_lead() {
  local cascade
  for cascade in $REUSE_CASCADES; do
    if [[ " $CASCADES " == *" $cascade "* ]]; then echo "$cascade"; return; fi
  done
}
# no colon: REUSE_LEAD= (empty) turns reuse off
REUSE_LEAD=${REUSE_LEAD-$(default_lead)}
RETRIES=${RETRIES:-3}
DATAGEN_CPUS=${DATAGEN_CPUS:-32}
DATAGEN_MINUTES=${DATAGEN_MINUTES:-30}
DATAGEN_STARTUP_S=${DATAGEN_STARTUP_S:-120}
DATAGEN_MAX_CONTAINERS=${DATAGEN_MAX_CONTAINERS:-1000}
DATAGEN_TIMEOUT_S=${DATAGEN_TIMEOUT_S:-7200}
PYTHON=${PYTHON:-python}
MODAL=${MODAL:-modal}
DRY_RUN=${DRY_RUN:-0}
# the default of deploy/modal_app.py (DEFAULT_DATA_VOLUME)
DATA_VOLUME=${DATA_VOLUME:-qec-blt-eval-data}

die() { echo "$*" >&2; exit 2; }
# $1 knob name, $2 its value, $3.. the allowed words.
check_words() {
  local name=$1 value=$2 word
  shift 2
  [[ -n ${value// /} ]] || die "$name lists nothing"
  for word in $value; do
    [[ " $* " == *" $word "* ]] || die "$name may list only '$*', not '$word'"
  done
}
check_count() { [[ $2 =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer, not '$2'"; }
check_whole() { [[ $2 =~ ^(0|[1-9][0-9]*)$ ]] || die "$1 must be a non-negative integer, not '$2'"; }

(( BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1) )) \
  || die "needs bash 5.1 or later (wait -n -p)"
check_words LEVELS "$LEVELS" $ALL_LEVELS
check_words BASES "$BASES" Z X
check_words CASCADES "$CASCADES" $ALL_CASCADES
[[ -z $REUSE_LEAD ]] || check_words REUSE_LEAD "$REUSE_LEAD" $ALL_CASCADES
[[ $RUN_TAG =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN_TAG must match [A-Za-z0-9._-]+; it becomes a directory name"
[[ $GPU =~ ^[A-Za-z0-9._-]+$ ]] || die "GPU must match [A-Za-z0-9._-]+, not '$GPU'"
[[ $DATA_VOLUME =~ ^[A-Za-z0-9._-]+$ ]] || die "DATA_VOLUME must match [A-Za-z0-9._-]+, not '$DATA_VOLUME'"
for knob in ITEMS_PER_CONTAINER MAX_GPUS TIMEOUT_S GET_PARALLEL PART_ITEMS DATAGEN_CPUS \
  DATAGEN_MINUTES DATAGEN_MAX_CONTAINERS DATAGEN_TIMEOUT_S; do
  check_count "$knob" "${!knob}"
done
for knob in RETRIES DATAGEN_STARTUP_S; do
  check_whole "$knob" "${!knob}"
done
(( TIMEOUT_S <= 86400 && DATAGEN_TIMEOUT_S <= 86400 )) || die "TIMEOUT_S and DATAGEN_TIMEOUT_S must be at most 86400, Modal's ceiling"
(( DATAGEN_TIMEOUT_S > DATAGEN_MINUTES * 60 )) || die "DATAGEN_TIMEOUT_S must exceed DATAGEN_MINUTES"
(( DATAGEN_MINUTES * 60 > DATAGEN_STARTUP_S )) || die "DATAGEN_MINUTES must exceed DATAGEN_STARTUP_S"
[[ $DRY_RUN == 0 || $DRY_RUN == 1 ]] || die "DRY_RUN must be 0 or 1, not '$DRY_RUN'"
[[ -n $PYTHON && -n $MODAL ]] || die "PYTHON and MODAL must name commands"

DATA_VOL=$DATA_VOLUME
# deploy/modal_app.py mounts the Volume this names, on this host and in the
# containers
export DECODE_DATA_VOLUME=$DATA_VOLUME
RUNS_VOL=qec-blt-runs
CONF=deploy/conf
# run_root of deploy/conf/config.yaml: the local run directories live under it
RUN_ROOT=runs
RUN_DIR=production/$RUN_TAG
LOG_DIR=$RUN_ROOT/launch_logs/$RUN_TAG
# summary.json: per entry the windows seen and accepted. acceptance.npz (full
# shots): the entry that accepted each shot the first entry rejected, and the
# shots decoded wrong. failed_shots.npz, unaccepted_shots.npz: the items decoded
# wrong, and the windows no entry accepted.
RESULT_FILES="summary.json provenance.json resources_summary.json acceptance.npz failed_shots.npz unaccepted_shots.npz"
# QEC-Atom's on-disk budget of one dataset shard (lmdb_writer._MAX_SHARD_BYTES)
SHARD_BYTES=100000000
# Modal list prices in $/s of a CPU core and of a GiB of memory, for the plan
USD_CORE=0.0000131
USD_GIB=0.00000222
export PYTHONPATH="src:.${PYTHONPATH:+:$PYTHONPATH}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
# $1 volume, $2 path (file or directory). Exit 1 means absent.
volume_has() { "$MODAL" volume ls "$1" "$2" >/dev/null 2>&1 </dev/null; }
# $1 data config, $2 top-level key. Prints its value. An awk read, not Hydra's:
# the keys read, num_shots and path, are written in the data config itself, at
# the top level, unquoted and without interpolation.
data_value() { awk -v key="$2:" '$1 == key { print $2; exit }' "$CONF/data/$1.yaml"; }
# $1 cascade. True when it has an ML entry.
has_ml() { grep -q '_target_: deploy.build.ml_stage' "$CONF/cascade/$1.yaml"; }
# $1 cascade. Prints the ML configs its entries name, as the YAML writes them:
# each ML entry's `config:` comes after its `_target_` line.
ml_configs() {
  awk '/_target_: deploy.build.ml_stage/ { ml = 1; next }
       ml && $1 == "config:" { print $2; ml = 0 }' "$CONF/cascade/$1.yaml" | sort -u | tr '\n' ' '
}
# $1 data config, $2 cascade, $3 the first item decoded (default 0). Below
# RUN_ROOT locally, below the runs Volume's root.
run_path() {
  local from=""
  [[ ${3:-0} == 0 ]] || from="_from$3"
  echo "$RUN_DIR/$1/$2$from"
}
# Prints "level basis data" per selected dataset.
datasets() {
  local level basis data
  for level in $LEVELS; do
    for basis in $BASES; do
      while read -r data; do echo "$level $basis $data"; done < <(data_configs "$level" "$basis")
    done
  done
}
# Prints "level basis data cascade start stop run" per selected run: it decodes
# its dataset's items from start up to stop into the run directory `run`.
runs() {
  local level basis data cascade size start stop
  while read -r level basis data; do
    size=$(data_value "$data" num_shots)
    for cascade in $CASCADES; do
      runs_at "$level" "$cascade" "$basis" || continue
      start=0 stop=$size
      if declare -F eval_range >/dev/null; then
        read -r start stop <<<"$(eval_range "$size" "$level" "$cascade")"
      fi
      (( start < stop )) || continue
      echo "$level $basis $data $cascade $start $stop $(run_path "$data" "$cascade" "$start")"
    done
  done < <(datasets)
}
check_configs() {
  local level basis data cascade
  for level in $LEVELS; do
    for basis in $BASES; do
      [[ -n $(data_configs "$level" "$basis") ]] || die "no data config of level $level, basis $basis"
    done
  done
  while read -r level basis data; do
    [[ -f $CONF/data/$data.yaml ]] || die "no data config $CONF/data/$data.yaml"
  done < <(datasets)
  for cascade in $CASCADES; do
    [[ -f $CONF/cascade/$cascade.yaml ]] || die "no cascade config $CONF/cascade/$cascade.yaml"
  done
  [[ -n $(runs) ]] || die "LEVELS x CASCADES selects no run"
}

# ---------------------------------------------------------------------------
# sizing
# ---------------------------------------------------------------------------
# $1 items, $2 seconds per item, $3 bytes per item. Prints
# "<shards> <items per shard> <containers> <minutes> <flag>": a shard holds what
# one process samples in DATAGEN_MINUTES less DATAGEN_STARTUP_S, at most
# SHARD_BYTES, cut smaller so
# every CPU of the containers gets one. The items per shard become
# job.shard_shots, which sets the dataset's shards
# (deploy/datagen.py, plan) and so, with its seed, the items it holds: a dataset
# sampled again holds the same items only under the same sizing.
datagen_size() {
  awk -v n="$1" -v t="$2" -v b="$3" -v c="$DATAGEN_CPUS" -v cap="$DATAGEN_MAX_CONTAINERS" \
    -v s="$DATAGEN_STARTUP_S" -v m="$DATAGEN_MINUTES" -v budget="$SHARD_BYTES" '
    function ceil(x) { return x == int(x) ? x : int(x) + 1 }
    BEGIN {
      flag = "-"
      per = int((m * 60 - s) / t); if (per < 1) { per = 1; flag = "ITEM_OVER_TARGET" }
      by_bytes = int(budget / b); if (by_bytes < 1) by_bytes = 1
      if (by_bytes < per) per = by_bytes
      shards = ceil(n / per)
      k = ceil(shards / c); if (k > cap) { k = cap; flag = "CONTAINER_CAP" }
      if (shards < k * c) shards = (n < k * c ? n : k * c)
      per = ceil(n / shards); shards = ceil(n / per)
      printf "%d %d %d %.1f %s\n", shards, per, k, (s + ceil(shards / (k * c)) * per * t) / 60, flag
    }'
}
# $1 items, $2 level, $3 cascade. Prints the eval containers: the caller's
# eval_containers when it defines one, else ceil(items / ITEMS_PER_CONTAINER).
eval_size() {
  if declare -F eval_containers >/dev/null; then eval_containers "$@"; return; fi
  echo $(( ($1 + ITEMS_PER_CONTAINER - 1) / ITEMS_PER_CONTAINER ))
}

# ---------------------------------------------------------------------------
# launching
# ---------------------------------------------------------------------------
declare -A RUNNING=() WEIGHT=()
RUNNING_WEIGHT=0
FAILED=()
# Waits for one running launch to end and records its outcome.
reap_one() {
  local pid=""
  if wait -n -p pid "${!RUNNING[@]}"; then
    log "done: ${RUNNING[$pid]}"
  else
    [[ -n $pid ]] || die "lost track of the running launches"
    log "failed: ${RUNNING[$pid]} (log $LOG_DIR/${RUNNING[$pid]}.log)"
    FAILED+=("${RUNNING[$pid]}")
  fi
  RUNNING_WEIGHT=$((RUNNING_WEIGHT - WEIGHT[$pid]))
  unset "RUNNING[$pid]" "WEIGHT[$pid]"
}
# $1 name, $2 its weight, $3 the most weight running at once, $4.. the command.
# Starts it in the background once it fits, or when nothing else runs.
launch() {
  local name=$1 weight=$2 cap=$3
  shift 3
  log "+ [$name] (holds $weight of $cap) $*"
  [[ $DRY_RUN == 1 ]] && return 0
  while (( ${#RUNNING[@]} > 0 && RUNNING_WEIGHT + weight > cap )); do reap_one; done
  mkdir -p "$LOG_DIR"
  "$@" >"$LOG_DIR/$name.log" 2>&1 </dev/null &
  RUNNING[$!]=$name
  WEIGHT[$!]=$weight
  RUNNING_WEIGHT=$((RUNNING_WEIGHT + weight))
}
# $1 name, $2.. the command. Runs it in the foreground; its failure ends the script.
run_now() {
  local name=$1
  shift
  log "+ [$name] $*"
  [[ $DRY_RUN == 1 ]] && return 0
  mkdir -p "$LOG_DIR"
  "$@" >"$LOG_DIR/$name.log" 2>&1 </dev/null \
    || { log "FAILED: $name (log $LOG_DIR/$name.log)"; exit 1; }
}
wait_all() {
  while (( ${#RUNNING[@]} > 0 )); do reap_one; done
  if (( ${#FAILED[@]} > 0 )); then
    log "FAILED: ${FAILED[*]} (logs in $LOG_DIR)"
    FAILED=()
    return 1
  fi
}
on_interrupt() {
  log "interrupted: stopping local clients; detached Modal apps keep running" \
    "(modal app list / modal app stop <id>)"
  kill -TERM "${!RUNNING[@]}" 2>/dev/null || true
  wait
  exit 130
}
trap on_interrupt INT TERM

# ---------------------------------------------------------------------------
# plan and confirmation
# ---------------------------------------------------------------------------
# $1 level. Prints "<items s> <bytes> <MiB per process>".
gen_profile() { echo "$(gen_seconds "$1") $(gen_bytes "$1") $(gen_mb "$1")"; }
datagen_plan() {
  local level basis data n t b mb shards per k minutes flag
  local cpus=0 core_h=0 tb=0 usd=0 worst=0
  printf '== datagen into the Volume %s: one sampling process per CPU, %d CPUs per container, at most %d min per dataset, all at once\n' \
    "$DATA_VOL" "$DATAGEN_CPUS" "$DATAGEN_MINUTES"
  while read -r level basis data; do
    n=$(data_value "$data" num_shots)
    read -r t b mb <<<"$(gen_profile "$level")"
    read -r shards per k minutes flag <<<"$(datagen_size "$n" "$t" "$b")"
    case $flag in
      ITEM_OVER_TARGET) flag="  OVER: one $ITEM takes longer than DATAGEN_MINUTES" ;;
      CONTAINER_CAP) flag="  OVER: raise DATAGEN_MAX_CONTAINERS" ;;
      *) flag="" ;;
    esac
    printf '%-46s %10s %ss: %6d shards of %7d, %4d containers x %d CPUs, %6d MiB each, about %5s min, %7.1f GB%s\n' \
      "$data" "$n" "$ITEM" "$shards" "$per" "$k" "$DATAGEN_CPUS" $((mb * DATAGEN_CPUS)) "$minutes" \
      "$(awk -v n="$n" -v b="$b" 'BEGIN { print n * b / 1e9 }')" "$flag"
    read -r cpus core_h tb usd worst <<<"$(awk -v a="$cpus" -v ch="$core_h" -v tb="$tb" -v u="$usd" \
      -v w="$worst" -v k="$k" -v c="$DATAGEN_CPUS" -v n="$n" -v t="$t" -v b="$b" -v mb="$mb" \
      -v m="$minutes" -v pc="$USD_CORE" -v pg="$USD_GIB" 'BEGIN {
        s = n * t
        printf "%d %f %f %f %f\n", a + k * c, ch + s / 3600, tb + n * b / 1e12,
          u + s * (pc + mb / 1024 * pg), (m > w ? m : w)
      }')"
  done < <(datasets)
  printf 'datagen total: %d CPUs at once, %.0f core-hours, %.2f TB, about $%.0f, longest %.1f min\n' \
    "$cpus" "$core_h" "$tb" "$usd" "$worst"
}
eval_plan() {
  local level basis data cascade start stop run n k note
  local runs=0 peak=0 worst=0
  if declare -F eval_containers >/dev/null; then
    printf '== eval on %s, data Volume %s: containers sized per run (eval_containers), at most %d GPUs at once\n' \
      "$GPU" "$DATA_VOL" "$MAX_GPUS"
  else
    printf '== eval on %s, data Volume %s: one container per %d %ss, at most %d GPUs at once\n' \
      "$GPU" "$DATA_VOL" "$ITEMS_PER_CONTAINER" "$ITEM" "$MAX_GPUS"
  fi
  while read -r level basis data cascade start stop run; do
    n=$((stop - start))
    k=$(eval_size "$n" "$level" "$cascade")
    note=""
    (( n == $(data_value "$data" num_shots) )) || note="  (${ITEM}s $start to $stop of its dataset, in ${run##*/})"
    if reuses "$cascade"; then note="  (reusing the lead: $(reuse_size "$n" "$level" "$cascade"))"; fi
    printf '%-46s %10s %ss  %-46s %4d x %s%s\n' "$data" "$n" "$ITEM" "$cascade" "$k" "$GPU" "$note"
    runs=$((runs + 1))
    (( k > peak )) && peak=$k
    worst=$((worst + k))
  done < <(runs)
  printf 'eval total: %d runs, %d containers; worst case %s GPU-h (containers x timeout %d s x (1 + %d retries))\n' \
    "$runs" "$worst" \
    "$(awk -v k="$worst" -v t="$TIMEOUT_S" -v r="$RETRIES" 'BEGIN { printf "%.0f", k * t * (1 + r) / 3600 }')" \
    "$TIMEOUT_S" "$RETRIES"
  (( peak > MAX_GPUS )) && printf 'note: the largest run (%d GPUs) exceeds MAX_GPUS %d; it starts alone\n' "$peak" "$MAX_GPUS"
  [[ -z $REUSE_LEAD ]] || printf 'reuse: %s runs first and alone on every dataset; then every other run starts, those of "%s" decoding only the shots a shared prefix rejected, in the containers in brackets (job.reuse); the totals count every run without reuse\n' "$REUSE_LEAD" "$REUSE_CASCADES"
  printf 'RUN_TAG %s (one commit per tag; this tree is at %s), PART_ITEMS %d\n' "$RUN_TAG" \
    "$(git rev-parse --short HEAD 2>/dev/null || echo 'no commit')" "$PART_ITEMS"
}
# $1 the phase. Prints its plan.
plan() {
  datagen_plan
  [[ ${1:-eval} == data ]] || eval_plan
}
# $1 the phase. Prints its plan, then reads one typed yes from the terminal;
# exits 2 otherwise.
confirm() {
  plan "$1"
  [[ $DRY_RUN == 1 ]] && return 0
  local answer=""
  { printf 'Type yes to launch on Modal: ' >/dev/tty && read -r answer </dev/tty; } 2>/dev/null \
    || die "no terminal to confirm on; nothing started"
  [[ $answer == yes ]] || die "not confirmed; nothing started"
}

# ---------------------------------------------------------------------------
# the tag's commit
# ---------------------------------------------------------------------------
# A RUN_TAG holds the runs of one commit, decoded from a clean tree: a rerun
# resumes from earlier launches' shards and job.reuse takes one run's answers
# into another, so two commits under one tag would mix two codes in one number.
# The tag's commit is one line on the runs Volume, beside its runs.
TAG_COMMIT=$RUN_DIR/commit
HEAD_COMMIT=""
TAG_IS_NEW=0
# $* why an eval launch may not start. Ends the script; a dry run logs it and
# goes on, so an uncommitted script edit can still be dry-run.
refuse() {
  [[ $DRY_RUN == 1 ]] || die "$*"
  log "DRY_RUN: an eval launch would be refused: $*"
}
# True when the working tree is clean and at HEAD_COMMIT.
at_head_commit() {
  local head status
  head=$(git rev-parse HEAD 2>/dev/null) && status=$(git status --porcelain 2>/dev/null) \
    && [[ $head == "$HEAD_COMMIT" && -z $status ]]
}
# Refuses an eval launch unless the working tree is clean and at the commit
# RUN_TAG was first launched at. A tag with no run yet is new (TAG_IS_NEW).
check_tag_commit() {
  local file recorded
  HEAD_COMMIT=$(git rev-parse HEAD 2>/dev/null) \
    || die "no git commit here: RUN_TAG $RUN_TAG must name the commit its runs are decoded at"
  at_head_commit \
    || refuse "the working tree is dirty, so no commit describes what RUN_TAG $RUN_TAG would run: commit the changes first"
  file=$(mktemp)
  if "$MODAL" volume get --force "$RUNS_VOL" "$TAG_COMMIT" "$file" >/dev/null 2>&1 </dev/null; then
    recorded=$(<"$file")
    [[ $recorded == "$HEAD_COMMIT" ]] \
      || refuse "RUN_TAG $RUN_TAG holds the runs of commit $recorded and this tree is at $HEAD_COMMIT: check out that commit to continue the tag, or launch under a new RUN_TAG"
  elif volume_has "$RUNS_VOL" "$RUN_DIR"; then
    refuse "RUN_TAG $RUN_TAG holds runs but no commit record ($TAG_COMMIT on the Volume $RUNS_VOL): it was launched before the record existed. To continue it, check out the commit its runs' provenance.json name and record it: f=\$(mktemp) && git rev-parse HEAD >\$f && $MODAL volume put $RUNS_VOL \$f $TAG_COMMIT"
  else
    TAG_IS_NEW=1
  fi
  rm -f "$file"
}
# Records HEAD_COMMIT as a new tag's commit. `put` without --force does not
# overwrite, so a record another launch wrote meanwhile ends this one.
record_tag_commit() {
  [[ $TAG_IS_NEW == 1 && $DRY_RUN == 0 ]] || return 0
  local file
  file=$(mktemp)
  echo "$HEAD_COMMIT" >"$file"
  if ! "$MODAL" volume put "$RUNS_VOL" "$file" "$TAG_COMMIT" >/dev/null </dev/null; then
    rm -f "$file"
    die "could not record commit $HEAD_COMMIT of RUN_TAG $RUN_TAG at $TAG_COMMIT on the Volume $RUNS_VOL; nothing started"
  fi
  rm -f "$file"
  log "RUN_TAG $RUN_TAG holds the runs of commit $HEAD_COMMIT"
}
# $@ an eval command. Runs it only while the tree is still at the tag's commit:
# the image is built from the working tree at each submission, which the launch
# queue and the lead wave put hours after check_tag_commit.
run_at_commit() {
  at_head_commit \
    || { echo "not submitted: the working tree is no longer clean at commit $HEAD_COMMIT of RUN_TAG $RUN_TAG" >&2; return 1; }
  "$@"
}

# ---------------------------------------------------------------------------
# phases
# ---------------------------------------------------------------------------
data_launch() {
  local level basis data path n t b mb shards per k minutes flag
  while read -r level basis data; do
    path=$(data_value "$data" path)
    if volume_has "$DATA_VOL" "$path/meta.json"; then log "have $path"; continue; fi
    n=$(data_value "$data" num_shots)
    read -r t b mb <<<"$(gen_profile "$level")"
    read -r shards per k minutes flag <<<"$(datagen_size "$n" "$t" "$b")"
    launch "datagen_$data" 0 1 "$PYTHON" -m deploy.main job=datagen "data=$data" \
      launcher=modal launcher.confirmed=true launcher.detach=true \
      "launcher.datagen_cpus=$DATAGEN_CPUS" "launcher.datagen_memory_mb=$((mb * DATAGEN_CPUS))" \
      "job.shard_shots=$per" "launcher.datagen_containers=$k" \
      "launcher.retries=$RETRIES" "launcher.timeout_s=$DATAGEN_TIMEOUT_S"
  done < <(datasets)
  wait_all
}
# One upload per basis and set of ML configs among the selected runs, serially,
# before the runs: two runs that name one checkpoint then never upload it at once.
upload() {
  local level basis data cascade key
  local -A seen=()
  while read -r level basis data cascade _; do
    has_ml "$cascade" || continue
    key="$basis $(ml_configs "$cascade")"
    [[ -z ${seen[$key]:-} ]] || continue
    seen[$key]=1
    run_now "upload_mem${basis}_$cascade" "$PYTHON" -m deploy.main job=upload \
      "data=$data" "cascade=$cascade" launcher=modal launcher.confirmed=true
  done < <(runs)
  (( ${#seen[@]} > 0 )) || log "no selected run has an ML entry: no upload"
}
declare -A LEAD_DONE=()
# $1 data config. True when its lead run has a summary on the runs Volume (one
# listing per dataset).
lead_finished() {
  if [[ -z ${LEAD_DONE[$1]:-} ]]; then
    LEAD_DONE[$1]=no
    if volume_has "$RUNS_VOL" "$(run_path "$1" "$REUSE_LEAD")/summary.json"; then LEAD_DONE[$1]=yes; fi
  fi
  [[ ${LEAD_DONE[$1]} == yes ]]
}
# $1 cascade. True when it is not the lead and may reuse the lead's record.
reuses() { [[ -n $REUSE_LEAD && $1 != "$REUSE_LEAD" && " $REUSE_CASCADES " == *" $1 "* ]]; }
# $1 items, $2 level, $3 cascade. Prints the containers of a run that reuses its
# dataset's finished lead: the caller's reuse_containers, else 1 (the
# orchestrator scales the run's containers to the few shots left).
reuse_size() {
  if declare -F reuse_containers >/dev/null; then reuse_containers "$@"; return; fi
  echo 1
}
# $1 the wave: lead (REUSE_LEAD only), rest (every other cascade) or all.
# A run of the rest wave that reuses its dataset's finished lead holds its
# reuse_size of MAX_GPUS, not its containers without reuse.
eval_wave() {
  local wave=$1 level basis data cascade start stop run k weight n named
  while read -r level basis data cascade start stop run; do
    if [[ $wave == lead && $cascade != "$REUSE_LEAD" ]]; then continue; fi
    if [[ $wave == rest && $cascade == "$REUSE_LEAD" ]]; then continue; fi
    if volume_has "$RUNS_VOL" "$run/summary.json"; then log "finished $run"; continue; fi
    n=$((stop - start))
    k=$(eval_size "$n" "$level" "$cascade")
    weight=$k
    named=""
    (( start == 0 )) || named="job.eval_start=$start"
    (( stop == $(data_value "$data" num_shots) )) || named="$named job.num_eval=$stop"
    if [[ $wave == rest ]] && reuses "$cascade" && lead_finished "$data"; then
      weight=$(reuse_size "$n" "$level" "$cascade")
      if declare -F reuse_containers >/dev/null; then named="$named job.reuse_containers=$weight"; fi
    fi
    launch "eval_${data}_${run##*/}" "$weight" "$MAX_GPUS" run_at_commit "$PYTHON" -m deploy.main job=eval \
      "data=$data" "cascade=$cascade" launcher=modal launcher.confirmed=true \
      launcher.detach=true "launcher.containers=$k" "launcher.gpu=$GPU" \
      "launcher.timeout_s=$TIMEOUT_S" "job.part_items=$PART_ITEMS" \
      "launcher.retries=$RETRIES" "hydra.run.dir=$RUN_ROOT/$run" \
      ${REUSE_LEAD:+job.reuse=true} $named
  done < <(runs)
  wait_all
}
# With REUSE_LEAD among the cascades: that cascade on every dataset, and nothing
# else until those runs have ended; then the others, which reuse a finished
# run's prefix (job.reuse). A dataset whose lead failed still runs its others,
# at full size and weight.
eval_launch() {
  if [[ -z $REUSE_LEAD || " $CASCADES " != *" $REUSE_LEAD "* ]]; then
    eval_wave all
    return
  fi
  local failed=0
  eval_wave lead || failed=1
  eval_wave rest || failed=1
  return $failed
}
collect() {
  local level basis data cascade start stop run file listing finished=() missing=()
  while read -r level basis data cascade start stop run; do
    # one listing per run: each modal CLI call is slow
    listing=$("$MODAL" volume ls --json "$RUNS_VOL" "$run" 2>/dev/null </dev/null) || listing=""
    if [[ $listing != *"/summary.json\""* ]]; then missing+=("$run"); continue; fi
    finished+=("$run")
    [[ $DRY_RUN == 1 ]] || mkdir -p "$RUN_ROOT/$run"
    for file in $RESULT_FILES; do
      [[ $listing == *"/$file\""* ]] || continue
      launch "get-$data-${run##*/}-$file" 1 "$GET_PARALLEL" \
        "$MODAL" volume get --force "$RUNS_VOL" "$run/$file" "$RUN_ROOT/$run/$file"
    done
  done < <(runs)
  wait_all
  printf 'finished: %d\n' "${#finished[@]}"
  for run in ${finished[@]+"${finished[@]}"}; do printf '  %s\n' "$run"; done
  printf 'missing: %d\n' "${#missing[@]}"
  for run in ${missing[@]+"${missing[@]}"}; do printf '  %s\n' "$run"; done
}

launch_main() {
  check_configs
  case ${1:-} in
    plan) plan eval ;;
    data) confirm data; data_launch ;;
    eval) check_tag_commit; confirm eval; record_tag_commit; data_launch; upload; eval_launch ;;
    collect) collect ;;
    *)
      echo "usage: $0 {plan|data|eval|collect}" >&2
      exit 2
      ;;
  esac
}
