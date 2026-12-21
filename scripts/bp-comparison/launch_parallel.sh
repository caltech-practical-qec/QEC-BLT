#!/usr/bin/env bash
# Launch several `job=bp_comparison` runs on Modal at once, on one typed yes.
#
#   scripts/bp-comparison/launch_parallel.sh LOG_DIR < commands
#
# stdin: one `python -m deploy.main job=bp_comparison launcher=modal ...` command
# per line, shell-quoted (`relay_grid.py` and `layer_analysis.py plan` write
# them); blank lines and `#` comments are skipped. Set PATH, PYTHONPATH and
# MODAL_PROFILE before calling.
#
# 1. Every command runs once with no terminal, so `deploy.main` prints its plan
#    and starts nothing. A run whose output file (the plan's `writes` line)
#    exists is skipped; a command that prints no plan stops the script.
# 2. One typed `yes` on /dev/tty covers every run left.
# 3. Every run left starts at once with `launcher.confirmed=true`, 2 s apart so
#    each gets its own run directory (named to the second), logging to
#    LOG_DIR/run<k>.log. The local clients write the results when their
#    containers return: keep this terminal up until every run ends.
# Exit status: the number of runs that failed. Run from the repository root.
set -u

if [ $# -ne 1 ]; then
  echo "usage: $0 LOG_DIR < commands" >&2
  exit 2
fi
log_dir=$1
mkdir -p "$log_dir"

cmds=()
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in '' | '#'*) continue ;; esac
  cmds+=("$line")
done
if [ ${#cmds[@]} -eq 0 ]; then
  echo "no command on stdin" >&2
  exit 2
fi

# 1. plans
todo=()
for i in "${!cmds[@]}"; do
  k=$((i + 1))
  plan=$(eval "${cmds[$i]}" </dev/null 2>&1)
  out=$(printf '%s\n' "$plan" | sed -n 's/^  writes //p' | head -n 1)
  if [ -z "$out" ]; then
    printf '%s\n' "$plan" >&2
    echo "run $k: no plan; nothing started" >&2
    exit 2
  fi
  if [ -e "$out" ]; then
    echo "== run $k: skipped, $out exists"
    continue
  fi
  echo "== run $k of ${#cmds[@]}"
  printf '%s\n' "$plan" | grep -v 'needs a person at an interactive terminal'
  todo+=("$i")
done
if [ ${#todo[@]} -eq 0 ]; then
  echo "every run's output exists; nothing to start"
  exit 0
fi

# 2. one yes
echo
echo "${#todo[@]} run(s) above start at once, 2 containers each."
if ! { exec 3</dev/tty; } 2>/dev/null; then
  echo "no terminal; nothing started" >&2
  exit 2
fi
printf 'Type yes to submit them all: '
read -r answer <&3
exec 3<&-
if [ "$answer" != "yes" ]; then
  echo "not submitted" >&2
  exit 2
fi

# 3. launch
awake=()
command -v caffeinate >/dev/null && awake=(caffeinate -i)
pids=()
for i in "${todo[@]}"; do
  k=$((i + 1))
  log="$log_dir/run$k.log"
  echo "starting run $k: $log"
  eval "${awake[*]-} ${cmds[$i]} launcher.confirmed=true" </dev/null >"$log" 2>&1 &
  pids+=("$!:$k")
  sleep 2
done
failed=0
for entry in "${pids[@]}"; do
  pid=${entry%%:*}
  k=${entry##*:}
  if wait "$pid"; then
    echo "run $k done"
  else
    echo "run $k FAILED: $log_dir/run$k.log" >&2
    failed=$((failed + 1))
  fi
done
echo "$((${#pids[@]} - failed)) of ${#pids[@]} run(s) done, $failed failed"
exit "$failed"
