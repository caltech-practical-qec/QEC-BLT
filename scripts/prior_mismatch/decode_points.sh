#!/usr/bin/env bash
# Decode prepared blocks on one card: for each point the identity checks once, the arms
# in turn (each resumes at its first undecoded block), the ML fallback, then the summary.
#   GPU=0 TAG=fig3 POINTS="Z:0.0025 X:0.0025" ARMS="E B A" \
#       bash scripts/prior_mismatch/decode_points.sh
# STAGES: the stages decoded with (default: every stage of `decode.CONFIG`). CUT: the
# stages at which a new segment of the cascade starts (`oracle_arms --cut`). READ: the
# stages the summary is read to. PY: the python to run with.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-python}
GPU=${GPU:-0}
TAG=${TAG:-fig2}
CUT=${CUT:+--cut $CUT}
S=${STAGES:+--stages $STAGES}
READ=${READ:+--read $READ}
A="$PY -m scripts.prior_mismatch.oracle_arms"
KEEP="^\[decode|^DECODE|^\[anchor|^\[ml\]|^ML|anchor failed|Error|Traceback"
for point in $POINTS; do
  P="--tag $TAG --basis ${point%%:*} --per ${point##*:}"
  dir=runs/prior_mismatch/oracle/$TAG/$($PY -m scripts.prior_mismatch.points tag "${point%%:*}" "${point##*:}")
  if [ ! -e "$dir/anchor${STAGES:+.$STAGES}.ok" ]; then
    $A anchor $P $S $CUT --gpu "$GPU" --shots "${ANCHOR_SHOTS:-250}" 2>&1 \
      | grep -a --line-buffered -E "$KEEP" | sed -u "s/^/$point /"
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "DECODE POINTS FAILED at $point anchor"; exit 1; }
    touch "$dir/anchor${STAGES:+.$STAGES}.ok"
  fi
  for arm in ${ARMS:-E B s2p2 s4p4 s8p8 s16p16 A}; do
    $A decode $P $S $CUT --arm "$arm" --gpu "$GPU" --group "${GROUP:-16}" 2>&1 \
      | grep -a --line-buffered -E "$KEEP" | sed -u "s/^/$point /"
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "DECODE POINTS FAILED at $point arm $arm"; exit 1; }
  done
  $A ml $P --gpu "$GPU" 2>&1 | grep -a --line-buffered -E "$KEEP" | sed -u "s/^/$point /"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "DECODE POINTS FAILED at $point ml"; exit 1; }
  $A summary $P $S $READ 2>&1 | grep -a -v -i "warn\|Loading" | sed -u "s/^/$point /"
done
echo "DECODE POINTS DONE"
