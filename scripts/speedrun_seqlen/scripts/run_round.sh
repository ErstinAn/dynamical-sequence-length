#!/usr/bin/env bash
# usage: WORK=... bash scripts/run_round.sh <K>       (one job on one exclusive 8xH100 node)
# Runs round K of experiment T2X on THIS node: t2x_base, t2x_A, t2x_B, t2x_cut once each, TRAIN_SEED=K, the order
# rotated by K (as run_interleaved.sh). A round never spans two nodes: if round K already has a finished run from
# another node (node_id differs), all its logs move to $WORK/runs_moved/ and the whole round reruns here.
# Restartable on the same node: finished runs are skipped. Exit 3 = hardware guard (no run).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${WORK:?set WORK}"
K=$1
mkdir -p "$WORK/runs"
me=$(hostname | sha1sum | cut -c1-8)
for f in "$WORK"/runs/t2x_*_r$K.out; do
  [ -f "$f" ] || continue
  n=$(grep -m1 '^node_id=' "$f" | cut -d= -f2)
  if [ -n "$n" ] && [ "$n" != "$me" ]; then
    d=$WORK/runs_moved/r$K-$(date -u +%Y%m%dT%H%M%S); mkdir -p "$d"
    mv "$WORK"/runs/t2x_*_r$K.out* "$d/"
    echo "round $K: earlier logs are from node $n, this node is $me; moved them to $d; rerunning the whole round"
    break
  fi
done
export REQUIRE_GPU=${REQUIRE_GPU:-H100 80GB HBM3}
export RUN_TIMEOUT=${RUN_TIMEOUT:-60m}
echo "round $K on node $me: start $(date -Is)"
FIRST_ROUND=$K bash "$HERE/run_interleaved.sh" "$K" t2x_base t2x_A t2x_B t2x_cut; rc=$?
echo "round $K on node $me: end $(date -Is) rc=$rc"
exit $rc
