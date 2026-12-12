#!/usr/bin/env bash
# usage: WORK=... [FIRST_ROUND=k] bash scripts/run_interleaved.sh <last_round> <arm> [<arm> ...]
# Rounds FIRST_ROUND (default 1) .. last_round. Round r runs every arm once with tag r<r>. The arm order rotates by one position each round, so no arm
# always runs first (counterbalances slow drift and order effects). Restartable: a run whose log already has
# its final val_loss line is skipped; a previous unfinished attempt is kept as <log>.attempt<k> (never deleted).
# Exit: 0 when every run of every round finished; 3 on a hardware-guard abort (stop at once); 1 if some run failed.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
N=$1; shift
ARMS=("$@"); K=${#ARMS[@]}
status=0
for r in $(seq "${FIRST_ROUND:-1}" "$N"); do
  for i in $(seq 0 $((K - 1))); do
    arm=${ARMS[$(( (i + r - 1) % K ))]}
    out=$WORK/runs/${arm}_r$r.out
    if [ -f "$out" ] && grep -qE 'step:([0-9]+)/\1 val_loss' "$out"; then continue; fi
    if [ -f "$out" ]; then k=1; while [ -e "$out.attempt$k" ]; do k=$((k + 1)); done; mv "$out" "$out.attempt$k"; fi
    bash "$HERE/run_arm.sh" "$arm" "r$r"; rc=$?
    if [ $rc -eq 3 ]; then echo "hardware guard failed; stopping"; exit 3; fi
    [ $rc -ne 0 ] && status=1
  done
done
exit $status
