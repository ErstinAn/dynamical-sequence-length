#!/usr/bin/env bash
# usage: WORK=... bash scripts/campaign.sh t1|t2
# The whole fixed measurement plan of one track, on ONE node. Restartable (finished runs are skipped).
# The sample sizes are fixed in advance; do not extend them after looking at results.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${WORK:?set WORK}"
R=$HERE/run_interleaved.sh
PY="$WORK/venv/bin/python"
fatal() { [ "$1" -eq 3 ] && { echo "campaign: hardware guard abort"; exit 3; }; }
case "${1:-}" in
  t1)
    # smoke: one run per arm type, also checks the curve (VAL_LOSS_EVERY) build
    for a in t1_base t1_cand t1_cvcand; do
      f=$WORK/runs/${a}_smoke.out
      grep -qE 'step:([0-9]+)/\1 val_loss' "$f" 2>/dev/null && continue
      bash "$HERE/run_arm.sh" $a smoke; rc=$?; fatal $rc
      [ $rc -ne 0 ] && echo "campaign: smoke $a failed (rc=$rc); see $f"
    done
    bash $R 12 t1_base t1_cand t1_cut; rc=$?; fatal $rc       # formal timed comparison (36 runs)
    bash $R 3 t1_cvbase t1_cvcand; rc2=$?; fatal $rc2        # loss-curve runs (not timed; optional)
    [ $rc2 -ne 0 ] && echo "campaign: some curve runs failed; the figure will show final points only for that arm"
    ;;
  t2)
    bash $R 6 t2_base t2_cand t2_cut; rc=$?; fatal $rc         # 6 rounds with the step-cut control
    bash $R 12 t2_base t2_cand; rc=$?; fatal $rc               # rounds 7-12 of base and candidate (30 runs total)
    ;;
  *) echo "usage: campaign.sh t1|t2"; exit 2 ;;
esac
"$PY" "$HERE/analyze.py" "$WORK" "$1"
echo "campaign $1 finished (last formal phase rc=$rc)"
