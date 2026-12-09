#!/usr/bin/env bash
# usage: WORK=... bash scripts/campaign.sh t1|t2|t1h100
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
  t1h100)
    # Time-budgeted Track 1 plan for one 8xH100 node (~3.5 h window). One run costs ~6 min (record, cut) / ~7.5 min
    # (ours) of wall time, almost all compile + CUDA-graph warmup (training itself is ~40 s). The stop rule uses the
    # clock only, never the results: rounds 1-6 of record/ours/cut always run (~2 h); then one loss-curve run per
    # arm; then more record/ours rounds while time is left.
    export REQUIRE_GPU=${REQUIRE_GPU:-H100 80GB HBM3}   # H100 SXM (the record hardware)
    export RUN_TIMEOUT=${RUN_TIMEOUT:-15m}               # a hung run must not eat the whole window
    DEADLINE=$(( $(date +%s) + ${BUDGET_MIN:-180} * 60 ))
    left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
    echo "campaign t1h100: budget ${BUDGET_MIN:-180} min, deadline $(date -d @$DEADLINE -Is)"
    bash $R 6 t1_base t1_cand t1_cut; rc=$?; fatal $rc
    if [ "$(left)" -ge 16 ]; then
      bash $R 1 t1_cvcand t1_cvbase; fatal $?
    else echo "campaign: $(left) min left, no curve runs (figures show final points only)"; fi
    for r in $(seq 7 16); do
      [ "$(left)" -ge 15 ] || { echo "campaign: $(left) min left, stop after round $((r - 1))"; break; }
      # run_interleaved skips finished runs, so asking for r rounds runs only round r (the cut arm stays at 6)
      bash $R $r t1_base t1_cand; rc=$?; fatal $rc
    done
    export SEQLEN_PLAN="t1_base:6,t1_cand:6,t1_cut:6"
    set -- t1
    ;;
  *) echo "usage: campaign.sh t1|t2|t1h100"; exit 2 ;;
esac
"$PY" "$HERE/analyze.py" "$WORK" "$1"
echo "campaign $1 finished (last formal phase rc=$rc)"
