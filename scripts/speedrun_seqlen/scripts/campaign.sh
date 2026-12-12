#!/usr/bin/env bash
# Experiment T2X (RUNBOOK.md): Track 2 record vs schedule A (rho-based eq. 13) vs schedule B (normalized minimax) vs
# the record cut to 4640 steps. 8 rounds; round K runs all four arms once with TRAIN_SEED=K, the order rotates by K.
# Fixed sample size: all 8 rounds always run; do not extend or stop early after looking at results.
# One run is ~17 min of training + compile/warmup + 19 untimed validations (~20-25 min of wall time).
#
#   WORK=... bash scripts/campaign.sh round <K>   one round on this node (multi-node plan: one job per round, K = 1..8)
#   WORK=... bash scripts/campaign.sh t2x         all 8 rounds on this node (single-node fallback, ~12 h)
#   WORK=... bash scripts/campaign.sh analyze     statistics and checks over all finished rounds
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${WORK:?set WORK}"
PY="$WORK/venv/bin/python"
case "${1:-}" in
  round)
    K=${2:?round number 1..8}
    [[ "$K" =~ ^[1-8]$ ]] || { echo "round must be 1..8"; exit 2; }
    bash "$HERE/run_round.sh" "$K"; exit $?
    ;;
  t2x)
    for K in 1 2 3 4 5 6 7 8; do
      bash "$HERE/run_round.sh" "$K"; rc=$?
      [ $rc -eq 3 ] && { echo "campaign: hardware guard abort"; exit 3; }
    done
    ;;
  analyze) ;;
  *) echo "usage: campaign.sh round <K> | t2x | analyze"; exit 2 ;;
esac
"$PY" "$HERE/analyze.py" "$WORK" t2x
