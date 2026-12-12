#!/usr/bin/env bash
# usage: WORK=... bash scripts/deliver.sh [--push]
# Copies experiment T2X's report into the repository (reports/h100/<UTC date>_t2x/), with a sanitized run archive
# seqlen_report_t2x.tgz: the run_arm outputs (runs/), the trainer's full logs with the embedded source
# (logs/<arm>_<tag>/<run id>.txt, the files an upstream PR attaches) and the job logs. Node hashes -> node-1..N,
# $WORK / $HOME paths -> placeholders. With --push: git add, commit, pull --rebase, push.
set -euo pipefail
: "${WORK:?set WORK}"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
DATE=$(date -u +%F)
XNAME=t2x
DEST=$REPO/reports/h100/${DATE}_$XNAME
[ -f "$WORK/report/REPORT_T2X.md" ] || { echo "missing $WORK/report/REPORT_T2X.md (write the report first)"; exit 1; }
mkdir -p "$DEST"
for f in REPORT_T2X.md RESULTS_T2X.md LOG_T2X.md summary_t2x.json flops_t2x_cum.json fig_t2x_time.png fig_t2x_flops.png \
         fig_t2x_windows.png table_t2x.png; do
  [ -f "$WORK/report/$f" ] && cp "$WORK/report/$f" "$DEST/"
done
TMP=$(mktemp -d); mkdir -p "$TMP/runs"
cp "$WORK"/runs/t2x_*.out* "$TMP/runs/" 2>/dev/null || true
mkdir -p "$TMP/jobs"; cp "$WORK"/campaign_t2x*.log "$TMP/jobs/" 2>/dev/null || true
[ -d "$WORK/runs_moved" ] && cp -r "$WORK/runs_moved" "$TMP/"
# full trainer logs: each .out names its log (a line "logs/<run id>.txt") and its run directory (dir=<name>)
nlog=0
for o in "$WORK"/runs/t2x_*.out; do
  [ -f "$o" ] || continue
  d=$(grep -m1 -oE '^arm=.* dir=[^ ]+' "$o" | sed 's/.* dir=//'); l=$(grep -m1 -E '^logs/[^ ]+\.txt$' "$o" || true)
  [ -n "$d" ] && [ -n "$l" ] && [ -f "$WORK/$d/$l" ] || { echo "no full log for $(basename "$o")"; continue; }
  k=$(basename "$o" .out); mkdir -p "$TMP/logs/$k"; cp "$WORK/$d/$l" "$TMP/logs/$k/"; nlog=$((nlog + 1))
done
echo "full logs: $nlog"
# node hashes -> node-1, node-2, ... (sorted; the same node gets the same label in every file and in the report)
NODEMAP=(-e "s/@@no-node@@//"); i=0
for h in $(grep -rhoE '^node_id=[0-9a-f]+' "$TMP" "$DEST" 2>/dev/null | cut -d= -f2 | sort -u); do
  i=$((i + 1)); NODEMAP+=(-e "s/$h/node-$i/g")
done
echo "nodes: $i"
find "$TMP" "$DEST" -type f ! -name '*.png' ! -name '*.tgz' | while read -r f; do
  sed -i "${NODEMAP[@]}" -e "s#$WORK#\$WORK#g" -e "s#$HOME#\$HOME#g" \
         -e "s#/tmp/$USER-seqlen-cache#\$LOCAL_CACHE#g" "$f"
done
if grep -rqF "$(hostname)" "$TMP" "$DEST" || grep -rqE "/$USER(/|-)" "$TMP" "$DEST"; then
  echo "host or user name found in the delivery; remove it first"; rm -rf "$TMP"; exit 1; fi
tar czf "$DEST/seqlen_report_$XNAME.tgz" -C "$TMP" .
rm -rf "$TMP"
echo "delivery: $DEST"; ls -la "$DEST"
if [ "${1:-}" = "--push" ]; then
  cd "$REPO"
  git add "reports/h100/${DATE}_$XNAME"
  git commit -m "Report Track 2 experiment T2X on 8xH100: record vs rho-based (A) vs minimax (B) window schedules vs step cut"
  git pull --rebase --autostash
  git push || { b=results/$XNAME-$DATE; echo "push to the current branch failed; pushing branch $b"; git push origin HEAD:refs/heads/$b; }
fi
