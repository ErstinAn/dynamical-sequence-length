#!/usr/bin/env bash
# usage: WORK=/local/disk/seqlen bash scripts/setup.sh      (run setup_env.sh first)
# Makes:  $WORK/upstream  pristine modded-nanogpt @ 4ea6b93 (record #92 = Track 1 baseline); holds the data
#         $WORK/cand      same commit + patches/track1_window_schedule.patch            (Track 1 candidate)
#         $WORK/base_cv   upstream + patches/track1_val_every.patch  (curve runs only: VAL_LOSS_EVERY env)
#         $WORK/cand_cv   cand + patches/track1_val_every.patch       (curve runs only)
#         $WORK/t2        Track 2 record code (2025-12-31) + our version (env-switchable window schedule)
set -euo pipefail
: "${WORK:?set WORK}"
source "$WORK/env.sh"
PKG=$(cd "$(dirname "$0")/.." && pwd)
C=4ea6b93
[ -d "$WORK/upstream/.git" ] || git clone https://github.com/KellerJordan/modded-nanogpt.git "$WORK/upstream"
git -C "$WORK/upstream" checkout -q "$C"
if git -C "$WORK/upstream" status --short --untracked-files=no | grep -q .; then echo "upstream checkout is not clean"; exit 1; fi
mk() {  # mk <dir> <check-file:check-string>... -- <patch>...   (recreated if any check fails)
  local d=$1; shift; local checks=(); while [ "$1" != "--" ]; do checks+=("$1"); shift; done; shift
  local ok=1
  if [ -d "$d" ]; then
    [ "$(git -C "$d" rev-parse --short=7 HEAD 2>/dev/null)" = "$C" ] || ok=0
    for c in "${checks[@]}"; do grep -q "${c#*:}" "$d/${c%%:*}" 2>/dev/null || ok=0; done
    [ $ok = 1 ] && return 0
    echo "re-creating incomplete tree $d"; git -C "$WORK/upstream" worktree remove --force "$d" 2>/dev/null || rm -rf "$d"
    git -C "$WORK/upstream" worktree prune
  fi
  git -C "$WORK/upstream" worktree add -q --detach "$d" "$C"
  for p in "$@"; do git -C "$d" apply "$PKG/patches/$p"; done
  for c in "${checks[@]}"; do grep -q "${c#*:}" "$d/${c%%:*}" || { echo "patch check failed: $d $c"; exit 1; }; done
  ln -sfn "$WORK/upstream/data/fineweb10B" "$d/data/fineweb10B"
}
mkdir -p "$WORK/upstream/data/fineweb10B"
WS='track_1_short/config.py:WINDOW_SCHEDULE"\]'; VE='track_1_short/config.py:VAL_LOSS_EVERY'
mk "$WORK/cand"    "$WS" -- track1_window_schedule.patch
mk "$WORK/base_cv" "$VE" -- track1_val_every.patch
mk "$WORK/cand_cv" "$WS" "$VE" -- track1_window_schedule.patch track1_val_every.patch
mkdir -p "$WORK/t2"
cp "$PKG/track2/train_gpt.py" "$PKG/track2/train_gpt_record.py" "$WORK/t2/"
# data: Track 2 needs > 24 train shards (24 ran out at step 4722); Track 1 reads < 5 (NSHARDS=10 is enough for t1 only).
NSHARDS=${NSHARDS:-36}
( cd "$WORK/upstream" && HF_HUB_OFFLINE=0 python data/cached_fineweb10B.py $NSHARDS )
# shard check: count, and size = 256-int32 header + 2 bytes/token as the header says (a truncated download fails)
python - "$WORK/upstream/data/fineweb10B" "$NSHARDS" <<'P'
import glob, os, sys, numpy as np
fs = sorted(glob.glob(os.path.join(sys.argv[1], "fineweb_*.bin"))); bad = []
for f in fs:
    h = np.fromfile(f, dtype=np.int32, count=256)
    if h[0] != 20240520 or os.path.getsize(f) != 256 * 4 + 2 * int(h[2]): bad.append(os.path.basename(f))
n = sum("train" in f for f in fs); print("train shards:", n, "val shards:", len(fs) - n, "bad:", bad)
if bad:
    for b in bad: os.remove(os.path.join(sys.argv[1], b))
    sys.exit("removed bad shards; re-run setup.sh")
assert n >= int(sys.argv[2]), f"need {sys.argv[2]} train shards"
P
python -c "import torch; print('torch', torch.__version__); assert torch.__version__.startswith('2.10.0+cu128')"
echo "setup done"
