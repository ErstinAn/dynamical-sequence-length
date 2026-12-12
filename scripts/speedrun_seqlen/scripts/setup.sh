#!/usr/bin/env bash
# usage: WORK=/local/disk/seqlen bash scripts/setup.sh      (run setup_env.sh first)
# Makes:  $WORK/upstream  pristine modded-nanogpt @ 4ea6b93 (master); only its data script and the data are used
#         $WORK/t2        track2/train_gpt.py = Track 2 record (2025-12-31, PR #188) + env-selectable window schedule
#                         (track2/changes_vs_record.diff); train_gpt_record.py = the record as logged (reference only)
set -euo pipefail
: "${WORK:?set WORK}"
source "$WORK/env.sh"
PKG=$(cd "$(dirname "$0")/.." && pwd)
C=4ea6b93
[ -d "$WORK/upstream/.git" ] || git clone https://github.com/KellerJordan/modded-nanogpt.git "$WORK/upstream"
git -C "$WORK/upstream" checkout -q "$C"
if git -C "$WORK/upstream" status --short --untracked-files=no | grep -q .; then echo "upstream checkout is not clean"; exit 1; fi
mkdir -p "$WORK/upstream/data/fineweb10B" "$WORK/t2"
cp "$PKG/track2/train_gpt.py" "$PKG/track2/train_gpt_record.py" "$WORK/t2/"
# the record code must be the logged record code + our diff, nothing else
python - "$PKG/track2" <<'P'
import difflib, sys
d = sys.argv[1]
a = open(f"{d}/train_gpt_record.py").read().splitlines(keepends=True)
b = open(f"{d}/train_gpt.py").read().splitlines(keepends=True)
got = "".join(difflib.unified_diff(a, b, "train_gpt_record.py", "train_gpt.py"))
ref = open(f"{d}/changes_vs_record.diff").read()
strip = lambda s: [l for l in s.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]
assert strip(got) == strip(ref), "track2/train_gpt.py does not match train_gpt_record.py + changes_vs_record.diff"
print("track2 code: record + changes_vs_record.diff (ok)")
P
# data: Track 2 needs > 24 train shards (24 ran out at step 4722)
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
