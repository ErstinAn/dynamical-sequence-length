#!/usr/bin/env bash
# Generate fixed RULER data with NVIDIA RULER's own prepare.py, after a tokenizer check.
#
# Usage: scripts/ruler/prepare_data.sh --tokenizer DIR --checkpoint_list FILE --max_seq_length L
#            [--num_samples 200] [--seed 42] [--out DIR] [--allow_unverified_tokenizer]
# Environment: RULER_ROOT (from setup_ruler.sh), EVAL_PYTHON (Python with torch + torchtitan).
#
# 1. Every checkpoint in the list was trained with this tokenizer (tokenizer.json SHA-256,
#    vocabulary size, BOS, EOS). Stop on a mismatch. A model config that does not build is a warning.
# 2. Generate $RULER_ROOT/data/seq{L}_n{N}_seed{S}, or reuse it only if its tokenizer
#    fingerprint and settings match.
# 3. Data check: N rows per task, required fields, BOS + prompt + output budget <= L.
#
# RULER counts the prompt without BOS. The model input starts with BOS (as in training and in
# RULER's HF path), so RULER gets the budget L - 1 and BOS takes the last token.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
: "${RULER_ROOT:?Set RULER_ROOT (see setup_ruler.sh)}"
RULER_DIR="$RULER_ROOT/RULER"
DATA_VENV="$RULER_ROOT/venv-data"
EVAL_PYTHON="${EVAL_PYTHON:-python}"
TOKENIZER="" LIST="" LEN="" NUM=200 SEED=42 OUT="" ALLOW=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tokenizer) TOKENIZER="$(realpath "$2")"; shift 2 ;;
        --checkpoint_list) LIST="$2"; shift 2 ;;
        --max_seq_length) LEN="$2"; shift 2 ;;
        --num_samples) NUM="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --allow_unverified_tokenizer) ALLOW=(--allow_unverified_tokenizer); shift ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$TOKENIZER" && -n "$LIST" && -n "$LEN" ]] || {
    echo "Pass --tokenizer, --checkpoint_list and --max_seq_length" >&2; exit 2; }
OUT="${OUT:-$RULER_ROOT/data/seq${LEN}_n${NUM}_seed${SEED}}"
TASKS=(niah_multikey_2 niah_multivalue vt)
CHECK=("$EVAL_PYTHON" "$REPO/scripts/ruler/check_inputs.py" --tokenizer "$TOKENIZER" --ruler_dir "$RULER_DIR")

echo "== 1. Tokenizer and model-config check against the checkpoints"
"${CHECK[@]}" --checkpoint_list "$LIST" "${ALLOW[@]}"

echo "== 2. Data in $OUT"
FP_NEW="$("$EVAL_PYTHON" -c "import sys, json; sys.path.insert(0, '$REPO/scripts/ruler'); \
import common; print(json.dumps(common.tokenizer_fingerprint('$TOKENIZER'), indent=2))")"
RULER_LEN=$((LEN - 1))  # one token for BOS
META_NEW="$(printf '{"max_seq_length": %d, "ruler_max_seq_length": %d, "bos_reserved": 1, "num_samples": %d, "random_seed": %d, "template": "base", "tasks": ["niah_multikey_2", "niah_multivalue", "vt"], "ruler_commit": "%s"}' \
    "$LEN" "$RULER_LEN" "$NUM" "$SEED" "$(git -C "$RULER_DIR" rev-parse HEAD)")"
if compgen -G "$OUT/*/validation.jsonl" > /dev/null; then
    [[ -f "$OUT/tokenizer_fingerprint.json" && -f "$OUT/data_meta.json" ]] || {
        echo "$OUT has data but no tokenizer_fingerprint.json or data_meta.json. Remove it and rerun." >&2; exit 1; }
    "$EVAL_PYTHON" - "$OUT" "$FP_NEW" "$META_NEW" <<'PY' || { echo "$OUT was built with other settings. Use another --out." >&2; exit 1; }
import json, sys
out, fp_new, meta_new = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
fp_old = json.load(open(f"{out}/tokenizer_fingerprint.json"))
meta_old = json.load(open(f"{out}/data_meta.json"))
keys = ("tokenizer_json_sha256", "vocab_size", "bos_id", "eos_id")
ok = all(fp_old[k] == fp_new[k] for k in keys) and all(meta_old.get(k) == v for k, v in meta_new.items())
sys.exit(0 if ok else 1)
PY
fi
[[ -s "$RULER_DIR/scripts/data/synthetic/json/PaulGrahamEssays.json" ]] || {
    echo "Missing essay haystack. Run scripts/ruler/setup_ruler.sh" >&2; exit 2; }
mkdir -p "$OUT"
(
    export PATH="$DATA_VENV/bin:$PATH" NLTK_DATA="$RULER_ROOT/nltk_data" TOKENIZERS_PARALLELISM=false
    cd "$RULER_DIR/scripts/data"
    for task in "${TASKS[@]}"; do
        python prepare.py --save_dir "$OUT" --benchmark synthetic --task "$task" \
            --tokenizer_path "$TOKENIZER" --tokenizer_type hf --max_seq_length "$RULER_LEN" \
            --model_template_type base --num_samples "$NUM" --random_seed "$SEED" \
            | grep -E "^Prepare|^Skip|Error" || true
    done
)
printf '%s\n' "$FP_NEW" > "$OUT/tokenizer_fingerprint.json"
printf '%s\n' "$META_NEW" > "$OUT/data_meta.json"
sha256sum "$RULER_DIR/scripts/data/synthetic/json/PaulGrahamEssays.json" > "$OUT/haystack_sha256.txt"

echo "== 3. Data check"
"${CHECK[@]}" --data_dirs "$OUT"
echo "Data ready: $OUT"
