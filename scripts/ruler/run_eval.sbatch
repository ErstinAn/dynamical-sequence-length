#!/usr/bin/env bash
# RULER evaluation over a checkpoint list on one node. One process per visible GPU; checkpoints
# are spread round-robin over the GPUs. A rerun skips finished checkpoints (DONE files).
#
# Usage: sbatch scripts/ruler/run_eval.sbatch CHECKPOINT_LIST TOKENIZER_DIR OUT_DIR DATA_DIR [DATA_DIR ...]
# Environment: RULER_ROOT (from setup_ruler.sh), EVAL_PYTHON (Python with torch + torchtitan),
#              REPO (this checkout; default: the submit directory).
#
# The #SBATCH lines below are ARC defaults. Change account, partition, QOS and GPUs for your cluster.
#SBATCH --job-name=ruler-eval
#SBATCH --account=jason_optai
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=ruler-eval-%j.out
set -euo pipefail
: "${RULER_ROOT:?Set RULER_ROOT (see setup_ruler.sh)}"
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
EVAL_PYTHON="${EVAL_PYTHON:-python}"
RULER_DIR="$RULER_ROOT/RULER"
DATA_VENV="$RULER_ROOT/venv-data"
LIST="${1:?checkpoint list}"; TOKENIZER="${2:?tokenizer folder}"; OUT="${3:?output folder}"; shift 3
[[ $# -ge 1 ]] || { echo "Pass at least one data folder" >&2; exit 2; }
DATA_DIRS=("$@")
[[ -f "$REPO/scripts/ruler/ruler_eval.py" ]] || { echo "Set REPO to the repository checkout" >&2; exit 2; }

export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/ruler-inductor-${SLURM_JOB_ID:-local}"
mkdir -p "$OUT/logs"
cd "$REPO"
NGPU="$(nvidia-smi -L | wc -l)"
echo "GPUs: $NGPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pids=()
for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES="$i" "$EVAL_PYTHON" scripts/ruler/ruler_eval.py \
        --checkpoint_list "$LIST" --tokenizer "$TOKENIZER" --data_dirs "${DATA_DIRS[@]}" \
        --ruler_dir "$RULER_DIR" --out_dir "$OUT" --shard "$i" --num_shards "$NGPU" \
        > "$OUT/logs/shard$i.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
grep -h "^\[done\]" "$OUT"/logs/shard*.log || true

# Cross-check: RULER's own evaluate.py on every RULER-format folder that has no result yet.
for d in "$OUT"/checkpoints/*/seq*/ruler_format/; do
    compgen -G "$d/summary*.csv" > /dev/null && continue
    (cd "$RULER_DIR/scripts/eval" && NLTK_DATA="$RULER_ROOT/nltk_data" \
        PYTHONPATH="$REPO/scripts/ruler/nemo_shim" "$DATA_VENV/bin/python" evaluate.py \
        --data_dir "$d" --benchmark synthetic > "$d/evaluate.log" 2>&1) || echo "evaluate.py failed in $d"
done
"$EVAL_PYTHON" scripts/ruler/summarize.py "$OUT" --checkpoint_list "$LIST"
exit $status
