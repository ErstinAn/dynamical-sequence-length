#!/usr/bin/env bash
# RULER evaluation over a checkpoint list on one machine, for any job scheduler (or none).
# One process per visible GPU; checkpoints are spread round-robin over all GPUs of all jobs.
# A rerun skips finished checkpoints (DONE files), so resubmit the same command after a time limit.
#
# Usage: scripts/ruler/run_eval.sh CHECKPOINT_LIST TOKENIZER_DIR OUT_DIR DATA_DIR [DATA_DIR ...]
# Environment:
#   RULER_ROOT   from setup_ruler.sh (required)
#   EVAL_PYTHON  Python with torch + torchtitan (default: python)
#   NUM_GPUS     GPUs to use (default: from CUDA_VISIBLE_DEVICES, else nvidia-smi -L)
#   NODE_RANK, NUM_NODES   to split one list over several jobs or nodes with the same NUM_GPUS
#                (default 0 and 1). Each job evaluates its share, then writes the summary of
#                what is done so far; the job that finishes last writes the full summary.
#
# A scheduler wrapper only needs to set these variables and call this script
# (see run_eval.sbatch for Slurm).
set -euo pipefail
: "${RULER_ROOT:?Set RULER_ROOT (see setup_ruler.sh)}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
EVAL_PYTHON="${EVAL_PYTHON:-python}"
RULER_DIR="$RULER_ROOT/RULER"
DATA_VENV="$RULER_ROOT/venv-data"
LIST="${1:?checkpoint list}"; TOKENIZER="${2:?tokenizer folder}"; OUT="${3:?output folder}"; shift 3
[[ $# -ge 1 ]] || { echo "Pass at least one data folder" >&2; exit 2; }
DATA_DIRS=("$@")
NODE_RANK="${NODE_RANK:-0}"; NUM_NODES="${NUM_NODES:-1}"

# GPU ids as this process sees them. Each worker gets one of them as its CUDA_VISIBLE_DEVICES.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
    mapfile -t GPUS < <(nvidia-smi -L | sed -n 's/^GPU \([0-9]*\):.*/\1/p')
fi
NGPU="${NUM_GPUS:-${#GPUS[@]}}"
(( NGPU >= 1 && NGPU <= ${#GPUS[@]} )) || { echo "No usable GPUs (found ${#GPUS[@]}, NUM_GPUS=${NUM_GPUS:-})" >&2; exit 2; }

export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${TMPDIR:-/tmp}/ruler-inductor-$USER-$NODE_RANK}"
mkdir -p "$OUT/logs"
cd "$REPO"
echo "Job $NODE_RANK of $NUM_NODES, GPUs: ${GPUS[*]:0:$NGPU}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

pids=()
for ((i = 0; i < NGPU; i++)); do
    shard=$((NODE_RANK * NGPU + i))
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" "$EVAL_PYTHON" scripts/ruler/ruler_eval.py \
        --checkpoint_list "$LIST" --tokenizer "$TOKENIZER" --data_dirs "${DATA_DIRS[@]}" \
        --ruler_dir "$RULER_DIR" --out_dir "$OUT" --shard "$shard" --num_shards $((NUM_NODES * NGPU)) \
        > "$OUT/logs/shard$shard.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
grep -h "^\[done\]" "$OUT"/logs/shard*.log || true

# Cross-check: RULER's own evaluate.py on every finished RULER-format folder without a result.
for d in "$OUT"/checkpoints/*/seq*/ruler_format/; do
    [[ -d "$d" && -f "$d/../../DONE" ]] || continue
    compgen -G "$d/summary*.csv" > /dev/null && continue
    (cd "$RULER_DIR/scripts/eval" && NLTK_DATA="$RULER_ROOT/nltk_data" \
        PYTHONPATH="$REPO/scripts/ruler/nemo_shim" "$DATA_VENV/bin/python" evaluate.py \
        --data_dir "$d" --benchmark synthetic > "$d/evaluate.log" 2>&1) || echo "evaluate.py failed in $d"
done
"$EVAL_PYTHON" scripts/ruler/summarize.py "$OUT" --checkpoint_list "$LIST"
exit $status
