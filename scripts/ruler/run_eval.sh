#!/usr/bin/env bash
# Launch one worker per visible GPU (supports any GPU count: 1, 2, 4, 8, or multi-node 16+).
# For multi-node / Slurm job arrays, set NODE_RANK (0..NUM_NODES-1) and NUM_NODES (same GPU count
# per node); SLURM_ARRAY_TASK_ID and SLURM_ARRAY_TASK_COUNT are detected automatically.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${EVAL_PYTHON:-python}
out=
args=()
for ((i=1;i<=$#;i++)); do
    if [[ ${!i} == --out_dir ]]; then
        ((i+=1))
        out=${!i}
    fi
done
[[ -n "$out" ]] || { echo "Specify --out_dir PATH" >&2; exit 2; }
if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    if [[ -z $CUDA_VISIBLE_DEVICES || $CUDA_VISIBLE_DEVICES == *, || $CUDA_VISIBLE_DEVICES =~ [[:space:]] ]]; then
        echo "CUDA_VISIBLE_DEVICES is empty or contains an invalid device entry" >&2
        exit 2
    fi
    IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
else
    mapfile -t devices < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
declare -A seen=()
for device in "${devices[@]}"; do
    if [[ ! $device =~ ^(0|[1-9][0-9]*|GPU-[a-fA-F0-9-]+|MIG-(GPU-)?[a-fA-F0-9-]+(/[0-9]+/[0-9]+)?)$ ]]; then
        echo "Invalid or disabled CUDA_VISIBLE_DEVICES entry '$device'" >&2
        exit 2
    fi
    if [[ -n ${seen[${device,,}]+x} ]]; then
        echo "Duplicate device in CUDA_VISIBLE_DEVICES '$device'" >&2
        exit 2
    fi
    seen[${device,,}]=1
done
n=${NUM_GPUS:-${#devices[@]}}
[[ $n =~ ^[1-9][0-9]*$ ]] && ((n<=${#devices[@]})) || { echo "Invalid GPU count: NUM_GPUS=$n, visible=${#devices[@]}" >&2; exit 2; }
node_rank=${NODE_RANK:-${SLURM_ARRAY_TASK_ID:-0}}
num_nodes=${NUM_NODES:-${SLURM_ARRAY_TASK_COUNT:-1}}
((num_nodes>=1 && node_rank>=0 && node_rank<num_nodes)) || {
    echo "Invalid node rank/count: NODE_RANK=$node_rank, NUM_NODES=$num_nodes" >&2; exit 2; }
total_shards=$((num_nodes * n))
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
logs=${RULER_LOG_DIR:-$out/logs}
mkdir -p "$logs" "$out"
pids=()
shards=()
for ((i=0;i<n;i++)); do
    shard=$((node_rank * n + i))
    shards+=("$shard")
    CUDA_VISIBLE_DEVICES=${devices[i]} "$py" "$here/ruler_eval.py" "$@" --shard "$shard" --num_shards "$total_shards" \
        > "$logs/shard$shard.log" 2>&1 &
    pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then
    for s in "${shards[@]}"; do
        [[ -f "$logs/shard$s.log" ]] && tail -n 20 "$logs/shard$s.log" >&2
    done
    exit 1
fi
if [[ ${RULER_FULL:-0} == 1 ]]; then args+=(--require_full); fi
if ((num_nodes > 1)); then
    echo "Node $node_rank/$num_nodes finished shards (${shards[*]} of $total_shards)."
    printf 'After all nodes finish, run'
    printf ' %q' "$py" "$here/summarize.py" "$out" "${args[@]}"
    printf '\n'
    exit 0
fi
if [[ ${RULER_OFFICIAL:-0} == 1 ]]; then
    : "${RULER_ROOT:?Set RULER_ROOT for NVIDIA cross-check}"
    for folder in "$out"/checkpoints/*/seq*/ruler_format; do
        NLTK_DATA="$RULER_ROOT/nltk_data" PYTHONPATH="$here/nemo_shim" \
            "$RULER_ROOT/venv-data/bin/python" "$RULER_ROOT/RULER/scripts/eval/evaluate.py" \
            --data_dir "$folder" --benchmark synthetic
    done
    args+=(--official)
fi
exec "$py" "$here/summarize.py" "$out" "${args[@]}"
