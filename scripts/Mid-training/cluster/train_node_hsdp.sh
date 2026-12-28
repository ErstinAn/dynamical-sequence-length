#!/usr/bin/env bash
# Per-node launcher for 1-node (8-GPU FSDP) or 2-node (16-GPU HSDP) training.
# Reads dp_replicate, dp_shard, context_parallel_degree, and per-stage micro_bs directly from YAML.
set -euo pipefail
config=$1
output=$2
shift 2
GPUS_PER_NODE="${GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-8}}"
exec "$PYTHON" -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" \
    --node-rank="$SLURM_NODEID" \
    --nproc-per-node="$GPUS_PER_NODE" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
    "$MID/train_midtrain.py" --config "$config" --output "$output" "$@"
