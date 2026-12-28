#!/usr/bin/env bash
set -euo pipefail
case "$SLURM_NNODES" in
    1) cp=1 ;;
    2) cp=2 ;;
    4) cp=4 ;;
    *) echo "Expected one, two or four nodes" >&2; exit 2 ;;
esac
config=$1
output=$2
shift 2
exec "$PYTHON" -m torch.distributed.run --nnodes="$SLURM_NNODES" --node-rank="$SLURM_NODEID" \
    --nproc-per-node=4 --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    "$MID/train_midtrain.py" --config "$config" --output "$output" --cp "$cp" --shard 4 "$@"
