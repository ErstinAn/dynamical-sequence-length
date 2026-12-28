#!/usr/bin/env bash
#SBATCH --job-name=smollm3-cpt-hsdp16
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=3-00:00:00
#SBATCH --output=midtrain-hsdp16-%j.log
# 2-node x 8-GPU HSDP (dp_replicate=2, dp_shard=8, CP=1) formal training launcher.
# Override --partition / --account / --qos / --constraint at submission time for your target cluster.
# Example:
#   sbatch --account=<acct> --partition=<part> scripts/Mid-training/cluster/train_multi_hsdp16.sbatch \
#     scripts/Mid-training/configs/track2_fixed_tps.yaml /shared/runs/t2_fixed_tps
set -euo pipefail
source scripts/Mid-training/cluster/environment.sh
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
exec srun --kill-on-bad-exit=1 --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" \
    --ntasks-per-node=1 bash "$MID/cluster/train_node_hsdp.sh" "$@"
