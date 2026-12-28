#!/usr/bin/env bash
#SBATCH --job-name=smollm3-cpt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=3-00:00:00
#SBATCH --partition=h100,a100
#SBATCH --constraint=h100_sxm|a100_80
#SBATCH --output=midtrain-%j.log
set -euo pipefail
source scripts/Mid-training/cluster/environment.sh
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export MASTER_PORT=$((20000+SLURM_JOB_ID%20000))
exec srun --kill-on-bad-exit=1 --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" \
    --ntasks-per-node=1 bash "$MID/cluster/train_node.sh" "$@"
