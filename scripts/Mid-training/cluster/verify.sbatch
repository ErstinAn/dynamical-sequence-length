#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=h100,a100
#SBATCH --constraint=h100_sxm|h100_nvl|a100_sxm|a100_80
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --output=midtrain-%A_%a.log
set -euo pipefail
source scripts/Mid-training/cluster/environment.sh
mode=$1
out=$2
shift 2
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
case "$mode" in
    probe) exec "$PYTHON" "$MID/probe_midtrain.py" --case "$SLURM_ARRAY_TASK_ID" --output "$out" ;;
    probe-all)
        mkdir -p "$out"
        for cid in $(seq 0 19); do
            echo "=== PROBE CASE $cid ==="
            "$PYTHON" "$MID/probe_midtrain.py" --case "$cid" --output "$out"
        done
        echo "=== PROBE PROJECT ==="
        exec "$PYTHON" "$MID/probe_midtrain.py" --project --output "$out"
        ;;
    smoke) exec "$PYTHON" "$MID/run_smoke.py" --output "$out" "$@" ;;
    *) exit 2 ;;
esac
