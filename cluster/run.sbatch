#!/usr/bin/env bash
#SBATCH --job-name=dynamic-seq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:20:00
#SBATCH --output=dynamic-seq-%j.log

# Pass account, partition, QoS and any resource overrides at submission.
set -euo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:?Run with sbatch}}"
PYTHON="${DYNAMIC_SEQ_LEN_PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/inductor-$SLURM_JOB_ID"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton-$SLURM_JOB_ID"
: "${DYNAMIC_SEQ_LEN_ASSETS:?Set the absolute path to prepared assets}"
: "${DYNAMIC_SEQ_LEN_OUTPUT:?Set a shared output directory}"
mkdir -p "$DYNAMIC_SEQ_LEN_OUTPUT"
export WANDB_DIR="${WANDB_DIR:-$DYNAMIC_SEQ_LEN_OUTPUT}"
if (( $# == 0 )); then
    set -- scripts/gpu_smoke.py --config configs/smoke.yaml --output "$DYNAMIC_SEQ_LEN_OUTPUT/smoke-$SLURM_JOB_ID"
fi
exec "$PYTHON" "$@"
