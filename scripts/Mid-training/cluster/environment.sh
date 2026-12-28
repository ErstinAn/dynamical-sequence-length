#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MID="$PWD/scripts/Mid-training"
export PYTHON="${MIDTRAIN_PYTHON:-/scratch/jhu/sma76/ext-kang/mid_training_env/bin/python}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCHINDUCTOR_COMPILE_THREADS=2
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/midtrain-$SLURM_JOB_ID/inductor"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/midtrain-$SLURM_JOB_ID/triton"
export WANDB_SILENT=true
