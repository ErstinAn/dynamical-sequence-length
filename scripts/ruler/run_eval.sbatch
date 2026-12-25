#!/usr/bin/env bash
# Slurm wrapper for run_eval.sh on ARC (Virginia Tech). On another cluster, change the #SBATCH lines
# or write a wrapper for that scheduler: it only needs to call run_eval.sh.
#
# Usage: sbatch scripts/ruler/run_eval.sbatch CHECKPOINT_LIST TOKENIZER_DIR OUT_DIR DATA_DIR [DATA_DIR ...]
#   Several jobs on one list: sbatch --array=0-3 ... (each array task takes its share).
# Environment: RULER_ROOT, EVAL_PYTHON (see run_eval.sh), REPO (default: the submit directory).
#SBATCH --job-name=ruler-eval
#SBATCH --account=jason_optai-paid
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=ruler-eval-%j.out
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
export NODE_RANK="${SLURM_ARRAY_TASK_ID:-0}"
export NUM_NODES="${SLURM_ARRAY_TASK_COUNT:-1}"
exec bash "$REPO/scripts/ruler/run_eval.sh" "$@"
