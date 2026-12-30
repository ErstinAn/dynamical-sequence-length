#!/usr/bin/env bash
#SBATCH --job-name=ruler-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=h100,a100
#SBATCH --constraint=h100_sxm|h100_nvl|a100_sxm|a100_80
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --output=ruler-eval-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
if [[ -n ${SLURM_GPUS_ON_NODE:-} && -z ${NUM_GPUS:-} ]]; then
    export NUM_GPUS="$SLURM_GPUS_ON_NODE"
fi
here=$PWD/scripts/ruler
if [[ ${1:-} != --verify_smollm3 ]]; then
    exec bash "$here/run_eval.sh" "$@"
fi
run=${2:?Specify the run directory}
source_data=${3:?Specify the Hub commit or local dataset folder}
scratch=/scratch/jhu/sma76/ext-kang
export RULER_ROOT="$scratch/ruler_work" HF_HOME="$scratch/cache/hf" HF_HUB_OFFLINE=1
export EVAL_PYTHON="$RULER_ROOT/venv-eval/bin/python"
export RULER_LOG_DIR="$run/logs/gpu-$SLURM_JOB_ID"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/ruler-$SLURM_JOB_ID/triton"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/ruler-$SLURM_JOB_ID/inductor"
base="$scratch/mid_training_assets/smollm3_stage3_4720000"
tiny="$scratch/mid_training_runs/20261226_h100_verify/smoke_r2/agreement/dp4-cp1-rep4/step-1"
dcp="$RULER_ROOT/tmp_dcp_3b_smoke/step-0"
if [[ -d "$source_data" ]]; then
    source_args=(--data_dirs "$source_data")
else
    source_args=(--dataset_revision "$source_data")
fi
echo "Dataset source ${source_args[*]}"
data=("${source_args[@]}" --strict_tokenizer)
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$EVAL_PYTHON" "$here/benchmark.py" "${source_args[@]}"
"$EVAL_PYTHON" "$here/verify_dcp.py" --tiny "$tiny" --base_config "$base" --dcp "$dcp"
"$EVAL_PYTHON" "$here/ruler_eval.py" --ckpt_path "$dcp" --base_config "$base" \
    --tokenizer HuggingFaceTB/SmolLM3-3B-Base "${data[@]}" --out_dir "$run/dcp_smoke" \
    --tasks niah_single_1 --seq_lengths 8192 --limit 2 --batch_size 2
"$EVAL_PYTHON" "$here/summarize.py" "$run/dcp_smoke"
export RULER_OFFICIAL=1 RULER_FULL=1
bash "$here/run_eval.sh" --ckpt_path HuggingFaceTB/SmolLM3-3B-Base "${data[@]}" \
    --seq_lengths 8192 16384 32768 65536 --out_dir "$run/evaluation"
"$EVAL_PYTHON" "$here/plot_ruler.py" --mode verification --input "$run/evaluation/summary.csv" \
    --out "$run/figures/smollm3_ruler_verification"
