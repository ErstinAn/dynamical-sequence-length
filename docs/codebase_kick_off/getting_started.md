# Set up a server and run a smoke experiment

Use one GPU for the example. The [Slurm template](../../cluster/run.sbatch) starts one Python
driver on one host. The driver starts one worker per GPU. A shared directory must be writable
from the machines preparing data, training and evaluating. Keep it outside this checkout.

## Prepare the environment

```bash
git clone --single-branch --depth 1 --branch portable https://github.com/ErstinAn/dynamical-sequence-length.git
cd dynamical-sequence-length
export RUN_STORAGE=/absolute/shared/path
export DYNAMIC_SEQ_LEN_ASSETS="$RUN_STORAGE/assets"
export DYNAMIC_SEQ_LEN_OUTPUT="$RUN_STORAGE/runs"
export HF_HOME="$RUN_STORAGE/hf"
mkdir -p "$DYNAMIC_SEQ_LEN_ASSETS" "$DYNAMIC_SEQ_LEN_OUTPUT" "$HF_HOME"
```

Follow [the environment guide](../environment_bootstrap.md) for Python 3.12 and the
pinned TorchTitan runtime. With a fresh compatible Python environment the installation is:

```bash
python -m pip install -r requirements-portable.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
export DYNAMIC_SEQ_LEN_PYTHON="$(command -v python)"
```

Use absolute paths. The job needs the same environment and exported paths.
Allow space for the Hub cache, the prepared snapshot, two training runs with four full
checkpoints each, and the evaluation outputs. Scale storage with the model before submitting.

## Verify W&B access

Set the entity and project in [smoke.yaml](../../configs/smoke.yaml) to a project
you can write to. Use a private W&B login or the server's secret store for
`WANDB_API_KEY`. Keep key values out of YAML, job scripts and logs. The training
entry requires online W&B. Run the check on the submission and compute hosts.

```bash
python scripts/check_wandb_access.py dynamic_seq_length debug
```

## Prepare model and data

```bash
python scripts/prepare_data.py configs/smoke.yaml
python scripts/train.py configs/smoke.yaml --dry-run
```

Run the first command where Hugging Face is accessible. The example pins both
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and
[WikiText](https://huggingface.co/datasets/Salesforce/wikitext) to commits.
A different model automatically selects its own tokenizer. The paired snapshot must
include config.json, tokenizer.json and tokenizer_config.json. If no BOS is available,
the document delimiter uses the model's EOS. Keep the same delimiter at evaluation.

The preparation script reads nonempty documents, tokenizes without automatic special
tokens, writes uint32 token files and document indices, then freezes validation windows.
It publishes a complete directory atomically. Rerunning checks the existing cache.
Choose a new bundle path for a different specification or changed local data. Use
a pinned Hub revision for reproducibility. For gated models, obtain access first and
authenticate privately before preparation.

The default dry run plans 8 steps and 7,680 nominal tokens. It changes the length every
two steps from 64 to 128, 256 and 512. The global batch is four. At every step the
smoke compares eight fixed windows of length 256 with the same targets at the
training length. Both losses must agree at steps 5 and 6. The
[validation guide](../formal_training.md#validation-lengths) describes both metrics.

## Submit and verify the allocation

Select an account, GPU partition, QoS and GPU count on the target site. Adjust CPU,
memory and walltime to the workload. Read the [ARC job options](https://www.docs.arc.vt.edu/usage/job_scheduling/02_slurm_options.html)
if using VT ARC. For example, on [Falcon](https://www.docs.arc.vt.edu/resources/compute/02falcon.html)
verify the allocation and queue before using the A30 settings below. Other sites must
supply their own resource arguments. Submit from the repository root in Bash.

```bash
site=(--account=jason_optai-paid --partition=a30_normal_q --qos=fal_a30_normal_base)
bash -n cluster/run.sbatch
sbatch "${site[@]}" --test-only cluster/run.sbatch
sbatch "${site[@]}" cluster/run.sbatch
```

On an allocated GPU machine without Slurm the same smoke driver runs directly:

```bash
python scripts/gpu_smoke.py --config configs/smoke.yaml --output "$DYNAMIC_SEQ_LEN_OUTPUT/my-smoke"
```

The example uses the configured local batch. Add `--probe` to measure microbatches
for the four lengths before starting a smoke. Use a fresh output directory for each attempt.
For multiple GPUs adjust both `--gpus-per-node` and YAML `num_gpus`. The global batch
must be divisible by the GPU count times the microbatch at every step.

## Accept the result

After completion, set ATTEMPT to the output directory. For the default Slurm job
this is `$DYNAMIC_SEQ_LEN_OUTPUT/smoke-<job_id>`.

```bash
python scripts/check_smoke_wandb.py --acceptance "$ATTEMPT/acceptance.json" \
  --output "$ATTEMPT/wandb_verification.json" --entity dynamic_seq_length --project debug
```

Check that both runs saved full checkpoints at steps 2, 4, 6 and 8. The recovered run
stops after step 4 and resumes in a fresh process. Require exact state equality in
`checkpoint_comparison.json` and a passed W&B report. Retry the W&B read if history
is still syncing. See [formal training](../formal_training.md) for longer runs.
[RULER](../../scripts/ruler/README.md) supports Hugging Face models and SmolLM3
checkpoints from `scripts/Mid-training/`. The distributed checkpoints from this
`scripts/train.py` smoke test are incompatible with the evaluator.
