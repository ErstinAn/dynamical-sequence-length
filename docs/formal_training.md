# Prepare a run and restore a checkpoint

Complete [setup and smoke](codebase_kick_off/getting_started.md) for the target model,
data and hardware first. Work from the checkout root with the same exported storage paths.
Keep private experiment YAML under `local/`.

## Model and data

Copy [configs/smoke.yaml](../configs/smoke.yaml). The following fields bind the assets
prepared by `scripts/prepare_data.py` to the training configuration.

| YAML field | Meaning |
|---|---|
| `model.id`, `model.revision` | HF repository and commit for config, tokenizer and optional weights |
| `model.initialization` | `pretrained` loads model weights once with a new optimizer. `random` uses the architecture and paired tokenizer with TorchTitan initialization |
| `model.attention` | `varlen` or `flex`, both with document isolation |
| `dataset.id`, `dataset.revision`, `dataset.subset` | HF dataset, commit and optional subset |
| `dataset.train_split`, `dataset.validation_split` | Separate splits for training and validation |
| `dataset.text_column` | String field with one document per row |
| `dataset.max_documents` | Optional cap per split for a short smoke. Remove the smoke cap for full data |
| `validation.length`, `validation.windows` | Size and count of frozen validation windows |
| `validation.seed` | Optional seed to sample packed windows without replacement. Omit for the stream prefix |
| `paths.bundle` | New, shared directory for one asset specification |
| `paths.dump_root` | Shared run storage |

For local JSONL replace the complete dataset section with the following mapping.

```yaml
dataset:
  files:
    train: /shared/data/train.jsonl
    validation: /shared/data/validation.jsonl
  text_column: text
```

Prepare a new bundle after changing a model, tokenizer, dataset or validation split.
The snapshot keeps its content fingerprints and the normalized experiment settings.
Reuse the same prepared data for schedule comparisons. The reader traverses the finite
training split in source order. The example cap is too small for a formal run.
Leave room for document boundaries and incomplete microbatches on each data-parallel rank.

## Budget and schedule

Set `torchtitan_config: portable`, `fixed.smoke_test: false`, a unique name and
the intended W&B project. Set a learning rate and schedule, step count, and batch sizes.
Use the [schedule archive](sl_schedule_docs/) as reference material for the schedule
math. The archived model and validation experiments require their original assets.

- In token mode one update costs global batch times training length. Set `token_budget`.
- In FLOPs mode remove `token_budget` and set `progress_mode: flops`, `flops_budget`,
  `flops_c1` and `flops_c2` for this architecture. Each step costs
  `batch * (flops_c1 * length + flops_c2 * length**2)`.
- Set `training.steps` to the first complete step reaching the budget. The plan must
  give ten distinct checkpoint steps at 10% through 100%. Keep the full states.
- Set `training.seq_len` to cover all training and validation lengths within the
  model context. Use lengths divisible by eight. Match the initial global batch and
  local batch to the first step of the two corresponding schedules.
- Check both sides of each boundary. At every step the accumulation count must equal
  `global_batch / (num_gpus * microbatch)` and be a positive integer. For a boundary
  at step b, step b+1 uses the new value. Compare the dry-run plan with the chosen
  schedule before submitting.
- Set `validator.freq` for step-based validation or `validator.token_intervals` for
  equal budget intervals. Every validation covers the same frozen windows.

## Validation lengths

The portable trainer defaults to `validator.length_mode: both` under `fixed`.
Set it to `fixed` to skip the extra evaluation. Changing this setting does not require
preparing new data. Choose the mode before launching a run.

| W&B metric | Context length |
|---|---|
| `validation_metrics/loss_fixed` | The prepared `validation.length`. The original `validation_metrics/loss` is an alias for this value. |
| `validation_metrics/loss_aligned` | The last completed update's training length. A baseline at step zero uses the first update's length. |

Both measure summed negative log likelihood divided by the same number of valid
targets. Each pass uses the same labels, including masked boundaries and lookahead
targets. Equal lengths share one pass. Compare schedules using `loss_fixed` at the
same progress point. A change in `loss_aligned` can reflect a context length change.

Shorter lengths split each frozen window separately. The last piece is padded and
its padding labels are ignored. Longer lengths group the frozen tokens in order.
Attention continues across an original window edge only for adjacent samples from
the same document. Gaps in a sampled population always reset context. Positions
restart at every document and each new window.

Under `validation_metrics/`, check `seq_len_fixed`, `seq_len_aligned`, `num_sequences`,
`num_sequences_aligned`, `evaluated_tokens` and `evaluated_tokens_aligned`.
The two token counts must match. The evaluation batch size applies to both lengths,
so size it for the longest window. Budget-based validation also saves both losses
in the run's `validation/point-*.json` files.

## Launch and resume

Use the site arguments from the [submission guide](codebase_kick_off/getting_started.md#submit-and-verify-the-allocation).
Choose walltime, memory and GPU count for the actual run. Change the one-GPU template
settings where needed. The launcher runs one local worker per visible requested GPU.

```bash
CONFIG=local/experiment.yaml
python scripts/prepare_data.py "$CONFIG"
python scripts/train.py "$CONFIG" --dry-run
sbatch "${site[@]}" cluster/run.sbatch scripts/train.py "$CONFIG"
```

Use `--index N` to select a YAML sweep point. Each run saves its resolved
`experiment.yaml`, command, plan and checkpoint directories in
`<dump_root>/<name>/<run_id>/`. To resume an interrupted run from its last
complete distributed checkpoint, keep the source, bundle, run directory,
configuration and worker count unchanged.

```bash
python scripts/train.py --resume-dir "$RUN_DIR" --dry-run
sbatch "${site[@]}" cluster/run.sbatch scripts/train.py --resume-dir "$RUN_DIR"
```

Resume restores optimizer, data cursor, progress and scheduler state. The original
HF weights are only used for the initial start. Keep the old checkout for runs made
before the portable branch. [RULER](../scripts/ruler/README.md) accepts Hugging Face
models and SmolLM3 distributed checkpoints from `scripts/Mid-training/` with
`progress_milestone.json`. It cannot read the distributed checkpoints from
`scripts/train.py` directly.

## Gradient measurements

`grad_var` and `seq_grad` are separate fixed-length builders, available through
`torchtitan_config`. Use their own settings under `fixed` and omit the dynamic
schedulers, milestone budget and smoke flags. They share the model and validation
assets with the main entry. Both use FlexAttention. X sampling requires individual
documents long enough for the requested windows. Sequence probes use packed training
with a constant learning rate. Check the [X configuration](../torchtitan_dynamic_seq_len/grad_var/monitor.py)
and [sequence-gradient configuration](../torchtitan_dynamic_seq_len/seq_grad/monitor.py).
The dynamic smoke and its resume command apply only to the portable training entry.
