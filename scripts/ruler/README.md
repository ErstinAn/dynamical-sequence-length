# RULER evaluation of TorchTitan checkpoints

This pipeline evaluates DCP checkpoints from `scripts/train.py` runs on three RULER tasks:
`niah_multikey_2`, `niah_multivalue`, and `vt`.
It uses NVIDIA RULER's own data generator, templates and metric.
It runs greedy decoding with a KV cache on all GPUs of one machine, or of several jobs.
The evaluation script `run_eval.sh` does not depend on a job scheduler.
It writes per-sample results, a summary table for curves, and a final-checkpoint table.

## Evaluate the portable smoke

Set `ATTEMPT` to the completed smoke directory and `DYNAMIC_SEQ_LEN_ASSETS` to
the prepared asset root. The installation and data steps need network access
on first use. Run the last command on an allocated GPU.

```bash
export RULER_ROOT="$RUN_STORAGE/ruler"
export EVAL_PYTHON="$(command -v python)"
TOK="$DYNAMIC_SEQ_LEN_ASSETS/smollm2-wikitext/model"
scripts/ruler/setup_ruler.sh
"$EVAL_PYTHON" scripts/ruler/find_checkpoints.py "$ATTEMPT/runs/smoke-recovered" \
    --expect 4 --final_only --out "$ATTEMPT/final.txt"
scripts/ruler/prepare_data.sh --tokenizer "$TOK" --checkpoint_list "$ATTEMPT/final.txt" \
    --max_seq_length 1024 --num_samples 2 --out "$ATTEMPT/data1024"
scripts/ruler/run_eval.sh "$ATTEMPT/final.txt" "$TOK" "$ATTEMPT/ruler" "$ATTEMPT/data1024"
```

This small example exercises loading, decoding and scoring. Use substantially more than
two samples per task for model comparisons. To use Slurm, adapt the resource requests
in [run_eval.sbatch](run_eval.sbatch) and pass the same arguments as run_eval.sh.
Ensure the requested evaluation length fits the model context.

For portable runs the evaluator builds the native model from the architecture
stored in experiment.yaml. It checks the recorded tokenizer fingerprint against
the evaluation directory and checks the DCP embedding shape. The training corpus,
original HF weights and original absolute paths are unnecessary for this step.
Keep the complete `checkpoint/step-N/` directory (including `.metadata`), run metadata
and paired tokenizer files including tokenizer_source.json. Older checkpoints use
the legacy builder lookup described below and need the corresponding model code.
The charts under docs/ are historical examples with their own run naming convention.

## Larger evaluations

```bash
cd <repo checkout>
export RULER_ROOT=/persistent/ruler_work          # RULER, its venv, data and results go here
export EVAL_PYTHON=/path/to/env/bin/python         # the training environment (torch + torchtitan)
TOK="$DYNAMIC_SEQ_LEN_ASSETS/smollm2-wikitext/model"  # paired snapshot for the example

# 0. One-time setup: RULER at a pinned commit, a small venv, NLTK punkt, essay haystack.
scripts/ruler/setup_ruler.sh

# 1. Find checkpoints. Prints each run with its steps and final token count.
#    Exit code 1 if a run does not have exactly --expect checkpoints.
$EVAL_PYTHON scripts/ruler/find_checkpoints.py /path/to/runs_root --out $RULER_ROOT/checkpoints.txt --expect 10

# 2. Make data, one folder per length. Each call first checks that every listed checkpoint
#    was trained with $TOK (stop on a mismatch). If a run recorded a tokenizer path from another
#    machine, map the prefix: export RULER_TOKENIZER_PATH_MAP="/old/prefix=/new/prefix[;...]".
for L in 4096 8192; do
  scripts/ruler/prepare_data.sh --tokenizer $TOK --checkpoint_list $RULER_ROOT/checkpoints.txt \
      --max_seq_length $L --num_samples 200
done

# 3. Evaluate. Uses every visible GPU. Run it directly on a GPU machine, or from a job script.
#    Rerun the same command to continue after a time limit; finished checkpoints are skipped.
scripts/ruler/run_eval.sh $RULER_ROOT/checkpoints.txt $TOK $RULER_ROOT/results/experiment \
    $RULER_ROOT/data/seq4096_n200_seed42 $RULER_ROOT/data/seq8192_n200_seed42
#    Several jobs on one list: give each job NODE_RANK=0..N-1 and NUM_NODES=N (same GPU count).
#    Slurm example (ARC settings; change the #SBATCH lines):
#    sbatch --array=0-3 --gres=gpu:2 scripts/ruler/run_eval.sbatch <same arguments as run_eval.sh>

# 4. (Runs at the end of each step-3 job; run again by hand when all jobs are done.)
$EVAL_PYTHON scripts/ruler/summarize.py $RULER_ROOT/results/experiment --checkpoint_list $RULER_ROOT/checkpoints.txt
```

## Outputs (`$RULER_ROOT/results/experiment/`)

| File | Content |
|---|---|
| `summary.csv` | One row per checkpoint × length × task: run, step, `nominal_tokens_seen`, `ntokens_seen`, `is_final`, score, RULER `evaluate.py` score, sample counts, errors, empty outputs, outputs that used the full budget without EOS, time, status. Use it for curves. |
| `final_table.csv`, `final_table.md` | One row per run: the last evaluated checkpoint, score per task and length, and the mean per length. |
| `report.md` | Settings, completeness, missing checkpoints, errors, cross-check, KV check values, two examples per task and length. |
| `errors.jsonl` | All errors with tracebacks. |
| `checkpoints/<tag>/` | Per checkpoint: `info.json` (tokenizer check, model builder, train state, KV check), `seq<L>/<task>.jsonl` (per-sample input tokens, references, output, EOS flag), `seq<L>/ruler_format/` (RULER prediction files and RULER `summary.csv`), `DONE`. |
| `logs/shard<i>.log` | Log of the process on GPU i. |

`<tag>` is `<run name>__<first 8 characters of run id>__step-N`.

## Settings

| Item | Value |
|---|---|
| RULER | `https://github.com/NVIDIA/RULER`, commit `db43f92ff634bbce1c33d1fb15858aec4bba509a` |
| Tasks | `niah_multikey_2`, `niah_multivalue`, `vt` with the settings in RULER `scripts/synthetic.yaml` |
| Data | `--num_samples` per task (200 by default), `random_seed 42`, template `base`, tokenizer from `--tokenizer` |
| Length budget | BOS + prompt + output budget ≤ `max_seq_length`. RULER counts without BOS, so it gets `max_seq_length - 1`. |
| Output budget | RULER `tokens_to_generate`: niah 128, vt 30 |
| Prompt | BOS + `input` + `answer_prefix`, as in RULER's HF path |
| Decoding | greedy (argmax, which is RULER's default `TEMPERATURE=0.0`); stops at EOS or at the output budget |
| Precision | fp32 weights, bf16 autocast |
| Score | RULER `string_match_all` from the RULER checkout. RULER `eval/evaluate.py` runs again as a cross-check. |

## Checks

| When | Check | On failure |
|---|---|---|
| `prepare_data.sh` | Each checkpoint's training tokenizer equals `--tokenizer`. Identity: SHA-256 of `tokenizer.json`, vocabulary size, BOS, EOS. For legacy checkpoints the training tokenizer path comes from the run's `experiment.yaml`, else `command.txt`, else the run's W&B `config.yaml`, else the default of its config builder (reported as weak). A relative path is read from the repository root; `RULER_TOKENIZER_PATH_MAP` replaces path prefixes. Embedding rows ≥ vocabulary size. | Stop on a mismatch or an unverified run. A checkpoint folder that does not exist, or a model config that does not build, gives only a warning (evaluation records it as `load_failed`). `--allow_unverified_tokenizer` accepts runs whose tokenizer path is not on this machine. |
| `prepare_data.sh` | Data reuse needs the same tokenizer fingerprint and settings (`tokenizer_fingerprint.json`, `data_meta.json`). | Stop. |
| `prepare_data.sh`, `ruler_eval.py` | Data: N rows per task, fields present, unique ids, BOS + prompt + budget ≤ length. | Stop. |
| `ruler_eval.py`, each checkpoint | Tokenizer check again. KV cache check: a batch of two prompts of different length, 8 cached steps, compared with the model's own forward pass. The limit is 1.0 on the largest absolute logit difference and on the choice gap (best full-forward logit minus the full-forward logit of the cached choice; 0 when the choices agree or tie). | Skip the checkpoint, record the reason, go on. |
| `summarize.py` | Listed checkpoints without `DONE`; score differences from RULER `evaluate.py`. | Reported in `report.md`. |

## How the model is built and run

- **Legacy model build:** the model comes from the run's own config builder (`--module`/`--config` in `command.txt`, or `torchtitan_config` in `experiment.yaml`). The weights load from the DCP checkpoint; optimizer state is not loaded. If the run changed model fields on the command line, the build stops with an error.
- **KV cache:** `kv_cache.py` replaces each attention layer's `inner_attention` in memory. It does not change any model code. Prefill runs one sample at a time. Decoding runs `--batch_size` samples together (16 by default).
- **Supported models:** this works for decoders whose attention is TorchTitan `GQAttention`: Llama 3 dense, and Qwen3 MoE (with qk_norm). The KV check and batch-vs-single decoding were tested on TorchTitan's Qwen3 `debugmodel_moe` with the varlen and flex backends. The model is built from the run's own config builder, so the checkout must contain that builder (for example `qwen3_moe_1b`). Other attention types stop with a clear error.
- **bf16 near-ties:** greedy outputs can change at near-ties when the attention kernel changes. Compare scores only between results of the same pipeline version.

## Time (measured on one A100 80GB, 200 samples per task, batch size 16)

| Model | 8192 (3 tasks) | 16384 (3 tasks) | One checkpoint, both lengths |
|---|---|---|---|
| 1B dense (`llama3_1b`), step 8 (every output uses the full budget: the worst case) | 185 s | 362 s | about 9.5 min |
| 100M (`llama3_100m`) | 56 s | 93 s | about 2.5 min |

The time for one 1B checkpoint is about 10 min per GPU, which includes the load and the KV check. For example, 5 runs × 10 checkpoints is about 8 GPU-hours. With 4 GPUs, that is about 2 hours. `run_eval.sbatch` asks for 2 h, so set the job time from this estimate.

## Files

| File | Purpose |
|---|---|
| `setup_ruler.sh` | One-time setup in `$RULER_ROOT` |
| `find_checkpoints.py` | Checkpoint discovery and per-run count check |
| `prepare_data.sh` | Tokenizer check, RULER data generation, data check |
| `check_inputs.py` | Tokenizer, model-config and data checks without a GPU |
| `ruler_eval.py` | Evaluation of a checkpoint list (one shard per GPU) |
| `kv_cache.py` | KV cache, batched greedy decoding, KV check |
| `common.py` | RULER configs, tokenizer identity, run metadata |
| `summarize.py` | Tables and report |
| `run_eval.sh` | Evaluation on one machine, any scheduler: one shard per GPU, RULER `evaluate.py`, `summarize.py` |
| `run_eval.sbatch` | Slurm wrapper for `run_eval.sh` (ARC settings; job arrays split the list) |
| `nemo_shim/` | Two JSONL helpers that RULER `evaluate.py` imports from NeMo |
