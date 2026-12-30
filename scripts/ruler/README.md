# Multi-length RULER evaluation

> **Collaborator / Agent Quickstart**: For a step-by-step operational playbook (environment setup, smoke test, single-node and multi-node Slurm/manual launch, verification checklist, plotting, and troubleshooting), see [`scripts/ruler/doc/AGENT_EVAL_GUIDE.md`](doc/AGENT_EVAL_GUIDE.md). For the 4k-pretrained SmolLM3 starting-model baseline results, see [`scripts/ruler/doc/README.md`](doc/README.md).

Evaluate a Hugging Face (HF) causal language model or a SmolLM3 Mid-training distributed checkpoint (DCP) on [Erstin/ruler-smollm3-8k-64k-n100](https://huggingface.co/datasets/Erstin/ruler-smollm3-8k-64k-n100). The evaluator reads public Parquet files from the Hub. Evaluation needs only this directory and its Python dependencies. NVIDIA RULER supplies the optional generators and independent scorer. Only the native parity check needs TorchTitan.

The [verified dataset revision](https://huggingface.co/datasets/Erstin/ruler-smollm3-8k-64k-n100/tree/4014223e960ffc67a70877cc7b0ebebda133abed) contains four configurations, `seq8192`, `seq16384`, `seq32768` and `seq65536`. Each `validation` split has 1,300 rows across 13 tasks with 100 examples each. Generation uses the SmolLM3-3B-Base tokenizer, the base template and seed 42. Anonymous downloads match the original task counts and all 52 Secure Hash Algorithm 256 (SHA-256) content digests.

## Evaluate a local model or Hub ID

Run the commands from the project root. Use a separate Python 3.12 environment with a CUDA build of PyTorch that supports the server. Set `HF_HOME` to a cache with room for the model and data. Each visible GPU runs an independent model replica, so a checkpoint and its decoding cache must fit on one GPU. The default assumes bfloat16 support.

```bash
python3.12 -m venv .venv-ruler
source .venv-ruler/bin/activate
python -m pip install -r scripts/ruler/requirements-eval.txt
export HF_HOME="/scratch/$USER/hf"
export MODEL=/path/to/local-hf-directory
export DATASET_REV=4014223e960ffc67a70877cc7b0ebebda133abed
scripts/ruler/run_eval.sh --ckpt_path "$MODEL" \
    --dataset_repo Erstin/ruler-smollm3-8k-64k-n100 \
    --dataset_revision "$DATASET_REV" \
    --seq_lengths 8192 16384 32768 65536 --out_dir results/local
```

Local HF directories contain `config.json`, standard model weights and tokenizer files. Supply `--tokenizer PATH_OR_ID` when the tokenizer lives elsewhere. For a short test, use `--seq_lengths 8192 --tasks niah_single_1 --limit 2` and a separate output directory. The examples below reuse `MODEL` and `DATASET_REV` from the quickstart. Omitting `--dataset_repo` selects the public dataset above.

## Choose the number of GPUs

`run_eval.sh` starts one worker per visible GPU and accepts any positive count up to the number visible, including 1, 2, 4 and 8. Set `CUDA_VISIBLE_DEVICES` to select specific devices or `NUM_GPUS` to use the first N visible devices. Each worker owns whole checkpoint, length and task combinations. One full checkpoint supplies 52 such units. On a single node the launcher runs the summary once after all workers succeed.

The launcher queries `nvidia-smi` only if `CUDA_VISIBLE_DEVICES` is unset. Empty masks, disabled entries, duplicates and empty fields stop the launch. For CPU testing, invoke `ruler_eval.py --device cpu` directly.

Choose one of these two-GPU examples. The Slurm wrapper requests four GPUs per node by default on this cluster. Override that request with `--gpus-per-node`. Leave `NUM_GPUS` unset for Slurm to use the allocation reported by `SLURM_GPUS_ON_NODE`.

```bash
CUDA_VISIBLE_DEVICES=0,1 scripts/ruler/run_eval.sh --ckpt_path "$MODEL" \
    --dataset_revision "$DATASET_REV" --out_dir results/two

sbatch --gpus-per-node=2 scripts/ruler/run_eval.sbatch --ckpt_path "$MODEL" \
    --dataset_revision "$DATASET_REV" --out_dir results/slurm
```

### Use 16 or more GPUs across nodes

Use the same GPU count per node, identical evaluation arguments and the same absolute paths for the checkpoint, cache and shared output directory. Launch once per node with distinct zero-based ranks. For two eight-GPU nodes, run the first command on node 0 and the second on node 1. Set the same environment on both nodes.

```bash
# Node 0
NUM_NODES=2 NODE_RANK=0 NUM_GPUS=8 scripts/ruler/run_eval.sh \
    --ckpt_path "$MODEL" --dataset_revision "$DATASET_REV" --out_dir /shared/results/manual
# Node 1
NUM_NODES=2 NODE_RANK=1 NUM_GPUS=8 scripts/ruler/run_eval.sh \
    --ckpt_path "$MODEL" --dataset_revision "$DATASET_REV" --out_dir /shared/results/manual
```

Alternatively, use a Slurm array with contiguous indices starting at zero. This example assigns four GPUs to each of four independently scheduled elements. The launcher reads `SLURM_ARRAY_TASK_ID` and `SLURM_ARRAY_TASK_COUNT` as the rank and node count. Explicit `NODE_RANK` and `NUM_NODES` take precedence, so leave them unset for arrays. Increase the array size or the GPUs per element for larger runs.

```bash
unset NODE_RANK NUM_NODES NUM_GPUS
sbatch --array=0-3 --gpus-per-node=4 scripts/ruler/run_eval.sbatch \
    --ckpt_path "$MODEL" --dataset_revision "$DATASET_REV" --out_dir /shared/results/array
```

Multi-node workers exit before aggregation and the optional NVIDIA check. After **all** ranks succeed, run exactly one summary for the chosen directory. Use `--require_full` only for one checkpoint with all four lengths, all 13 tasks and 100 examples per task. You can specify lengths and tasks in any order. Each rank must use the same order because it determines shard assignment. Omit `--require_full` for checkpoint lists and subsets.

```bash
OUT=/shared/results/array  # Use /shared/results/manual for the manual launch.
python scripts/ruler/summarize.py "$OUT" --require_full
```

## Verified SmolLM3-3B-Base scores

Slurm job `3789753` uses two NVIDIA H100 NVL GPUs, model revision `d78a42f79198603e614095753484a04c10c2b940` and the pinned dataset above. Both workers read the cached Hub snapshot. The run covers 52 of 52 units and 5,200 unique predictions with zero errors. All 52 task scores agree with NVIDIA `evaluate.py`. The 13-task means are shown to four decimals.

* **8k** (8,192 tokens) scores 82.6323%.
* **16k** (16,384 tokens) scores 79.5015%.
* **32k** (32,768 tokens) scores 74.0654%, 2.2846 percentage points below 76.35%.
* **64k** (65,536 tokens) scores 66.9408%, 0.9092 percentage points below 67.85%.

The [pinned model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base/blob/d78a42f79198603e614095753484a04c10c2b940/README.md#L116) reports LightEval scores at two lengths shared with this evaluation, 32k and 64k. Its 128k result of 61.03% lies outside our range. The published LightEval splits for [32k](https://huggingface.co/datasets/lighteval/RULER-32768-SmolLM3-11T-32k-v1-remote-code/blob/main/README.md) and [64k](https://huggingface.co/datasets/lighteval/RULER-65536-SmolLM3-11T-32k-v1-remote-code/blob/main/README.md) contain 500 examples per task. This run uses greedy decoding on 100 examples per task. The differences compare two protocols. Agreement with NVIDIA checks scoring on the same predictions.

To evaluate the reference Hub model, reuse the environment and dataset revision above. The evaluator records the resolved model revision in `checkpoints/<tag>/info.json`. Check it against the revision above if the Hub model changes.

```bash
RULER_FULL=1 scripts/ruler/run_eval.sh --ckpt_path HuggingFaceTB/SmolLM3-3B-Base \
    --dataset_revision "$DATASET_REV" --strict_tokenizer --out_dir results/base
```

## Prompt budgets and scoring

Each configuration contains 100 examples for each of 13 tasks. The eight needle retrieval tasks generate up to 128 tokens each. Variable tracking uses 30, common words 120, frequent words 50 and both question answering tasks 32. The evaluator concatenates `input` and `answer_prefix` once. It inserts a beginning-of-sequence token only when the tokenizer enables one. SmolLM3-3B-Base has no such token. Decoding is greedy with a cache, a left-padding mask and the model end-of-sequence rule.

Tokenizer mismatches raise a warning by default. Use `--strict_tokenizer` to reject a mismatch. Each new prompt plus its output budget must fit the smaller of the evaluation length and the model context limit. An oversized sample keeps its index and receives an error. No text is truncated. Other samples continue, and aggregation marks the run incomplete. Set `--max_position_embeddings` only when the model supports that context. Default batch sizes are 4, 2, 1 and 1 at increasing lengths. `--batch_size N` overrides them. CUDA memory failures halve the batch size and retry down to one.

The standalone scorer follows [NVIDIA RULER at db43f92](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts/eval). It replaces control characters with newlines, trims whitespace and checks case-insensitive substrings. Question answering accepts any reference. Other tasks score the fraction of references present. Each task score is a percentage rounded to two decimals. The `mean` column averages all 13 task scores equally. The `selected_mean` column also supports task subsets.

## Evaluate training schedules

Organize each schedule as `runs/<schedule>/checkpoints/step-N/`. The discovery command lists paths in schedule and step order and prints the step, milestone percentage and rotary base. For a ten-checkpoint comparison, point it at the trees with ten saved milestones per schedule. Review `checkpoints.txt` and keep one path or Hub ID per line. HF directories named `checkpoint-N` also expose the training step.

```bash
python scripts/ruler/find_checkpoints.py runs/constant runs/linear runs/staged --out checkpoints.txt
scripts/ruler/run_eval.sh --checkpoint_list checkpoints.txt \
    --base_config /path/to/smollm3_stage3_4720000 \
    --dataset_revision "$DATASET_REV" --out_dir results/schedules
```

Each SmolLM3 DCP directory from `scripts/Mid-training/` needs `.metadata`, shard files and `progress_milestone.json`. The evaluator cannot load checkpoints from `scripts/train.py` directly. Use trusted checkpoints. The loader reads model tensors directly, strips activation-checkpoint wrappers, restores `midtrain_state.rope_theta`, ties the output head to the embedding and disables rotary position encoding every fourth layer. It expands the configured limit to cover requested lengths. Without `--base_config`, the loader checks the step folder, then its parent, then the public SmolLM3-3B-Base config. Supply `--tokenizer` if the training tokenizer differs.

### Resume and audit outputs

Repeat the same command to resume. Each worker writes compact predictions, full NVIDIA-format predictions, metadata and a final `.DONE` marker under `checkpoints/<tag>/seq<L>/`. The summary checks the marker, file hashes, scores and ordered sample indices. A changed or interrupted unit runs again. Only ranks of the same run share an output directory. Use separate directories for independent runs.

New runs use protocol 3. Greedy decoding returns one sequence with one beam and no repetition constraints. Stop IDs come from the generation configuration, then the model configuration, then the tokenizer. Padding uses the tokenizer pad ID, the model pad ID, the first stop ID or zero, in that order. The decoder cuts each continuation at the first stop ID before converting tokens to text. This keeps ordinary zero tokens before the stop and removes padding after it.

Each task signature includes the decoding settings, output budget and `task_content_sha256`. Before reusing a result, the worker validates all input rows for that task, including references, even with `--limit`. For raw local data it computes the digests at startup. Editing a reference invalidates that task even if file size and modification time stay the same. Packaged rows must match the supplied digests. The summary still reads protocol 1 and 2 records. Keep archived runs in a separate directory when switching protocols.

`summary.csv` covers the requested checkpoints and lengths. `final_table.csv` and `final_table.md` use one checkpoint per schedule across all lengths, ranked by step and then progress. Incomplete lengths have blank scores in the CSV and a missing label in the table. The plot rejects incomplete final curves. If expected checkpoint metadata is absent, aggregation withholds score rows. See `errors.jsonl` for missing work and `report.md` for completeness.

To verify all 52 units and 5,200 predictions for one full checkpoint, run `python scripts/ruler/summarize.py results/local --require_full`. After setup below, set `RULER_OFFICIAL=1` on a single-node launch to run NVIDIA evaluation and check every task score.

## Generate and publish a dataset

Run setup once in a persistent work directory. It installs the data environment, obtains the pinned task scripts and downloads the essays, vocabulary, SQuAD and HotpotQA. Generation uses the NVIDIA base template, seed 42 and all 13 tasks by default. The scripts check lengths and source hashes before reuse. Choose a fresh output directory when changing settings. Select a subset with `--tasks vt qa_1` if needed.

The generator disables saved truncation and padding, then checks each prompt with the evaluation tokenizer. References must be a nonempty list of nonempty strings. Frequent word extraction (`fwe`) needs three distinct references and at least 200 prompt tokens after reserving the optional initial token and 50 output tokens. Question answering retries remove extra documents and try the required documents alone before failing. Each retry loop allows up to 256 attempts. An infeasible question reports the task, length and zero-based example index.

```bash
export RULER_ROOT=/scratch/$USER/ruler_work
SETUP_PYTHON=python3.12 scripts/ruler/setup_ruler.sh
scripts/ruler/prepare_data.sh --tokenizer HuggingFaceTB/SmolLM3-3B-Base \
    --seq_lengths 8192 16384 32768 65536 --num_samples 100 --seed 42
scripts/ruler/run_eval.sh --ckpt_path "$MODEL" --data_dirs "$RULER_ROOT/data" --out_dir results/offline
```

To export the same multi-configuration dataset without uploading, supply a new output folder.
The export checks all validation splits through Hugging Face Datasets and the evaluation reader.
You can move this folder to another server and pass its path to `--data_dirs`.

```bash
python scripts/ruler/upload_dataset.py --data "$RULER_ROOT/data" --package_only "$RULER_ROOT/release"
scripts/ruler/run_eval.sh --ckpt_path "$MODEL" --data_dirs "$RULER_ROOT/release" --out_dir results/parquet
```

For public release, authenticate with `hf auth login` and choose your own dataset ID. The uploader verifies every staged split locally before creating a repository or uploading files. It checks row counts, task balance, unique task and index pairs, and SHA-256 row digests. After publishing the Parquet files, metadata and dataset card, it repeats the checks on the public splits. Add `--verify_only` to repeat the checks without uploading. Use `--seq_lengths` and `--tasks` for a subset. The uploader defaults to all tasks listed for each selected length. Generation, evaluation and upload reject repeated tasks and lengths.

```bash
python scripts/ruler/upload_dataset.py --data "$RULER_ROOT/data" --repo_id YOUR_ACCOUNT/YOUR_DATASET
python -m pytest -q scripts/ruler/tests/test_ruler_pipeline.py
```

Unset `RULER_ROOT` to skip the external scorer and generator tests. The portable tests use local fixtures. The dedicated cluster verification mode also needs the Mid-training environment, source tree and original weights. It runs a 64k timing check, compares native and imported logits on the tiny fixture and a full 3B checkpoint, then evaluates two DCP samples before the full Hub run.

## Plot results and synthetic examples

Install Arial or Helvetica TrueType or pass `--font /path/to/Arial.ttf`. Each command writes an embedded-font PDF and a 300 DPI PNG. Trajectories use milestone percentages by default. Use `--x step` for HF checkpoints with step numbers. The demonstration command creates a labeled synthetic CSV with three schedules and ten checkpoints per schedule. The verification plot requires one complete SmolLM3-3B-Base run.

```bash
python scripts/ruler/plot_ruler.py --mode trajectory --input results/schedules/summary.csv --out figures/trajectory
python scripts/ruler/plot_ruler.py --mode final --input results/schedules/summary.csv --out figures/final
python scripts/ruler/plot_ruler.py --mode demo --out figures
python scripts/ruler/plot_ruler.py --mode verification --input results/base/summary.csv --out figures/smollm3_ruler_verification
```
