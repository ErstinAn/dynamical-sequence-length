# Agent Playbook: Multi-Length RULER Evaluation From Scratch

This guide gives an autonomous coding agent (or collaborator) an exact, end-to-end procedure to evaluate local LLM checkpoints on the public 8k / 16k / 32k / 64k RULER benchmark on a fresh GPU server.

Follow the steps in order. Do not skip the smoke test before launching multi-hour GPU jobs.

---

## 1. Fixed Benchmark Contract

| Item | Value |
| :--- | :--- |
| **Public HF Dataset** | `Erstin/ruler-smollm3-8k-64k-n100` (anonymous public access; no HF token required) |
| **Pinned Dataset Revision** | `4014223e960ffc67a70877cc7b0ebebda133abed` |
| **Sequence Lengths** | `8192`, `16384`, `32768`, `65536` (`8k`, `16k`, `32k`, `64k`) |
| **Tasks (13 total)** | `niah_single_1`, `niah_single_2`, `niah_single_3`, `niah_multikey_1`, `niah_multikey_2`, `niah_multikey_3`, `niah_multivalue`, `niah_multiquery`, `vt`, `cwe`, `fwe`, `qa_1`, `qa_2` |
| **Samples** | `100` per task per length (`52` units = `5,200` predictions per checkpoint) |
| **Decoding Protocol** | Protocol 3: greedy (`do_sample=False`, `num_beams=1`, `use_model_defaults=False`), `bfloat16`, left-padded KV cache, truncated at first effective EOS |
| **Scoring** | Built-in exact NVIDIA RULER `db43f92` scorer (`metrics.py`); **no NVIDIA RULER checkout and no TorchTitan installation required** |

### Supported Checkpoint Formats

1. **Hugging Face (HF) checkpoint** (`ckpt_format = "hf"`):
   - Any local directory containing `config.json`, `*.safetensors` / `*.bin`, and tokenizer files, OR any Hugging Face Hub repo ID (e.g., `HuggingFaceTB/SmolLM3-3B-Base`).
   - Pass `--tokenizer PATH_OR_ID` only if the tokenizer is stored separately from the weights.
2. **SmolLM3 Mid-training DCP checkpoint** (`ckpt_format = "midtrain_dcp"`):
   - A `step-N/` folder produced by `scripts/Mid-training/` containing `.metadata`, `*.distcp` shard files, and `progress_milestone.json` (`midtrain_state.step`, `midtrain_state.rope_theta`, `percent`).
   - Loaded directly via standard PyTorch `torch.distributed.checkpoint` into HF `SmolLM3ForCausalLM` (no TorchTitan required). Automatically restores `rope_theta`, enforces `no_rope_layer_interval = 4`, ties `lm_head.weight`, and expands `max_position_embeddings` to cover requested lengths.
   - Pass `--base_config /path/to/smollm3_config_dir` (e.g. `smollm3_stage3_4720000`) if the DCP folder does not have a local `config.json` in itself or its parent directory.
3. **Unsupported**: Legacy `scripts/train.py` DCP checkpoints cannot be loaded directly by `scripts/ruler/`.

### Reference Baselines Included in This Repository

| Checkpoint | `rope_theta` | 8k | 16k | 32k | 64k | Source |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Starting Model**: `smollm3_stage3_4720000` (4k pretrained, native extrapolation) | `50,000` | `0.0769%` | `0.0000%` | `0.0000%` | `0.0000%` | [`scripts/ruler/doc/summary.csv`](summary.csv) |
| **Extended Reference**: `HuggingFaceTB/SmolLM3-3B-Base` (64k extended) | `5,000,000` | `82.6323%` | `79.5015%` | `74.0654%` | `66.9408%` | [`scripts/ruler/README.md`](../README.md) |

---

## 2. Step-by-Step Execution Workflow

Run all commands from the repository root (`cd <repo_root>`).

### Step 0: Create an Isolated Python 3.12 Eval Environment

Install a CUDA-compatible PyTorch (`torch>=2.9`) for the server's GPU driver first, then install the pinned evaluation dependencies.

```bash
python3.12 -m venv .venv-ruler
source .venv-ruler/bin/activate

# 1. Install PyTorch matching the server's CUDA version (example: cu124; adjust for your host)
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Install pinned RULER evaluation dependencies
python -m pip install -r scripts/ruler/requirements-eval.txt

# 3. Verify environment (expect CUDA=True on a GPU node, transformers==4.57.6)
python -c "import torch, transformers, datasets, pyarrow; print(torch.__version__, transformers.__version__, 'CUDA=', torch.cuda.is_available())"
```

Set persistent cache and path variables (use fast scratch or shared storage, not a small home quota):

```bash
export EVAL_PYTHON="$(command -v python)"
export HF_HOME="/path/to/shared/hf_cache"
export DATASET_REPO="Erstin/ruler-smollm3-8k-64k-n100"
export DATASET_REV="4014223e960ffc67a70877cc7b0ebebda133abed"
mkdir -p "$HF_HOME"
```

Optional offline CPU self-check (verifies code + dependencies before touching GPUs; 79+ portable tests pass when `RULER_ROOT` is unset):

```bash
env -u RULER_ROOT python -m pytest -q scripts/ruler/tests/test_ruler_pipeline.py
```

### Step 1: Inspect the Target Checkpoint(s) and Choose Flags

Check which case applies before launching:

- **Case A — Single local HF checkpoint**:
  - Inspect `<ckpt>/config.json` for `max_position_embeddings` and `rope_theta`.
  - **Important**: If `max_position_embeddings < 65536` (for example, a 4k starting checkpoint with `max_position_embeddings = 4096`) and you intentionally want to test long-context extrapolation up to 64k, pass `--max_position_embeddings 65536`. Otherwise, prompts exceeding `config.max_position_embeddings` are skipped with length errors.
  - Set `CKPT_ARGS=(--ckpt_path /abs/path/to/hf_ckpt)`.
- **Case B — Single Mid-training DCP checkpoint (`step-N/`)**:
  - Confirm `<step-N>/.metadata`, `<step-N>/*.distcp`, and `<step-N>/progress_milestone.json` exist.
  - Set `CKPT_ARGS=(--ckpt_path /abs/path/to/step-N --base_config /abs/path/to/smollm3_stage3_4720000)`.
- **Case C — Multiple checkpoints / multiple training schedules (e.g., 10 checkpoints per schedule)**:
  - Organize each schedule under its own directory tree (e.g. `runs/schedule_a/checkpoints/step-*/`, `runs/schedule_b/checkpoints/step-*/`).
  - Run discovery and inspect `checkpoints.txt` (one absolute path per line):
    ```bash
    python scripts/ruler/find_checkpoints.py /abs/runs/schedule_a /abs/runs/schedule_b --out checkpoints.txt
    cat checkpoints.txt
    ```
  - Set `CKPT_ARGS=(--checkpoint_list /abs/path/to/checkpoints.txt --base_config /abs/path/to/smollm3_stage3_4720000)` (omit `--base_config` if all entries are standalone HF directories).
- **Tokenizer policy**:
  - **Default (recommended for arbitrary models)**: Cross-tokenizer reuse is allowed. If the model's tokenizer differs from SmolLM3-3B-Base, the evaluator emits a warning, re-tokenizes every prompt with the model's own tokenizer, and never silently truncates (any prompt exceeding `min(seq_len, max_position_embeddings) - tokens_to_generate` is recorded as an error on that sample).
  - **Strict SmolLM3 match**: Add `--strict_tokenizer` to fail fast if the tokenizer SHA-256 differs from SmolLM3-3B-Base.

### Step 2: Pre-Cache the Dataset (Required if GPU Compute Nodes Lack Internet)

Run once on a login/head node that has internet access, then export `HF_HUB_OFFLINE=1` inside compute jobs:

```bash
python - <<'PY'
import sys
sys.path.insert(0, "scripts/ruler")
from common import RULER_LENGTHS, RULER_TASKS_13
from ruler_data import open_data
open_data(
    RULER_LENGTHS,
    RULER_TASKS_13,
    repo="Erstin/ruler-smollm3-8k-64k-n100",
    revision="4014223e960ffc67a70877cc7b0ebebda133abed",
)
print("Cached all 4 configs (8k/16k/32k/64k) under HF_HOME.")
PY
```

### Step 3: Run a 1-GPU Smoke Test First (1–2 Minutes)

Always use a **dedicated smoke output directory** (never reuse a smoke `--out_dir` for the full run).

```bash
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 bash scripts/ruler/run_eval.sh \
    "${CKPT_ARGS[@]}" \
    --dataset_repo "$DATASET_REPO" \
    --dataset_revision "$DATASET_REV" \
    --seq_lengths 8192 --tasks niah_single_1 --limit 2 \
    --out_dir /abs/path/to/results/smoke
```

Verify before proceeding:
1. Command exits `0` and prints `COMPLETE`.
2. `/abs/path/to/results/smoke/errors.jsonl` is empty (0 bytes).
3. Inspect `/abs/path/to/results/smoke/checkpoints/<tag>/info.json` and confirm `ckpt_format`, `rope_theta`, `max_position_embeddings`, `dtype` (`torch.bfloat16`), and `generation_tokens` match expectations.

### Step 4: Run Full Multi-GPU Evaluation (1 / 2 / 4 / 8 / 16+ GPUs)

Each visible GPU loads one independent model replica and evaluates whole `(checkpoint, seq_len, task)` units round-robin. For a 3B model in `bfloat16` at 64k context, peak VRAM is ~16–20 GiB per GPU (default batch sizes `4 / 2 / 1 / 1` for `8k / 16k / 32k / 64k`; CUDA OOM automatically halves batch size down to `1`).

#### Option 4A: Direct Single-Node Execution (No Job Scheduler — 1, 2, 4, or 8 GPUs)

```bash
# Single full checkpoint (set RULER_FULL=1 to enforce exact 52/52 units & 5,200/5,200 predictions):
RULER_FULL=1 bash scripts/ruler/run_eval.sh \
    --ckpt_path /abs/path/to/local_ckpt \
    --dataset_repo "$DATASET_REPO" \
    --dataset_revision "$DATASET_REV" \
    --seq_lengths 8192 16384 32768 65536 \
    --out_dir /abs/path/to/results/full_single

# Multi-checkpoint / multi-schedule list (OMIT RULER_FULL=1 because --require_full is single-checkpoint only):
bash scripts/ruler/run_eval.sh \
    --checkpoint_list /abs/path/to/checkpoints.txt \
    --base_config /abs/path/to/smollm3_stage3_4720000 \
    --dataset_repo "$DATASET_REPO" \
    --dataset_revision "$DATASET_REV" \
    --seq_lengths 8192 16384 32768 65536 \
    --out_dir /abs/path/to/results/schedules
```

GPU selection notes:
- Use `CUDA_VISIBLE_DEVICES=0,1,2,3` or `NUM_GPUS=4` to restrict GPU count.
- **Never** set `CUDA_VISIBLE_DEVICES=""` (the launcher explicitly rejects empty visibility masks).

#### Option 4B: Slurm Single-Node Submission

**Important**: The default `#SBATCH` directives in `scripts/ruler/run_eval.sbatch` belong to the original development cluster, and its generic branch immediately `exec`s `run_eval.sh`. Always override Slurm resources (`--partition`, `--constraint`, `--gpus-per-node`, `--cpus-per-task`, `--mem`, `--time`) for your server AND pass `--export=ALL` with `EVAL_PYTHON` and `HF_HOME` exported:

```bash
export EVAL_PYTHON="/abs/path/to/.venv-ruler/bin/python"
export HF_HOME="/abs/path/to/shared/hf_cache"
export HF_HUB_OFFLINE=1           # set if compute nodes have no internet after Step 2
export RULER_FULL=1               # set ONLY for single-checkpoint 52-unit runs; unset for --checkpoint_list
unset NUM_GPUS NODE_RANK NUM_NODES

sbatch --export=ALL \
    --partition=<your_gpu_partition> \
    --constraint="" \
    --gpus-per-node=4 \
    --cpus-per-task=24 \
    --mem=120G \
    --time=04:00:00 \
    --output=/abs/path/to/results/slurm-%j.log \
    scripts/ruler/run_eval.sbatch \
    --ckpt_path /abs/path/to/local_ckpt \
    --dataset_repo "$DATASET_REPO" \
    --dataset_revision "$DATASET_REV" \
    --seq_lengths 8192 16384 32768 65536 \
    --out_dir /abs/path/to/results/full_single
```

#### Option 4C: Multi-Node Execution (16+ GPUs Across Nodes)

All nodes must use:
- identical `NUM_GPUS` per node,
- identical CLI arguments in the **exact same order** (`--seq_lengths` and `--tasks` order determines shard assignment),
- the **same shared filesystem path** for `--out_dir`.

Manual launch (example: 2 nodes × 8 GPUs = 16 shards):

```bash
# On node 0:
NUM_NODES=2 NODE_RANK=0 NUM_GPUS=8 bash scripts/ruler/run_eval.sh \
    "${CKPT_ARGS[@]}" --dataset_repo "$DATASET_REPO" --dataset_revision "$DATASET_REV" \
    --seq_lengths 8192 16384 32768 65536 --out_dir /shared/results/run1

# On node 1:
NUM_NODES=2 NODE_RANK=1 NUM_GPUS=8 bash scripts/ruler/run_eval.sh \
    "${CKPT_ARGS[@]}" --dataset_repo "$DATASET_REPO" --dataset_revision "$DATASET_REV" \
    --seq_lengths 8192 16384 32768 65536 --out_dir /shared/results/run1
```

Or via Slurm job array (example: 4 array tasks × 4 GPUs = 16 shards):

```bash
unset NODE_RANK NUM_NODES NUM_GPUS
sbatch --export=ALL --array=0-3 \
    --partition=<your_gpu_partition> --constraint="" \
    --gpus-per-node=4 --cpus-per-task=24 --mem=120G --time=04:00:00 \
    scripts/ruler/run_eval.sbatch \
    "${CKPT_ARGS[@]}" --dataset_repo "$DATASET_REPO" --dataset_revision "$DATASET_REV" \
    --seq_lengths 8192 16384 32768 65536 --out_dir /shared/results/array_run
```

**Mandatory final aggregation for multi-node runs**: Multi-node workers exit without aggregating to avoid races. After **all** nodes/array tasks exit with code `0`, run `summarize.py` **once**:

```bash
# Single full checkpoint (52 units, 5,200 predictions):
"$EVAL_PYTHON" scripts/ruler/summarize.py /shared/results/array_run --require_full

# Multi-checkpoint / schedule list (omit --require_full):
"$EVAL_PYTHON" scripts/ruler/summarize.py /shared/results/array_run
```

#### Resuming After Wall-Time Timeout or Preemption

Re-run the **exact same command** pointing to the **same `--out_dir`**. Completed error-free units (`.DONE` + verified content signature) are skipped automatically; incomplete or errored units are recomputed safely.

---

## 3. Mandatory Output Verification Checklist

Before declaring evaluation complete, the agent must verify all of the following in `<out_dir>`:

```bash
OUT=/abs/path/to/results/full_single
cat "$OUT/report.md"
cat "$OUT/final_table.md"
wc -l "$OUT/errors.jsonl"
ls -la "$OUT/summary.csv" "$OUT/final_table.csv"
```

Pass criteria:
- [ ] `report.md` starts with `COMPLETE` and reports expected unit & prediction counts (`52/52 units, 5200/5200 unique predictions` per full checkpoint).
- [ ] `errors.jsonl` has `0` lines (empty).
- [ ] `checkpoints/<tag>/info.json` confirms expected `ckpt_path`, `rope_theta`, `max_position_embeddings`, and `dtype`.
- [ ] `summary.csv` contains one row per `(checkpoint, max_seq_length)` with all 13 task columns and `mean` (13-task equal-weight macro average).

---

## 4. Plotting Results

`scripts/ruler/plot_ruler.py` requires an Arial or Helvetica TrueType font (pass `--font /path/to/Arial.ttf` if not installed in system fonts) and outputs both vector `.pdf` (embedded TrueType) and 300 DPI `.png`.

1. **Compare one evaluated checkpoint against the 4k starting baseline in this repo (`scripts/ruler/doc/summary.csv`)**:

```bash
"$EVAL_PYTHON" scripts/ruler/plot_ruler.py --mode comparison \
    --input "$OUT/summary.csv" \
    --reference_csv scripts/ruler/doc/summary.csv \
    --label "My Checkpoint" \
    --reference_label "Stage 3 (4k)" \
    --title "RULER scores vs. 4k starting baseline" \
    --out "$OUT/comparison_vs_stage3_4k"
```

2. **Compare multiple sequence-length schedules across training checkpoints (13-task mean curves)**:

```bash
# Training trajectory across checkpoints (use --x percent for Mid-training DCP, --x step for HF checkpoint-N):
"$EVAL_PYTHON" scripts/ruler/plot_ruler.py --mode trajectory \
    --input /abs/path/to/results/schedules/summary.csv \
    --x percent \
    --out /abs/path/to/results/schedules/trajectory_13task_mean

# Final checkpoint comparison across schedules over 8k / 16k / 32k / 64k:
"$EVAL_PYTHON" scripts/ruler/plot_ruler.py --mode final \
    --input /abs/path/to/results/schedules/summary.csv \
    --out /abs/path/to/results/schedules/final_comparison
```

---

## 5. Troubleshooting & Common Agent Pitfalls

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: torch` or `transformers` on Slurm node | `run_eval.sbatch` generic branch ran system `python` | Export `EVAL_PYTHON=/abs/path/to/.venv-ruler/bin/python` and submit with `sbatch --export=ALL` |
| Connection error downloading `Erstin/ruler-smollm3-8k-64k-n100` on GPU node | Compute node has no outbound internet | Run Step 2 pre-cache on login node, export `HF_HOME` + `HF_HUB_OFFLINE=1` |
| Every prompt at 8k–64k skipped with length error | HF checkpoint `config.json` has `max_position_embeddings < 65536` (e.g., `4096`) | Pass `--max_position_embeddings 65536` explicitly if testing extrapolation |
| `Invalid CUDA_VISIBLE_DEVICES` | `CUDA_VISIBLE_DEVICES=""` was exported | `unset CUDA_VISIBLE_DEVICES` (or set explicit GPU indices like `0,1`) |
| `--require_full` fails on a multi-checkpoint run | `--require_full` enforces single-checkpoint 52-unit completeness | Omit `RULER_FULL=1` and `--require_full` when using `--checkpoint_list` |
| `plot_ruler.py` raises missing Arial/Helvetica error | Host lacks Arial/Helvetica `.ttf` in standard font dirs | Install Arial/Helvetica TrueType or pass `--font /path/to/Arial.ttf` |
| CUDA OOM during 32k/64k batched decode | Default batch size too large for GPU VRAM | Handled automatically (batch size halves down to `1`); or pass `--batch_size 1` |
| `summarize.py` fails after changing flags or protocol in an existing `out_dir` | Mixed run metadata across incompatible runs | Always use a fresh `--out_dir` for new runs or changed evaluation flags |
