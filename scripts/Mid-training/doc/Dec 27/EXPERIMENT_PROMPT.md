# SmolLM3-3B Long-Context CPT (`T = 8,000`, 8 Runs) — Autonomous End-to-End Execution SOP

> **Execution Mode: FULLY AUTONOMOUS END-TO-END.**
> Do **NOT** pause for human approval between steps. Once `<STORAGE_ROOT>` is provided in the initial prompt, execute Steps 1 through 6 continuously from environment setup and hardware probing all the way through launching, monitoring, auto-resuming, and verifying completion of all 8 formal training runs.
> **Only stop to ask the user if you hit an unrecoverable hard blocker** (e.g., `<STORAGE_ROOT>` has `< 3.5 TB` free, missing W&B credentials when online logging is required, no GPU access / invalid cluster account, or repeated non-OOM hardware failures).

---

## 0. Initial Inputs & Autonomous Defaults

The user provides `<STORAGE_ROOT>` in the launch prompt. For everything else, auto-discover and proceed autonomously using these defaults:

| Parameter | Default / Autonomous Resolution Rule |
|---|---|
| **`<STORAGE_ROOT>`** | Required shared filesystem path accessible from login and all compute nodes (**≥ 4.5–5.0 TB free** recommended: ~320 GB assets + ~3.0 TB for 8 runs × 10 DCP checkpoints × 36.9 GB). |
| **Scheduler / Account / Partition / QOS** | Auto-discover via `sinfo`, `sacctmgr show assoc where user=$USER`, and `squeue`. Prefer the partition with the fastest idle/low-queue 80GB+ GPUs (B200 > H200 > H100 > A100-80GB) and highest walltime/concurrency quota. |
| **W&B Logging** | Default `entity: dynamic_seq_length`, `project: smollm3-long-context-cpt`, `wandb: online` using existing `~/.netrc` or `WANDB_API_KEY`. If compute nodes have no outbound internet, run with `--wandb offline` and sync from the login node after runs finish. Never write API keys into git or logs. |
| **Launch Order** | Launch all 8 runs (`track2_baseline`, `track2_sl_only`, `track2_joint`, `track2_fixed_tps`, `track1_baseline`, `track1_sl_only`, `track1_joint`, `track1_fixed_tps`) immediately once Step 4 passes and `full_bundle` is ready, respecting cluster concurrency limits via Slurm queue / dependencies. |

---

## 1. Fixed Experimental Contract (Immutable Scientific Parameters)

All mid-training code lives strictly under `scripts/Mid-training/` (do **not** modify pretraining files outside `scripts/Mid-training/`).

- **Model**: `HuggingFaceTB/SmolLM3-3B-checkpoints`, pinned pre-mid-training revision `stage3-step-4720000` (`20e7817e636d6b1f63cffbee0f384721b1f4bb67`).
- **Dataset**: `princeton-nlp/prolong-data-64K`, pinned revision `1447128c751f0fbc7d2082b2a113a938426a9bba` (all 11 domains, ~31B tokens, packed stream).
- **Random Seed (Fixed)**:
  - Runtime: `seed: 123` in every YAML (`random`, `numpy`, `torch`, `torch.cuda`, `torch.use_deterministic_algorithms(True)`).
  - Data order: `--seed 123` in `prepare_prolong_data.py` writes a deterministic `PCG64(123)` global document permutation (`train_order.npy`, SHA-256 verified in `manifest.json`) so all 8 runs see the **exact same globally domain-mixed document stream**.
- **Validation (Fixed 64k)**: Frozen 64k (`sequence_length: 65536`) validation artifact (`--windows 32` for `--full` ≈ 2.1M tokens, stratified across all 11 domains, divisible by 16 GPUs). Logs `validation_metrics/loss_fixed` (at 64k) and `validation_metrics/loss_aligned` (at current training $s_t$).
- **Budget & Checkpoints**:
  - `T = 8,000` optimizer steps, unified FLOPs budget $B_{\text{FLOP}} = 735,133,336,892,080,128,000$, all 8 runs strictly single-epoch ($\le 29.16\text{B} < 31\text{B}$ tokens).
  - Exact **10 equal-FLOPs checkpoints** per run at **10%–100%** (`save_step_zero: false`).
- **The 8 Official Runs** (`scripts/Mid-training/configs/*.yaml` + `scripts/Mid-training/schedules/*.json`):
  - **Track 1** (2-stage cosine LR, optimizer reset at step 4,000): `track1_baseline` (RoPE `2e6→5e6`), `track1_sl_only` (`bs=48`, RoPE `5e6`), `track1_joint` (`g=32`, RoPE `5e6`), `track1_fixed_tps` (U-opt, RoPE `5e6`).
  - **Track 2** (1-stage cosine LR, RoPE fixed `5e6`, no optimizer reset): `track2_baseline`, `track2_sl_only`, `track2_joint`, `track2_fixed_tps`.

> **NEVER MODIFY**: `start`, `end`, `length`, `batch`, `seed`, `lr_scheduler_mode`, `rope_theta`, `stage_transitions`, `reset_optimizer_on_transition`, `save_step_zero`, `peak_lr`, `betas`, `weight_decay`, `clip`.
> **AUTONOMOUSLY TUNABLE FOR THROUGHPUT ONLY**:
> 1. Per-stage `micro_bs` in `scripts/Mid-training/schedules/*.json` (must satisfy `batch % (dp_replicate * dp_shard * micro_bs) == 0`).
> 2. Parallelism (`dp_replicate`, `dp_shard`, `context_parallel_degree`) to match this cluster's GPU topology while keeping `effective_dp = dp_replicate * dp_shard` dividing every stage's `batch` (all batches are multiples of 16; `48` is NOT divisible by 32, so choose `effective_dp ∈ {8, 16}` unless using `CP`).
> 3. `activation_checkpoint` (`full` vs `selective` on 141GB+ GPUs like H200/B200) **only if** verified OOM-free (`<= 0.90 * VRAM`) and strictly faster.

---

## 2. End-to-End Autonomous Execution Procedure

### Step 1: Verify Storage & Auto-Discover Cluster Topology
1. Check disk space and create directories:
   ```bash
   df -h <STORAGE_ROOT>
   mkdir -p <STORAGE_ROOT>/{assets,runs,env,logs}
   ```
   Abort and notify user **only** if `<STORAGE_ROOT>` has `< 3.5 TB` free or is not shared across compute nodes.
2. Auto-discover cluster scheduler, accounts, partitions, QOS, GPU model/VRAM, GPUs/node, max walltime, interconnect, and internet access:
   ```bash
   sinfo -o "%20P %10a %10l %12G %6D %6t %N"
   sacctmgr show assoc where user=$USER format=Account,Partition,QOS,MaxJobs,GrpTRES%40
   squeue -u $USER
   ```
3. Choose parallelism topology automatically:
   - **2 nodes × 8 GPUs = 16 GPUs (preferred)**: `dp_replicate: 2, dp_shard: 8, context_parallel_degree: 1` (default in all 8 YAMLs).
   - **4 nodes × 4 GPUs = 16 GPUs**: `dp_replicate: 4, dp_shard: 4, context_parallel_degree: 1` (keeps FSDP intra-node over NVLink).
   - **1 node × 8 GPUs (fallback if multi-node unavailable)**: `dp_replicate: 1, dp_shard: 8, context_parallel_degree: 1`.
   - If you change topology from `2×8`, update `dp_replicate`/`dp_shard` consistently across all 8 `scripts/Mid-training/configs/*.yaml` and adapt `micro_bs` divisors accordingly.

---

### Step 2: Set Up & Verify Isolated Python Environment
1. Reuse an existing PyTorch + TorchTitan environment on the cluster if compatible, or create `<STORAGE_ROOT>/env` matching `pyproject.toml` and `requirements-portable.txt` (PyTorch with `flex_attention` + `torch.distributed.checkpoint`, `torchtitan`, `torchdata`, `pyyaml`, `numpy`, `wandb`, `pytest`).
2. Install this repo editable without clobbering PyTorch:
   ```bash
   export MIDTRAIN_PYTHON=<STORAGE_ROOT>/env/bin/python
   $MIDTRAIN_PYTHON -m pip install --no-deps -e .
   ```
3. Verify offline unit checks pass before touching GPUs:
   ```bash
   $MIDTRAIN_PYTHON scripts/Mid-training/train_midtrain.py --dry-run \
     --config scripts/Mid-training/configs/*.yaml
   $MIDTRAIN_PYTHON -m pytest -q scripts/Mid-training/tests/test_smollm3_model.py \
     scripts/Mid-training/tests/test_pipeline.py -k "not test_data"
   ```

---

### Step 3: Build Smoke Bundle (Immediate) & Full ProLong-64K Bundle (Parallel Background)
1. First build the lightweight **smoke bundle** (~2 GB, ~2–5 min) to unblock Step 4 immediately:
   ```bash
   $MIDTRAIN_PYTHON scripts/Mid-training/prepare_prolong_data.py \
     --root <STORAGE_ROOT>/assets \
     --max-shards 1 --windows 16 --seed 123 --name smoke_bundle
   ```
2. Immediately start building the **full ProLong-64K production bundle** in the background (all 11 domains, ~148.6 GB download → ~165 GB packed bundle) while running Step 4:
   ```bash
   $MIDTRAIN_PYTHON scripts/Mid-training/prepare_prolong_data.py \
     --root <STORAGE_ROOT>/assets \
     --full --windows 32 --seed 123 --name full_bundle \
     > <STORAGE_ROOT>/logs/prepare_full_bundle.log 2>&1 &
   ```
3. Before Step 5 launches formal runs, verify `full_bundle` finished cleanly:
   - `<STORAGE_ROOT>/assets/full_bundle/data/manifest.json`: `"complete": true`, `"shuffle_seed": 123`, `"document_orders": {"train": {"path": "train_order.npy", ...}}`.
   - `<STORAGE_ROOT>/assets/full_bundle/validation/manifest.json`: `"sequence_length": 65536`, `"num_sequences": 32`.
   - `<STORAGE_ROOT>/assets/full_bundle/data/verification.json`: `"passed": true`.
   - Once verified, optionally remove `<STORAGE_ROOT>/assets/mds/` to reclaim ~149 GB.

---

### Step 4: Autonomous GPU Smoke Test, `micro_bs`/MFU Probing & Resume Check
Adapt `scripts/Mid-training/cluster/train_multi_hsdp16.sbatch` (or create a cluster-specific sbatch under `scripts/Mid-training/cluster/`) with the auto-discovered partition/account/QOS/GPUs-per-node, `MIDTRAIN_PYTHON`, and any required NCCL/IB env vars.

1. **5-step end-to-end smoke test** on the target multi-node GPU topology using `track1_baseline.yaml` + `--bundle <STORAGE_ROOT>/assets/smoke_bundle --stop 5`:
   - Verify NCCL rendezvous, 2D HSDP init, FlexAttention compile, 64k validation (`seq_len_fixed == 65536`), finite loss/`grad_norm`, and W&B logging (switch to `--wandb offline` automatically if compute nodes lack internet).
2. **Automated `micro_bs` & AC maximization** (3–5 step runs with `--stop 5 --wandb disabled --replay` on `smoke_bundle`):
   - **Decision rule (automatic, no human prompt needed)**: Adopt a candidate iff:
     1. Zero OOM and `max_memory_reserved_gib <= 0.90 * GPU_VRAM_GiB`, AND
     2. Steady-state `mfu` / `tokens_per_second` (mean of steps 2–5) strictly beats the current setting.
     If a default `micro_bs` OOMs or exceeds `0.90 * VRAM`, automatically step down to the largest safe divisor of `batch // effective_dp`.
   - **Candidates to probe (`effective_dp = 16`)**:
     | Schedule & Stage | `(s, global_bs)` | `pg = bs/16` | Default `micro_bs` (`acc`) | Upgrade Candidates | OOM Fallback |
     |---|---|---:|---|---|---|
     | `track1_sl_only` Stage 2 | `(57344, 48)` | 3 | `1` (`acc=3`) | **`3`** (`acc=1`) | `1` |
     | `track1_sl_only` & `track2_sl_only` Stage 3 | `(65536, 48)` | 3 | `1` (`acc=3`) | **`3`** (`acc=1`) | `1` |
     | `track1_joint` Stage 1 | `(8192, 320)` | 20 | `20` (`acc=1`) | *(verify safety)* | `10` (`acc=2`) |
     | `track1_joint` Stage 2 | `(10240, 544)` | 34 | `2` (`acc=17`) | **`17`** (`acc=2`), **`34`** (`acc=1` on H200+) | `2` |
     | `track2_joint` Stage 1 | `(8192, 480)` | 30 | `15` (`acc=2`) | **`30`** (`acc=1` on H200+) | `10` (`acc=3`) |
     | `track2_joint` Stage 2 | `(26624, 96)` | 6 | `6` (`acc=1`) | *(verify safety)* | `3` (`acc=2`) |
     | All `s=65536, bs=32` stages | `(65536, 32)` | 2 | `2` (`acc=1`) | On **H200/B200**: also test `activation_checkpoint: selective` | `1` (`acc=2`) |
3. **Checkpoint save & `--resume` check**: Verify a short multi-node run writes a valid DCP checkpoint to `<STORAGE_ROOT>/runs/_smoke_resume/` and resumes cleanly from it without error.
4. **Lock tuned `micro_bs` (and `activation_checkpoint` if upgraded)** into `scripts/Mid-training/schedules/*.json` (and `configs/*.yaml` if AC changed), then run:
   ```bash
   $MIDTRAIN_PYTHON scripts/Mid-training/train_midtrain.py --dry-run \
     --config scripts/Mid-training/configs/*.yaml
   ```
   Proceed immediately to Step 5 without waiting for user input.

---

### Step 5: Autonomous Launch of All 8 Formal Training Runs
Once Step 4 passes and `full_bundle` is verified:

1. Compute projected single-run walltime from Step 4 steady-state `step_seconds × 8000` (with 1.25× safety margin for 64k validation and checkpoint saves). Set Slurm `--time` appropriately (capped by the partition's max walltime).
2. Submit all 8 runs immediately (respecting `MaxJobs` / `GrpTRES` concurrency limits via Slurm queue or `--dependency`):
   ```bash
   for run in track2_baseline track2_sl_only track2_joint track2_fixed_tps \
              track1_baseline track1_sl_only track1_joint track1_fixed_tps; do
     sbatch --account=<ACCT> --partition=<PART> --job-name="cpt-${run}" \
       --output="<STORAGE_ROOT>/logs/${run}-%j.log" \
       scripts/Mid-training/cluster/train_multi_hsdp16.sbatch \
       "scripts/Mid-training/configs/${run}.yaml" \
       "<STORAGE_ROOT>/runs/${run}" \
       --bundle "<STORAGE_ROOT>/assets/full_bundle"
   done
   ```
3. Verify each job enters `PENDING`/`RUNNING` cleanly and confirm rank-0 starts writing `<STORAGE_ROOT>/runs/<run>/metrics.jsonl`.

---

### Step 6: Autonomous Monitoring, Auto-Resume & Final Report
Stay on top of all 8 jobs (using a lightweight 0-token background monitor or periodic checks — do not busy-poll) until all 8 reach `step == 8000`:

1. **Auto-resume on walltime or transient node failure**:
   - If a job exits before `step == 8000`, inspect its log:
     - If it hit walltime or a transient NCCL/hardware error, find the latest completed checkpoint directory under `<STORAGE_ROOT>/runs/<run>/checkpoints/step-*` containing `progress_milestone.json` and resubmit automatically with `--resume <that_checkpoint>` (up to 3 automatic retries per run).
     - If it fails with OOM on a specific stage, step that stage's `micro_bs` down to the next safe divisor, re-run `--dry-run`, and resume from the latest checkpoint.
     - If it fails with NaN/Inf or a persistent code/hardware error across retries, stop that run and report the exact error trace.
2. **Offline W&B sync** (only if compute nodes used `--wandb offline`): Run `wandb sync` from the login node for all 8 runs.
3. **Final Verification & Completion Report** (deliver once all 8 runs complete):
   - Verify every run has `step == 8000`, zero NaN/Inf, **exact 10 checkpoints** (`10%..100%` FLOPs milestones with `progress_milestone.json`, `.metadata`, and non-empty `*.distcp`), and `validation_metrics/loss_fixed` at `seq_len_fixed == 65536`.
   - Output a concise final summary table with:
     - Hardware & final tuned `micro_bs` / AC table
     - Per-run final `loss_fixed` (64k), final `loss_aligned`, total tokens, FLOPs utilization %, average MFU, total wall-clock hours, checkpoint paths, and W&B run URLs.
