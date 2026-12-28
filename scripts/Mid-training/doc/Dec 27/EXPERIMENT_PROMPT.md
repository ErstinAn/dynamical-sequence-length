# SmolLM3-3B Long-Context CPT (`T = 8,000`, 8 Runs) — Server Kickoff & Launch SOP

> **Purpose**: Hand this file to an AI coding agent on the target GPU cluster. The agent will inspect the server, verify storage, build the environment and ProLong-64K dataset bundle, run smoke & `micro_bs` / MFU optimization probes on the actual GPUs, and launch + monitor all 8 official continual pretraining (CPT) runs.

---

## 0. Required User Inputs (Ask the Human First if Missing)

Before executing any heavy download or GPU job, confirm the following inputs with the user:

1. **`<STORAGE_ROOT>`**: An absolute path on a **shared parallel filesystem** (visible identically from login and all compute nodes) with **at least 5.0 TB free**:
   - Assets (`smollm3_stage3_4720000` + ProLong-64K raw MDS cache + `full_bundle`): **~320 GB** (~170 GB after deleting temporary `mds/` cache once `full_bundle` finishes).
   - Checkpoints: SmolLM3-3B full DCP checkpoint (FP32 master weights + AdamW `m, v`) is **~36.9 GB each** × 10 milestones/run = **~370 GB/run** × 8 runs = **~3.0 TB**.
   - Recommended free space on `<STORAGE_ROOT>`: **≥ 4.5–5.0 TB**.
2. **Weights & Biases (W&B)**: Confirm `~/.netrc` or `WANDB_API_KEY` is configured (never commit keys into git or logs), and confirm `entity: dynamic_seq_length`, `project: smollm3-long-context-cpt` (or provide overrides).
3. **Cluster billing / queue**: Confirm preferred Slurm `--account`, `--partition`, `--qos` (if multiple exist), and max concurrent jobs allowed.
4. **Launch priority**: Default order is to validate 1 short smoke run first, then launch **Track 2** (4 runs) + **Track 1** (4 runs), or launch all 8 in parallel if cluster quota permits.

---

## 1. Fixed Experimental Contract (DO NOT ALTER Scientifically)

All mid-training code lives cleanly under `scripts/Mid-training/` (do **not** modify pretraining files outside `scripts/Mid-training/`).

- **Model**: `HuggingFaceTB/SmolLM3-3B-checkpoints`, pinned pre-mid-training revision `stage3-step-4720000` (`20e7817e636d6b1f63cffbee0f384721b1f4bb67`).
- **Dataset**: `princeton-nlp/prolong-data-64K`, pinned revision `1447128c751f0fbc7d2082b2a113a938426a9bba` (all 11 domains, ~31B tokens, packed stream).
- **Random Seed (Fixed)**:
  - Training runtime: `seed: 123` in every YAML (`random`, `numpy`, `torch`, `torch.cuda`, `torch.use_deterministic_algorithms(True)`).
  - Training data order: `--seed 123` in `prepare_prolong_data.py` generates a deterministic `PCG64(123)` global document permutation (`train_order.npy`, SHA-256 verified in `manifest.json`), ensuring all 8 runs see the **exact same globally domain-mixed document stream**.
- **Validation (Fixed 64k)**: Frozen 64k (`sequence_length: 65536`) validation artifact (`--windows 32` for `--full` ≈ 2.1M tokens, evenly stratified across all 11 domains and divisible by 16 GPUs). Logs `validation_metrics/loss_fixed` (at 64k) and `validation_metrics/loss_aligned` (at current training $s_t$).
- **Unified FLOPs Budget & Single-Epoch Guarantee**:
  - `T = 8,000` optimizer steps, $B_{\text{FLOP}} = 735,133,336,892,080,128,000$ ($7.35133 \times 10^{20}$), all 8 runs strictly $\le 29.16\text{B} < 31\text{B}$ tokens ($\le 1.0$ epoch).
  - Exact **10 equal-FLOPs checkpoints** per run at **10%–100%** (`save_step_zero: false`).
- **The 8 Official Runs** (`scripts/Mid-training/configs/*.yaml` + `scripts/Mid-training/schedules/*.json`):
  - **Track 1** (2-stage cosine LR, optimizer reset at step 4,000): `track1_baseline` (RoPE `2e6→5e6`), `track1_sl_only` (`bs=48`, RoPE `5e6`), `track1_joint` (`g=32`, RoPE `5e6`), `track1_fixed_tps` (U-opt, RoPE `5e6`).
  - **Track 2** (1-stage cosine LR, RoPE fixed `5e6`, no optimizer reset): `track2_baseline`, `track2_sl_only`, `track2_joint`, `track2_fixed_tps`.

> **STRICT RULE**: Never modify `start`, `end`, `length`, `batch`, `seed`, `lr_scheduler_mode`, `rope_theta`, `stage_transitions`, `reset_optimizer_on_transition`, `save_step_zero`, `peak_lr`, `betas`, `weight_decay`, or `clip`.
> The **ONLY** performance knobs you may tune during Step 4 are:
> 1. Per-stage `micro_bs` in `scripts/Mid-training/schedules/*.json` (must strictly satisfy `batch % (dp_replicate * dp_shard * micro_bs) == 0`).
> 2. Parallelism (`dp_replicate`, `dp_shard`, `context_parallel_degree`) to match the cluster's GPU topology while keeping `effective_dp = dp_replicate * dp_shard` dividing every stage's `batch` (all batches are multiples of 16; note `48` is NOT divisible by 32, so keep `effective_dp ∈ {8, 16}` unless using `CP`).
> 3. `activation_checkpoint` (`full` vs `selective` on 141GB+ GPUs like H200/B200) **only if** verified OOM-free and faster.

---

## 2. Step-by-Step Execution Plan

### Step 1: Verify Storage & Explore the New Server
1. Check disk space and shared visibility of `<STORAGE_ROOT>`:
   ```bash
   df -h <STORAGE_ROOT>
   mkdir -p <STORAGE_ROOT>/{assets,runs,env,logs}
   ```
   Confirm `<STORAGE_ROOT>` has **≥ 4.5 TB free** (or alert the user immediately if space is tight).
2. Inspect cluster scheduler, partitions, GPUs, limits, and network access:
   ```bash
   # Slurm inspection (adapt if PBS/K8s/bare-metal)
   sinfo -o "%20P %10a %10l %12G %6D %6t %N"
   sacctmgr show assoc where user=$USER format=Account,Partition,QOS,MaxJobs,GrpTRES%40
   squeue -u $USER
   ```
   Record:
   - GPU model & VRAM (e.g., H100 80GB, H200 141GB, B200 192GB, A100 80GB) and GPUs per node (8 vs 4).
   - High-speed interconnect (NVLink / InfiniBand / RoCE) and any required NCCL module/env vars (e.g., `NCCL_IB_DISABLE`, `NCCL_SOCKET_IFNAME`, `NCCL_NET_GDR_LEVEL`).
   - Max job walltime (important: if `< 24–48h`, plan auto-resume from checkpoints).
   - Whether compute nodes have internet access (needed for online W&B; if not, download HF assets on login/transfer node and check W&B proxy/offline sync).
3. Determine target parallelism topology:
   - **Preferred (2 nodes × 8 GPUs = 16 GPUs)**: `dp_replicate: 2, dp_shard: 8, context_parallel_degree: 1` (already configured in all 8 YAMLs; `effective_dp = 16`).
   - **If 4 GPUs/node (4 nodes × 4 GPUs = 16 GPUs)**: `dp_replicate: 4, dp_shard: 4, context_parallel_degree: 1` (keeps FSDP intra-node over NVLink; `effective_dp = 16` still works with all schedules).
   - **If 1 node × 8 GPUs**: `dp_replicate: 1, dp_shard: 8, context_parallel_degree: 1` (`effective_dp = 8` divides every stage's `batch`, though walltime is ~2× longer).

---

### Step 2: Set Up & Verify the Python Environment
1. Check whether an existing PyTorch + TorchTitan environment is available; otherwise create an isolated venv at `<STORAGE_ROOT>/env` matching `pyproject.toml` and `requirements-portable.txt` (requires PyTorch with `flex_attention` + `torch.distributed.checkpoint`, `torchtitan`, `torchdata`, `pyyaml`, `numpy`, `wandb`, `pytest`).
2. Install this repo in editable mode (without overwriting pinned torch) so `torchtitan_dynamic_seq_len` imports cleanly:
   ```bash
   export MIDTRAIN_PYTHON=<STORAGE_ROOT>/env/bin/python
   $MIDTRAIN_PYTHON -m pip install --no-deps -e .
   ```
3. Run fast local sanity checks from the repo root:
   ```bash
   $MIDTRAIN_PYTHON scripts/Mid-training/train_midtrain.py --dry-run \
     --config scripts/Mid-training/configs/*.yaml
   $MIDTRAIN_PYTHON -m pytest -q scripts/Mid-training/tests/test_smollm3_model.py \
     scripts/Mid-training/tests/test_pipeline.py -k "not test_data"
   ```
   All 8 configs must print `"world": 16` (or your matched world size) with exact 10 milestones (`10..100`) and tests must pass.

---

### Step 3: Prepare Assets (Fast Smoke Bundle First, Then Full ProLong-64K Bundle)
Run on a node with HuggingFace internet access (and sufficient CPU/RAM for streaming MDS conversion):

1. **Fast smoke bundle** (~2 GB, takes ~2–5 min; unblocks Step 4 immediately):
   ```bash
   $MIDTRAIN_PYTHON scripts/Mid-training/prepare_prolong_data.py \
     --root <STORAGE_ROOT>/assets \
     --max-shards 1 --windows 16 --seed 123 --name smoke_bundle
   ```
   *(Uses `--windows 16` so 16-GPU smoke validation has 1 real 64k sequence per rank.)*

2. **Full ProLong-64K production bundle** (all 11 domains, ~148.6 GB raw download → ~165 GB packed bundle; run in background/tmux/transfer job while doing Step 4):
   ```bash
   $MIDTRAIN_PYTHON scripts/Mid-training/prepare_prolong_data.py \
     --root <STORAGE_ROOT>/assets \
     --full --windows 32 --seed 123 --name full_bundle
   ```
   Verify after completion:
   - `<STORAGE_ROOT>/assets/full_bundle/data/manifest.json` has `"complete": true`, `"shuffle_seed": 123`, and `"document_orders": {"train": {"path": "train_order.npy", ...}}`.
   - `<STORAGE_ROOT>/assets/full_bundle/validation/manifest.json` has `"sequence_length": 65536` and `"num_sequences": 32`.
   - `<STORAGE_ROOT>/assets/full_bundle/data/verification.json` has `"passed": true`.
   - *(Optional)* Once `full_bundle` is verified, you may delete `<STORAGE_ROOT>/assets/mds/` to reclaim ~149 GB.

---

### Step 4: Smoke Tests & Hardware-Specific `micro_bs` / MFU Probing on Target GPUs

Current per-stage `micro_bs` defaults in `scripts/Mid-training/schedules/*.json` were calibrated conservatively for **H100 80GB (`dp_shard=8`, `activation_checkpoint: full`)** targeting `~55–66 GiB` reserved VRAM. **On the new server, probe whether larger `micro_bs` (or `selective` AC on 141GB+ GPUs) can safely increase MFU.**

#### 4.1 Baseline Smoke & Multi-Node Connectivity Check (Using `smoke_bundle`)
1. Adapt `scripts/Mid-training/cluster/train_multi_hsdp16.sbatch` (or create a cluster-specific copy) with the server's `--partition`, `--account`, `--qos`, `--gpus-per-node`, `MIDTRAIN_PYTHON`, and any required NCCL env vars.
2. Run a **5-step smoke test** (`--stop 5`) of `track1_baseline.yaml` on the target multi-node topology (2×8 GPUs) using `--bundle <STORAGE_ROOT>/assets/smoke_bundle --wandb online`:
   - Confirm NCCL rendezvous, 2D HSDP initialization, FlexAttention Triton compile, step-5 64k validation (`seq_len_fixed == 65536`), and online W&B logging all succeed.
   - Record `step_seconds`, `tokens_per_second`, `mfu`, `max_memory_allocated_gib`, and `max_memory_reserved_gib` from `<output>/metrics.jsonl`.

#### 4.2 Systematic `micro_bs` & AC Exploration for Maximum Safe MFU
Test candidate `(s, micro_bs, ac)` upgrades with short 3–5 step runs (`--stop 5 --wandb disabled --replay`) on the target GPUs. **Safety rule**: Only adopt an upgrade if:
- Peak `max_memory_reserved_gib <= 0.90 * GPU_VRAM_GiB` (leaving ≥ 10% headroom for allocator fragmentation & validation), AND
- Steady-state `tokens_per_second` / `mfu` (measured on steps 2–5, excluding step-1 Triton compile) strictly improves.

**Priority candidate stages to test (`effective_dp = 16`)**:

| Schedule & Stage | `(s, global_bs)` | `pg = bs/16` | Default `micro_bs` (`acc`) | Upgrade Candidates to Probe | Fallback if OOM |
|---|---|---:|---|---|---|
| `track1_sl_only` Stage 2 | `(57344, 48)` | 3 | `1` (`acc=3`) | **`3`** (`acc=1`, ~68.5G on H100) | keep `1` |
| `track1_sl_only` & `track2_sl_only` Stage 3 | `(65536, 48)` | 3 | `1` (`acc=3`) | **`3`** (`acc=1`, ~76G on H100; easy on H200) | keep `1` |
| `track1_joint` Stage 1 | `(8192, 320)` | 20 | `20` (`acc=1`) | already `acc=1` (test OOM safety on H100!) | **`10`** (`acc=2`) |
| `track1_joint` Stage 2 | `(10240, 544)` | 34 | `2` (`acc=17`) | **`17`** (`acc=2`, ~69G on H100), **`34`** (`acc=1` on H200) | keep `2` |
| `track2_joint` Stage 1 | `(8192, 480)` | 30 | `15` (`acc=2`) | **`30`** (`acc=1`, easy on H200) | `10` (`acc=3`) |
| `track2_joint` Stage 2 | `(26624, 96)` | 6 | `6` (`acc=1`) | already `acc=1` (test OOM safety on H100!) | **`3`** (`acc=2`) |
| All `s=65536, bs=32` stages | `(65536, 32)` | 2 | `2` (`acc=1`) | already `acc=1`; on **H200/B200** also test `activation_checkpoint: selective` | **`1`** (`acc=2`) |

> **Note**: Stages that already have `acc = 1` (`micro_bs == bs // dp`) cannot increase `micro_bs` further — on 141GB+ GPUs (H200/B200), the way to push MFU higher on `acc=1` stages is switching `activation_checkpoint: full` → `selective`! Verify `selective` at the peak-memory stage (`s=65536, micro_bs=2` and `micro_bs=3`) before enabling it globally.

#### 4.3 Checkpoint Save & Resume Smoke Verification
Before launching 8,000-step jobs, run a quick 2-node checkpoint save + `--resume` test (e.g., temporarily copy one config with a short schedule or verify resuming from a saved step) to confirm DCP saves cleanly to `<STORAGE_ROOT>/runs/` and restores cleanly without filesystem/permission issues.

#### 4.4 Lock Final Tuned `micro_bs` & Re-Validate All 8 Configs
1. Update **only** `"micro_bs"` in `scripts/Mid-training/schedules/*.json` (and `activation_checkpoint` in `scripts/Mid-training/configs/*.yaml` if `selective` was verified faster & safe).
2. Re-run dry-run validation across all 8 configs:
   ```bash
   $MIDTRAIN_PYTHON scripts/Mid-training/train_midtrain.py --dry-run \
     --config scripts/Mid-training/configs/*.yaml
   ```
3. Report a short **Pre-Launch Probe Summary Table** (measured VRAM, step time, MFU, projected walltime per 8,000-step run, and chosen `micro_bs` / AC) to the user before or right as formal jobs are submitted.

---

### Step 5: Launch All 8 Formal Training Runs
Once `full_bundle` is verified and Step 4 passes:

1. Use clean, uniform output directories under `<STORAGE_ROOT>/runs/`:
   - `track1_baseline`, `track1_sl_only`, `track1_joint`, `track1_fixed_tps`
   - `track2_baseline`, `track2_sl_only`, `track2_joint`, `track2_fixed_tps`
2. Launch command template (using your server-adapted sbatch):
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
3. **If cluster max walltime < projected single-run time**:
   - Check the latest completed checkpoint in `<STORAGE_ROOT>/runs/<run>/checkpoints/step-*` (verified by existence of `progress_milestone.json`) and resume via:
     ```bash
     ... --bundle "<STORAGE_ROOT>/assets/full_bundle" \
         --resume "<STORAGE_ROOT>/runs/<run>/checkpoints/step-<LATEST>"
     ```
   - *(Tip: Use Slurm `--dependency=afterany:<jobid>` or a lightweight auto-resubmit wrapper if desired.)*

---

### Step 6: Monitoring & Completion Checklist
Track each of the 8 runs until completion and verify every item below before declaring done:

- [ ] All 8 runs reached `step == 8000` in `<STORAGE_ROOT>/runs/<run>/metrics.jsonl` with zero NaN/Inf.
- [ ] Every run saved **exact 10 checkpoints** (`10%..100%` FLOPs milestones) under `<STORAGE_ROOT>/runs/<run>/checkpoints/step-*/` with valid `progress_milestone.json`, `.metadata`, and non-empty `*.distcp` files.
- [ ] Every run logged `validation_metrics/loss_fixed` (`seq_len_fixed == 65536`) and `validation_metrics/loss_aligned` to W&B (`dynamic_seq_length/smollm3-long-context-cpt`) at every 400 steps and step 8,000.
- [ ] Produce a final summary table comparing all 8 runs: final `loss_fixed` (64k), final `loss_aligned`, total tokens consumed, FLOPs utilization %, average MFU, total wall-clock hours, and W&B run URLs.
