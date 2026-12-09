"""Track 1 training matmul FLOPs. JSON entry i includes training steps 0 through i."""

import json
import sys
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import os
# Code tree with the window-schedule patch (setup.sh makes $WORK/cand); T1_CODE_DIR overrides.
WS = Path(os.environ.get("T1_CODE_DIR") or os.path.join(os.environ.get("WORK", "."), "cand"))
with patch.object(sys, "path", [str(WS), *sys.path]), patch.object(sys, "dont_write_bytecode", True):
    from track_1_short import config, schedule

DIM, HEADS = 768, 6
# Sum QK and V widths separately charged by QK^T and PV, across heads and layers.
SHORT_QK_PLUS_V = HEADS * (3 * (64 + 128) + 2 * (64 + 64))
LONG_QK_PLUS_V = HEADS * 2 * (128 + 128)
ATTN_PROJ_PARAMS = 2 * DIM * (SHORT_QK_PLUS_V + LONG_QK_PLUS_V)  # Q,K and V,O
MLP_PARAMS = 11 * 2 * DIM * 2816
LM_HEAD_PARAMS = DIM * 50304
MUDD_PARAMS = 64 * (2 * DIM + 14 + 10 + 10 * 12)  # last layer and grouped post-loop mix
GATE_PARAMS = 64 * (2 * DIM + 23 + 13) + 3 * 12 * HEADS + 12  # MUDD, value, smear
DENSE_PARAMS = ATTN_PROJ_PARAMS + MLP_PARAMS + LM_HEAD_PARAMS + MUDD_PARAMS + GATE_PARAMS

CANDIDATE = "[[0.0,1,3],[0.268,2,4],[0.4338,2,5],[0.6189,3,7],[0.7596,4,9],[0.8015,6,13],[0.8191,6,20]]"
_schedule_lock = Lock()


def _training_schedule(windows, iterations):
    if isinstance(windows, str):
        windows = json.loads(windows)
    # The native constructor reads its module global once to build its per-step table.
    with _schedule_lock, patch.object(schedule, "WINDOW_SCHEDULE", windows):
        return schedule.TrainingSchedule(
            config.TRAINING_STAGES, iterations, config.Hyperparameters().num_extension_iterations,
            device="cpu", cooldown_frac=config.LR_COOLDOWN_FRAC,
            split_embed_stage=config.SPLIT_EMBED_STAGE, ws_post_yarn_ext=config.WS_POST_YARN_EXT,
        )


def _mean_keys(window, length):
    """Average min(window, position) for positions 1..length, including the query itself."""
    k = min(window, length)
    return k - Fraction(k * (k - 1), 2 * length)


def _step_costs(windows, iterations):
    run = _training_schedule(windows, iterations)
    for step in range(run.total_steps):
        stage, _ = run.lookup(step)
        length = min(stage.train_max_seq_len, config.VIRTUAL_SEQ_CAP)
        short, long = run.window_sizes(step)
        short_keys = _mean_keys(short * config.BLOCK_SIZE, length)
        long_keys = _mean_keys(long * config.BLOCK_SIZE, length)
        tokens = stage.batch_size
        attention = 6 * tokens * (SHORT_QK_PLUS_V * short_keys + LONG_QK_PLUS_V * long_keys)
        yield tokens, 6 * tokens * DENSE_PARAMS, attention


def per_step_flops(window_schedule_json_or_None, num_scheduled_iterations) -> list[float]:
    """Global forward + backward FLOPs for each training step, including growth and extension.

    Charge the full padded lm_head even during sampled softmax. Ignore document boundaries:
    every segment has length min(train_max_seq_len, VIRTUAL_SEQ_CAP). All heads, including
    paired heads, use the same original-token position bound for their assigned window.
    """
    steps = _step_costs(window_schedule_json_or_None, num_scheduled_iterations)
    return [float(dense + attn) for _, dense, attn in steps]


def main():
    runs = (("base", "baseline_1122", None, 1122), ("cand", "candidate_1103", CANDIDATE, 1103),
            ("cut", "baseline_1103", None, 1103))
    cumulative = {}
    print(f"{'run':15} {'steps':>5} {'tokens':>12} {'dense FLOPs':>23} {'attention FLOPs':>23} "
          f"{'total FLOPs':>23} {'ratio to (a)':>12}")
    for key, name, windows, iterations in runs:
        tokens, dense, attention = zip(*_step_costs(windows, iterations))
        costs = accumulate(d + a for d, a in zip(dense, attention))
        cumulative[key] = list(map(float, costs))
        dense_total, attn_total = sum(dense), sum(attention)
        ratio = cumulative[key][-1] / cumulative["base"][-1]
        print(f"{name:15} {len(tokens):5} {sum(tokens):12,} {dense_total:23,} "
              f"{round(attn_total):23,} {round(dense_total + attn_total):23,} {ratio:12.8f}")
    Path(os.environ.get("FLOPS_OUT", "flops_t1_cum.json")).write_text(json.dumps(cumulative, indent=2) + "\n")

    gpt = "track_1_short/model/gpt.py"
    print(f"""
Architecture (zero-based layers, source paths relative to the Track 1 code tree)
11 layers, width 768, 6 heads, base head width 128, vocabulary 50,257 (train_gpt.py:150).
Short layers 0/2/5 have QK/V widths 64/128, short 1/8 have 64/64, long 3/10 have 128/128 ({gpt}:544).
Layers 4/6/7/9 skip attention. The active Q/K/V/O projections use {ATTN_PROJ_PARAMS:,} weights ({gpt}:33, {gpt}:505).
11 active MLPs of width 2,816 use {MLP_PARAMS:,} weights. Layer 7 skips its MLP and layer 8 runs two ({gpt}:93, {gpt}:103).
Padding the output vocabulary to 50,304 gives {LM_HEAD_PARAMS:,} lm_head weights ({gpt}:156, {gpt}:174).
Full head counted at every step, including sampled-softmax stages (track_1_short/sampled_softmax.py:20).
Value embeddings on 1/2/8/10 are four 50,304 x 768 lookups ({gpt}:70, {gpt}:220, {gpt}:603).
MUDD uses two 64-wide projections with 14 and 10 outputs, plus 12 deltas per post-loop output.
These use {MUDD_PARAMS:,} weights ({gpt}:96, {gpt}:388, {gpt}:422, {gpt}:762).
MUDD, value and smear gates use {GATE_PARAMS:,} weights ({gpt}:431, {gpt}:227, {gpt}:342). Dense total {DENSE_PARAMS:,}.
128 tokens/block, segment cap 2,560, 52 growth + 20 extension steps (track_1_short/config.py:27, track_1_short/config.py:59).
Stage (global tokens/step, document limit, short/long blocks), from track_1_short/config.py:75""")
    print([(s.batch_size, s.train_max_seq_len, s.window_sizes) for s in config.TRAINING_STAGES])


if __name__ == "__main__":
    main()
