"""Track 2 training matmul FLOPs. JSON entry i includes training steps 0 through i."""

import json
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

LAYERS, DIM, HEADS, HEAD_DIM = 16, 1024, 8, 128
D_ATTN = HEADS * HEAD_DIM
LONG_LAYERS = (0, 4, 11, 15)
SHORT_COUNT = LAYERS - len(LONG_LAYERS)
MLP_DIM = 4 * DIM
ATTN_PROJ_PARAMS = LAYERS * 4 * DIM * D_ATTN
MLP_PARAMS = LAYERS * 2 * DIM * MLP_DIM
LM_HEAD_PARAMS = DIM * 50304
GATE_PARAMS = 16 * ((LAYERS + 10) * HEADS + 3 + 1)  # attention, value, skip, smear
DENSE_PARAMS = ATTN_PROJ_PARAMS + MLP_PARAMS + LM_HEAD_PARAMS + GATE_PARAMS

# Hyperparameters in track2/train_gpt.py:1635 and :1653.
BLOCK_SIZE, TRAIN_MAX_SEQ_LEN, EXTENSION_STEPS = 128, 4096, 40
BATCH_SCHEDULE = (131072, 262144, 393216) + (524288,) * 9
BATCH_EXTENSION = 524288
LONG_SCHEDULE = (3, 7, 11, 13, 15, 17, 19, 21, 23, 23, 23, 23)
FINAL_LONG = 23
# schedules A (rho-based) and B (minimax) of scripts/arms.sh
SCHED_A = "[[0.0,1,3],[0.1668,2,4],[0.25,2,5],[0.5406,3,6],[0.6419,3,7],[0.7106,4,8],[0.7955,5,11],[0.8751,11,27]]"
SCHED_B = "[[0.0,1,3],[0.3598,2,4],[0.5036,3,6],[0.6247,4,8],[0.7251,5,11],[0.8068,7,15],[0.8715,11,22],[0.9211,11,27]]"


def _schedule(step, windows, num_sched, ws_ext_last):
    """Global tokens and short/long windows in blocks, following get_bs and get_ws."""
    if step >= num_sched:
        if windows is not None and ws_ext_last:
            return BATCH_EXTENSION, windows[-1][1], windows[-1][2]
        return BATCH_EXTENSION, FINAL_LONG // 2, FINAL_LONG

    progress = step / num_sched
    tokens = BATCH_SCHEDULE[int(len(BATCH_SCHEDULE) * progress)]
    if windows is None:
        long = LONG_SCHEDULE[int(len(LONG_SCHEDULE) * progress)]
        return tokens, min(11, long // 2), long
    for start, short, long in reversed(windows):
        if start <= progress:
            return tokens, short, long
    raise ValueError("WS_SCHEDULE must cover step zero")


def _mean_keys(blocks):
    """Average min(window, position) for positions 1..TRAIN_MAX_SEQ_LEN."""
    k = min(blocks * BLOCK_SIZE, TRAIN_MAX_SEQ_LEN)
    return k - Fraction(k * (k - 1), 2 * TRAIN_MAX_SEQ_LEN)


def _step_costs(windows, num_sched, ws_ext_last):
    if isinstance(windows, str):
        windows = json.loads(windows)
    for step in range(num_sched + EXTENSION_STEPS):
        tokens, short, long = _schedule(step, windows, num_sched, ws_ext_last)
        keys = SHORT_COUNT * _mean_keys(short) + len(LONG_LAYERS) * _mean_keys(long)
        attention = 3 * 2 * 2 * D_ATTN * tokens * keys  # forward + backward for QK^T and PV
        yield tokens, 6 * DENSE_PARAMS * tokens, attention


def per_step_flops(ws_schedule_json_or_None, num_sched, ws_ext_last) -> list[float]:
    """Global training matmul FLOPs for each scheduled step and all 40 extension steps.

    Count forward plus backward as 3x forward. Charge each dense weight once per
    input token, including the smear gate and one full lm_head shared by all
    prediction targets. Embedding lookups, elementwise ops, optimizer updates,
    warmup and validation are excluded.

    Approximate packed BOS-aligned documents as full 4,096-token segments (the
    training length limit). Actual documents and the final piece of each batch
    can be shorter. Each query at one-based position p attends to min(W, p)
    keys, including itself, with W = 128 times the scheduled block count.
    """
    steps = _step_costs(ws_schedule_json_or_None, num_sched, ws_ext_last)
    return [float(dense + attn) for _, dense, attn in steps]


def main():
    runs = (("base", "record_4700", None, 4700, False),
            ("A", "A_rho_4700", SCHED_A, 4700, True),
            ("B", "B_minimax_4700", SCHED_B, 4700, True),
            ("cut", "record_4600", None, 4600, False))
    cumulative = {}
    print(f"{'run':15} {'steps':>5} {'tokens':>12} {'dense FLOPs':>23} {'attention FLOPs':>23} "
          f"{'total FLOPs':>23} {'ratio to (a)':>12}")
    for key, name, windows, num_sched, ws_ext_last in runs:
        tokens, dense, attention = zip(*_step_costs(windows, num_sched, ws_ext_last))
        costs = accumulate(d + a for d, a in zip(dense, attention))
        cumulative[key] = list(map(float, costs))
        dense_total, attn_total = sum(dense), sum(attention)
        ratio = cumulative[key][-1] / cumulative["base"][-1]
        print(f"{name:15} {len(tokens):5} {sum(tokens):12,} {dense_total:23,} "
              f"{round(attn_total):23,} {round(dense_total + attn_total):23,} {ratio:12.8f}")
    Path(__import__("os").environ.get("FLOPS_OUT", "flops_t2x_cum.json")).write_text(json.dumps(cumulative, indent=2) + "\n")

    src = "train_gpt.py"
    print(f"""
Architecture (zero-based layers, source paths relative to track2/)
{LAYERS} blocks, width {DIM:,}, {HEADS} heads of width {HEAD_DIM}, vocabulary 50,257 ({src}:1706).
All {LAYERS} blocks execute attention and an MLP ({src}:1020, {src}:1022, {src}:1067, {src}:1187).
Long windows on layers {LONG_LAYERS}, short windows on the other {SHORT_COUNT} ({src}:1142).
Q/K/V/O projections use {ATTN_PROJ_PARAMS:,} weights ({src}:941, {src}:969, {src}:989).
Two projections per MLP with hidden width {MLP_DIM:,} use {MLP_PARAMS:,} weights ({src}:995, {src}:1011).
Padding to 50,304 gives {LM_HEAD_PARAMS:,} lm_head weights. All prediction targets share one projection ({src}:1047, {src}:1073, {src}:1205, {src}:1214).
Five 50,304 x {DIM:,} value embedding tables are looked up and reused on layers 0-4 and 11-15 ({src}:1062, {src}:1154, {src}:1157).
16 attention gates, 10 value gates, 3 skip gates and 1 smear gate use {GATE_PARAMS:,} weights ({src}:950, {src}:955, {src}:1049, {src}:1054). Dense total {DENSE_PARAMS:,}.
Global tokens/step follow {BATCH_SCHEDULE} over 12 equal schedule fractions, then {BATCH_EXTENSION:,} during extension ({src}:1335, {src}:1409, {src}:1635).
Record long windows follow {LONG_SCHEDULE} in {BLOCK_SIZE}-token blocks. The short window is min(11, long // 2) ({src}:1430, {src}:1653).
The {EXTENSION_STEPS} extension steps use (11, 23) blocks for the record and (11, 27) for schedules A and B ({src}:1426, {src}:1644, {src}:1657).
The estimate uses full {TRAIN_MAX_SEQ_LEN:,}-token segments. The loader clips at the next BOS, training length and remaining batch space ({src}:1294, {src}:1365, {src}:1640).""")


if __name__ == "__main__":
    main()
