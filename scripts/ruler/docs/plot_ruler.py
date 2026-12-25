"""Plot RULER scores from summary.csv as a 2 x 3 grid.

Rows: eval length (8192, 16384). Columns: LR schedule. Lines: SL schedule.
Usage: python plot_ruler.py [summary.csv] [--task TASK] [--out PNG]
       TASK = mean (default; mean of the tasks) or one task name.
"""
import argparse
import collections
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LR_SCHED = [("cons_lr", "Constant LR"),
            ("warmup_lineardecay_lr", "Warmup + linear decay"),
            ("wsd_lr", "WSD")]
SL_SCHED = [("fixed_4096", "fixed 4096", "#257de0", "o"),
            ("fixed_16384", "fixed 16384", "#f47230", "s"),
            ("staged_5", "staged 5", "#00b894", "^"),
            ("minmax_staged_5", "minmax staged 5", "#f2a600", "D")]
LENGTHS = ["8192", "16384"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=os.path.join(HERE, "summary.csv"))
    ap.add_argument("--task", default="mean")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(HERE, f"ruler_2x3_{a.task}.png")

    rows = list(csv.DictReader(open(a.csv)))
    tasks = sorted({r["task"] for r in rows})
    # (sl, lr, length) -> {tokens: {task: score or None}}
    data = collections.defaultdict(lambda: collections.defaultdict(dict))
    lr_label = {}
    for r in rows:
        name = r["run_name"]
        sl = next(k for k, *_ in SL_SCHED if name.startswith(k + "-"))
        lr = next(k for k, _ in LR_SCHED if f"-{k}-" in name)
        lr_label[(sl, lr)] = name.rsplit("lr_", 1)[-1]
        tok = int(r["nominal_tokens_seen"]) / 1e9
        ok = r["status"] == "ok"
        data[(sl, lr, r["max_seq_length"])][tok][r["task"]] = float(r["score"]) if ok else None

    def value(d):
        if a.task == "mean":
            v = [d.get(t) for t in tasks]
            return None if any(x is None for x in v) else sum(v) / len(v)
        return d.get(a.task)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    failed = []
    for i, L in enumerate(LENGTHS):
        for j, (lr, lr_title) in enumerate(LR_SCHED):
            ax = axes[i, j]
            for sl, sl_label, color, marker in SL_SCHED:
                pts = data.get((sl, lr, L))
                if not pts:
                    continue
                xs = sorted(pts)
                ys = [value(pts[x]) for x in xs]
                for x, y in zip(xs, ys):
                    if y is None and L == LENGTHS[0]:
                        failed.append(f"{sl}/{lr} @ {x:.0f}B")
                ax.plot(xs, [float("nan") if y is None else y for y in ys],
                        color=color, marker=marker, markersize=5, linewidth=2,
                        label=f"{sl_label} (lr {lr_label[(sl, lr)]})")
            ax.grid(color="#e5e5e5", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=8, frameon=False, loc="upper left")
            if i == 0:
                ax.set_title(lr_title, fontsize=12)
            if i == 1:
                ax.set_xlabel("Training tokens (B)")
            if j == 0:
                ax.set_ylabel(f"Eval length {L}\nRULER score (%)")
    what = "mean of " + ", ".join(tasks) if a.task == "mean" else a.task
    fig.suptitle(f"RULER score vs. training tokens, Qwen3 MoE baseline runs ({what})", fontsize=13)
    note = "200 samples per task, greedy decoding."
    if failed:
        note += " Gaps: checkpoint not scored (KV-cache check failed): " + "; ".join(failed) + "."
    fig.text(0.5, 0.005, note, ha="center", fontsize=8, color="#666666", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
