"""Single-writer integrity checks, task scores, and schedule comparisons."""

import argparse
import csv
import io
import json
import statistics
from pathlib import Path

from common import (
    MODEL,
    RULER_LENGTHS,
    RULER_TASKS_13,
    atomic,
    read_json,
    validate_selection,
    write_json,
)
from results import read_unit, unit_dir, units

FIELDS = [
    "tag",
    "schedule_name",
    "run_name",
    "ckpt_format",
    "ckpt_path",
    "step",
    "percent",
    "rope_theta",
]
REFERENCE = {32768: 76.35, 65536: 67.85}


def write_csv(path, rows, fields):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buffer.getvalue())


def final_rows(rows):
    """Choose the last tag once per schedule, independently of length and score."""
    schedules = {}
    for row in rows:
        tags = schedules.setdefault(row["schedule_name"], {})
        progress = tuple(
            float(row[k]) if row[k] not in ("", None) else -1 for k in ("step", "percent")
        )
        if tags.setdefault(row["tag"], progress) != progress:
            raise ValueError(f"Inconsistent progress for {row['tag']}")
    final = {}
    for name, tags in schedules.items():
        latest = max(tags.values())
        matches = [tag for tag, progress in tags.items() if progress == latest]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous final checkpoint for {name}. Use distinct schedule names.")
        final[name] = matches[0]
    return [row for row in rows if row["tag"] == final[row["schedule_name"]]]


def check_nvidia(root, tag, length, scores):
    folder = unit_dir(root, tag, length) / "ruler_format"
    path = folder / ("summary.csv" if len(scores) > 1 else f"summary-{next(iter(scores))}.csv")
    with path.open() as stream:
        _, tasks, values, _ = list(csv.reader(stream))
    official = dict(zip(tasks[1:], map(float, values[1:]), strict=True))
    if scores != official:
        raise ValueError(f"NVIDIA score disagreement at {path}: {scores} vs {official}")
    print(f"NVIDIA score match {tag} {length} ({len(scores)} tasks)")


def read_run(path):
    # A plain JSON decoder silently keeps only the last copy of a repeated length.
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"Duplicate run metadata key in {path}")
        return obj

    return json.loads(path.read_text(), object_pairs_hook=unique_keys)


def summarize(root, require_full=False, official=False):
    root = Path(root)
    run = read_run(root / "run_meta.shard0.json")
    lengths = list(map(int, run["data"]))
    validate_selection(lengths, run["tasks"])
    if list(map(str, lengths)) != list(run["data"]):
        raise ValueError("Invalid length keys in run metadata")
    if any(type(d["count"]) is not int or d["count"] < 1 for d in run["data"].values()):
        raise ValueError("Invalid sample count in run metadata")
    expected = units(run)
    n_shards = run["num_shards"]
    expected_n = sum(run["data"][str(n)]["count"] for _, n, _ in expected)
    errors = []
    if require_full and (
        len(run["tags"]) != 1
        or len(run["tasks"]) != len(RULER_TASKS_13)
        or set(run["tasks"]) != set(RULER_TASKS_13)
        or len(lengths) != len(RULER_LENGTHS)
        or set(lengths) != set(RULER_LENGTHS)
        or any(d["count"] != 100 for d in run["data"].values())
    ):
        errors.append(dict(error="Expected one full 52-unit, 5200-prediction verification"))
    infos = {}
    for i in range(n_shards):
        try:
            shard = read_run(root / f"run_meta.shard{i}.json")
            if shard != run or list(shard["data"]) != list(run["data"]):
                raise ValueError("Inconsistent run parameters")
            for tag in {u[0] for u in expected[i::n_shards]}:
                info = read_json(root / "checkpoints" / tag / f"info.shard{i}.json")
                if info["tag"] != tag or infos.setdefault(tag, info) != info:
                    raise ValueError(f"Inconsistent checkpoint metadata for {tag}")
        except (OSError, ValueError, KeyError) as exc:
            errors.append(dict(shard=i, error=str(exc)))
    for tag, info in infos.items():
        write_json(root / "checkpoints" / tag / "info.json", info)
    scores = {}
    good = n_preds = 0
    for tag, length, task in expected:
        key = dict(tag=tag, max_seq_length=length, task=task)
        try:
            meta = read_unit(root, run, infos[tag], length, task)
            n_preds += meta["count"] - len(meta["errors"])
            if meta["errors"]:
                errors.extend({**key, **e} for e in meta["errors"])
                continue
            scores.setdefault((tag, length), {})[task] = meta["score"]
            good += 1
        except (OSError, ValueError, KeyError) as exc:
            errors.append(dict(**key, error=str(exc)))
    rows = []
    for tag in run["tags"]:
        if tag not in infos:
            continue
        for length in map(int, run["data"]):
            row = {k: infos[tag][k] for k in FIELDS}
            row.update(max_seq_length=length, selected_mean=None, mean=None)
            rows.append(row)
            tasks = scores.get((tag, length), {})
            if len(tasks) != len(run["tasks"]):
                continue
            if official:
                try:
                    check_nvidia(root, tag, length, tasks)
                except (OSError, ValueError) as exc:
                    errors.append(dict(tag=tag, max_seq_length=length, error=str(exc)))
            mean = statistics.mean(tasks.values())
            full = set(tasks) == set(RULER_TASKS_13)
            row.update(selected_mean=mean, mean=mean if full else None, **tasks)
    fields = [*FIELDS, "max_seq_length", "mean", "selected_mean", *run["tasks"]]
    # Without all expected tags the last checkpoint cannot be determined safely.
    if set(infos) != set(run["tags"]):
        rows = []
    write_csv(root / "summary.csv", rows, fields)
    finals = final_rows(rows)
    write_csv(root / "final_table.csv", finals, fields)
    complete = not errors and good == len(expected) and n_preds == expected_n
    status = (
        "COMPLETE" if complete else "INCOMPLETE"
    ) + f"  {good}/{len(expected)} units, {n_preds}/{expected_n} unique predictions"
    atomic(root / "errors.jsonl", "".join(json.dumps(e) + "\n" for e in errors))
    lines = ["Schedule | Checkpoint | Length | Score (%)", "--- | --- | ---: | ---:"]
    for r in finals:
        value = "missing" if r["selected_mean"] is None else f"{r['selected_mean']:.2f}"
        lines.append(f"{r['schedule_name']} | {r['tag']} | {r['max_seq_length']} | {value}")
    lines += [
        "",
        f"Final checkpoints by schedule. Each score averages {len(run['tasks'])} equally weighted task scores. "
        "The CSV files give the task breakdown for each completed length.",
    ]
    atomic(root / "final_table.md", "\n".join(lines) + "\n")
    report = ["# RULER evaluation", "", status, "", *lines]
    if complete and official:
        report += ["", "All task scores match NVIDIA evaluate.py."]
    for r in rows:
        length = r["max_seq_length"]
        if r["ckpt_path"] == MODEL and length in REFERENCE and r["mean"] is not None:
            ref = REFERENCE[length]
            report += [
                "",
                f"At {length} tokens the mean is {r['mean']:.4f}%. "
                f"The [model card](https://huggingface.co/{MODEL}) gives {ref:.2f}%. "
                f"The difference is {r['mean'] - ref:+.4f} percentage points.",
            ]
    atomic(root / "report.md", "\n".join(report) + "\n")
    print(status)
    if not complete:
        raise ValueError(f"See {root / 'errors.jsonl'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--require_full", action="store_true")
    p.add_argument("--official", action="store_true")
    a = p.parse_args()
    summarize(a.root, a.require_full, a.official)
