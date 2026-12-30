"""Atomic per-task results. A marker commits both prediction streams and their metadata."""

import hashlib
import json
from pathlib import Path

from common import TASKS, atomic, digest, jsonl, read_json, write_json
from metrics import score


def units(run):
    return [
        (tag, int(length), task)
        for tag in run["tags"]
        for length in run["data"]
        for task in run["tasks"]
    ]


def unit_dir(root, tag, length):
    return Path(root) / "checkpoints" / tag / f"seq{length}"


def fingerprint(run, info, length, task):
    data = run["data"][str(length)]
    if run["protocol"] >= 3:
        # Other tasks at this length may change independently.
        meta = dict(data["meta"])
        task_hash = meta.pop("task_sha256")[task]
        data = dict(data, meta=meta, task_content_sha256=task_hash)
    fields = [
        info,
        data,
        task,
        run["limit"],
        run["batch_size"],
        run["protocol"],
    ]
    # Preserve the signature of archived protocol 1 predictions.
    if run["protocol"] >= 2:
        fields.append(decoding(run, info, task))
    return digest(fields)


def decoding(run, info, task):
    return {
        **run["decoding"],
        **info["generation_tokens"],
        "max_new_tokens": TASKS[task]["tokens_to_generate"],
    }


def write_rows(path, rows):
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic(path, text)
    return hashlib.sha256(text.encode()).hexdigest()


def publish(root, run, info, length, task, rows, seconds):
    out = unit_dir(root, info["tag"], length)
    marker = out / f"{task}.DONE"
    marker.unlink(missing_ok=True)
    official = write_rows(out / "ruler_format" / f"{task}.jsonl", rows)
    raw = write_rows(
        out / f"{task}.jsonl", ({k: v for k, v in row.items() if k != "input"} for row in rows)
    )
    errors = [dict(index=r["index"], error=r["error"]) for r in rows if r.get("error")]
    meta = dict(
        info=info,
        max_seq_length=length,
        task=task,
        count=len(rows),
        seconds=seconds,
        errors=errors,
        **TASKS[task],
        score=score(TASKS[task]["metric_name"], rows),
        signature=fingerprint(run, info, length, task),
        raw_sha256=raw,
        official_sha256=official,
    )
    if run["protocol"] >= 2:
        meta["decoding"] = decoding(run, info, task)
    if run["protocol"] >= 3:
        meta["task_content_sha256"] = run["data"][str(length)]["meta"]["task_sha256"][task]
    write_json(out / f"{task}.meta.json", meta)
    atomic(marker, digest(meta) + "\n")
    return meta


def read_unit(root, run, info, length, task):
    out = unit_dir(root, info["tag"], length)
    marker = out / f"{task}.DONE"
    if not marker.is_file():
        raise ValueError("Missing DONE")
    meta = read_json(out / f"{task}.meta.json")
    if (
        marker.read_text().strip() != digest(meta)
        or meta["info"] != info
        or meta["signature"] != fingerprint(run, info, length, task)
        or (run["protocol"] >= 2 and meta["decoding"] != decoding(run, info, task))
        or (
            run["protocol"] >= 3
            and meta.get("task_content_sha256")
            != run["data"][str(length)]["meta"]["task_sha256"][task]
        )
    ):
        raise ValueError("Stale or incomplete marker")
    path = out / f"{task}.jsonl"
    for file, key in [(path, "raw_sha256"), (out / "ruler_format" / path.name, "official_sha256")]:
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != meta[key]:
                raise ValueError(f"Corrupt predictions in {file}")
    rows = list(jsonl(path))
    n = run["data"][str(length)]["count"]
    if meta["count"] != n or [r["index"] for r in rows] != list(range(n)):
        raise ValueError(f"Expected {n} ordered, unique predictions")
    if meta["score"] != score(TASKS[task]["metric_name"], rows):
        raise ValueError("Inconsistent task score")
    return meta
