"""Same schema, sample order and integrity checks for local JSONL and Hub Parquet."""

import hashlib
import json
from pathlib import Path

from common import TASKS, jsonl, read_json, validate_selection


def content_hash(rows):
    sha = hashlib.sha256()
    for row in rows:
        sha.update((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode())
    return sha.hexdigest()


def local_rows(folder, task, length):
    return jsonl_rows(folder / task / "validation.jsonl", task, length)


def jsonl_rows(path, task, length):
    defaults = dict(task=task, max_seq_length=length, **TASKS[task])
    for i, r in enumerate(jsonl(path)):
        if not isinstance(r, dict):
            raise ValueError(f"Invalid sample at {length}/{task}/{i}")
        # Keep explicit metadata so validation catches conflicts in local files too.
        yield {
            **{k: r.get(k, v) for k, v in defaults.items()},
            **{k: r.get(k) for k in ("index", "input", "outputs", "answer_prefix", "length")},
        }


def validate_rows(rows, task, meta):
    length = meta["max_seq_length"]
    if len(rows) != meta["num_samples"]:
        raise ValueError(f"Wrong row count at {length}/{task}")
    for i, r in enumerate(rows):
        if (
            not isinstance(r, dict)
            or any(
                type(r.get(k)) is not int
                for k in ("index", "length", "max_seq_length", "tokens_to_generate")
            )
            or r["index"] != i
            or r.get("task") != task
            or r["max_seq_length"] != length
            or any(r.get(k) != v for k, v in TASKS[task].items())
            or not isinstance(r.get("outputs"), list)
            or not r["outputs"]
            or not all(isinstance(x, str) and x for x in r["outputs"])
            or (task == "fwe" and (len(r["outputs"]) != 3 or len(set(r["outputs"])) != 3))
            or any(not isinstance(r.get(k), str) or not r[k] for k in ("input", "answer_prefix"))
            or not r["tokens_to_generate"] < r["length"] <= length - meta["bos_reserved"]
        ):
            raise ValueError(f"Invalid sample at {length}/{task}/{i}")
    if "task_sha256" in meta and meta["task_sha256"][task] != content_hash(rows):
        raise ValueError(f"Content hash mismatch at {length}/{task}")


def open_data(lengths, tasks, repo=None, dirs=None, revision=None):
    validate_selection(lengths, tasks)
    if dirs:
        folders = {}
        for path in map(Path, dirs):
            if (path / "data_meta.json").exists():
                folders[read_json(path / "data_meta.json")["max_seq_length"]] = path
            else:
                folders.update(
                    {n: path / f"seq{n}" for n in lengths if (path / f"seq{n}").exists()}
                )
    sources = {}
    for length in lengths:
        if dirs:
            folder = folders[length]
        else:
            from huggingface_hub import hf_hub_download

            for file in ["data_meta.json", "tokenizer_fingerprint.json", "validation.parquet"]:
                downloaded = hf_hub_download(
                    repo, f"seq{length}/{file}", repo_type="dataset", revision=revision
                )
                folder = Path(downloaded).parent
                # Freeze subsequent files/configurations at the same Hub commit.
                revision = folder.parent.name
        meta = read_json(folder / "data_meta.json")
        validate_selection([meta["max_seq_length"]], meta["tasks"])
        if (
            meta["max_seq_length"] != length
            or type(meta["num_samples"]) is not int
            or meta["num_samples"] < 1
            or not set(tasks) <= set(meta["tasks"])
        ):
            raise ValueError(f"Incompatible configuration at {folder}")
        sources[length] = dict(
            folder=folder,
            meta=meta,
            repo=repo,
            revision=revision,
            fingerprint=read_json(folder / "tokenizer_fingerprint.json"),
        )
    return sources


def rows_for(source, task):
    meta = source["meta"]
    if source["repo"] or (source["folder"] / "validation.parquet").is_file():
        import pyarrow.parquet as pq

        rows = pq.read_table(
            source["folder"] / "validation.parquet", filters=[("task", "=", task)]
        ).to_pylist()
    else:
        rows = list(local_rows(source["folder"], task, meta["max_seq_length"]))
    validate_rows(rows, task, meta)
    return rows
