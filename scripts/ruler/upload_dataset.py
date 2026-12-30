"""Verify staged RULER splits before publishing, then check the public copy."""

import argparse
import shutil
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from common import (
    HF_DATASET_REPO,
    RULER_TASKS_13,
    parse_selection,
    read_json,
    validate_selection,
    write_json,
)
from huggingface_hub import HfApi
from ruler_data import content_hash, local_rows, validate_rows


def package(data, stage, lengths, repo_id, tasks=None):
    validate_selection(lengths, tasks if tasks is not None else RULER_TASKS_13)
    configs = []
    settings = []
    for length in lengths:
        name = f"seq{length}"
        src = data / name
        dst = stage / name
        meta = read_json(src / "data_meta.json")
        validate_selection([meta["max_seq_length"]], meta["tasks"])
        if length != meta["max_seq_length"]:
            raise ValueError(f"Mislabeled length in {src}")
        if type(meta["num_samples"]) is not int or meta["num_samples"] < 1:
            raise ValueError(f"Invalid sample count in {src}")
        if tasks is not None:
            if not set(tasks) <= set(meta["tasks"]):
                raise ValueError(f"Missing requested tasks in {src}")
            meta["tasks"] = list(tasks)
        dst.mkdir()
        settings.append(
            f"* `{name}` uses `{meta['tokenizer']}`, seed {meta['random_seed']}, "
            f"{len(meta['tasks'])} tasks and {meta['num_samples']} examples per task."
        )
        hashes = {}
        with ExitStack() as stack:
            for i, task in enumerate(meta["tasks"]):
                rows = list(local_rows(src, task, length))
                # With unique task names, enforcing exact indices 0..n-1 for
                # each task also guarantees unique (task, index) keys.
                validate_rows(rows, task, meta)
                hashes[task] = content_hash(rows)
                table = pa.Table.from_pylist(rows)
                if i == 0:
                    writer = stack.enter_context(
                        pq.ParquetWriter(
                            dst / "validation.parquet", table.schema, compression="zstd"
                        )
                    )
                writer.write_table(table)
        meta["task_sha256"] = hashes
        write_json(dst / "data_meta.json", meta)
        for file in ["tokenizer_fingerprint.json", "haystack_sha256.txt"]:
            shutil.copyfile(src / file, dst / file)
        configs.append(
            dict(
                config_name=name,
                data_files=[dict(split="validation", path=f"{name}/validation.parquet")],
            )
        )
        print(f"Packaged {name} with {len(hashes)} tasks")
    header = yaml.safe_dump(
        dict(configs=configs, language=["en"], tags=["ruler", "evaluation", "long-context"]),
        sort_keys=False,
    )
    card = f"""# RULER validation prompts

Each configuration contains one validation split. Its name gives the context budget in tokens.
The base template includes an answer prefix. Concatenate `input` and `answer_prefix` without a separator,
then decode at most `tokens_to_generate` tokens. The `length` column includes the output budget
and excludes the optional beginning-of-sequence token. Use `outputs` as the references.

```python
from datasets import load_dataset
data = load_dataset("{repo_id}", "{configs[0]["config_name"]}", split="validation")
```

## Generation and scoring

[NVIDIA RULER](https://github.com/NVIDIA/RULER/tree/{meta["ruler_commit"]}) supplies the synthetic
tasks, templates and metrics. Each folder includes the generator settings, tokenizer fingerprint,
source hashes and SHA-256 digests of the task rows.

{chr(10).join(settings)}

Use greedy generation. Score the fraction of reference strings present per sample for retrieval,
tracking and word tasks. Score any matching answer for question answering. Average task scores equally.

## Source materials

The contexts draw on [Paul Graham essays](https://www.paulgraham.com/articles.html),
[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) and
[HotpotQA](https://hotpotqa.github.io/). The original authors retain rights to their material.
Use these prompts for evaluation. Training on the prompts can contaminate benchmark results.
"""
    (stage / "README.md").write_text("---\n" + header + "---\n" + card)


def verify(repo, revision, stage, lengths, local=False):
    # Datasets can reuse split sizes from another export with the same basename,
    # even with force_redownload. Keep the verification cache outside the upload.
    with tempfile.TemporaryDirectory(dir=stage.parent) as cache:
        _verify_splits(repo, revision, stage, lengths, local, cache)


def _verify_splits(repo, revision, stage, lengths, local, cache):
    from datasets import load_dataset
    from ruler_data import open_data, rows_for

    for length in lengths:
        name = f"seq{length}"
        folder = stage / name
        meta = read_json(folder / "data_meta.json")
        validate_selection([length], meta["tasks"])
        split = load_dataset(
            str(stage) if local else repo,
            name,
            split="validation",
            revision=revision,
            token=False,
            download_mode="force_redownload",
            cache_dir=cache,
        )
        counts = Counter(split["task"])
        expected = {task: meta["num_samples"] for task in meta["tasks"]}
        if counts != expected or len(split) != sum(expected.values()):
            raise ValueError(f"Incorrect task distribution {counts}")
        if len(set(zip(split["task"], split["index"], strict=True))) != len(split):
            raise ValueError(f"Duplicate (task, index) in {name}")
        source_args = dict(dirs=[stage]) if local else dict(repo=repo, revision=revision)
        remote = open_data([length], meta["tasks"], **source_args)[length]
        if remote["meta"] != meta or remote["fingerprint"] != read_json(
            folder / "tokenizer_fingerprint.json"
        ):
            raise ValueError(f"Metadata differs for {name}")
        start = 0
        for task, n in expected.items():
            rows = list(split.select(range(start, start + n)))
            validate_rows(rows, task, meta)
            rows_for(remote, task)
            print(name, task, n, meta["task_sha256"][task])
            start += n
        label = "LOCAL" if local else "PUBLIC"
        print(f"{label} VERIFIED {name} {len(split)} rows {dict(counts)} sha256 OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--repo_id", default=HF_DATASET_REPO)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify_only", action="store_true")
    action.add_argument(
        "--package_only",
        type=Path,
        help="Write and round-trip a local HF dataset without publishing",
    )
    a = parse_selection(parser, default_tasks=None)
    with ExitStack() as stack:
        if a.package_only:
            stage = a.package_only.resolve()
        else:
            temp = stack.enter_context(tempfile.TemporaryDirectory(dir=a.data.parent))
            stage = Path(temp) / "dataset"
        stage.mkdir(parents=True, exist_ok=False)
        package(a.data, stage, a.seq_lengths, a.repo_id, a.tasks)
        verify(a.repo_id, None, stage, a.seq_lengths, local=True)
        if a.package_only:
            return
        api = HfApi()
        if not a.verify_only:
            api.create_repo(a.repo_id, repo_type="dataset", private=False, exist_ok=True)
            api.upload_folder(
                repo_id=a.repo_id,
                folder_path=stage,
                repo_type="dataset",
                commit_message="Add validated RULER prompts and per-task checksums",
            )
        info = api.dataset_info(a.repo_id, token=False)
        if info.private:
            raise RuntimeError("Expected a public dataset")
        print(f"https://huggingface.co/datasets/{a.repo_id} revision {info.sha}", flush=True)
        verify(a.repo_id, info.sha, stage, a.seq_lengths)


if __name__ == "__main__":
    main()
