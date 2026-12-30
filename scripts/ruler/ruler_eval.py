"""One shard of greedy RULER inference on HF and Mid-training checkpoints."""

import argparse
import gc
import time
from pathlib import Path

import torch
from common import (
    HF_DATASET_REPO,
    TASKS,
    check_tokenizer,
    checkpoints,
    digest,
    length_error,
    parse_selection,
    prompt_ids,
    tokenizer_fingerprint,
    write_json,
)
from model_loader import load_model
from results import publish, read_unit, units
from ruler_data import content_hash, open_data, rows_for
from transformers import GenerationConfig

GREEDY = dict(
    do_sample=False,
    num_beams=1,
    num_return_sequences=1,
    use_cache=True,
    no_repeat_ngram_size=0,
    repetition_penalty=1.0,
    return_dict_in_generate=False,
    output_scores=False,
)


def generation_tokens(model, tok):
    # Generation overrides can specify multiple stops, even for a single-EOS tokenizer.
    eos = None
    for source in (getattr(model, "generation_config", None), model.config, tok):
        value = getattr(source, "eos_token_id", None)
        if isinstance(value, (list, tuple)):
            if not value:
                continue
            value = list(value)
        if value is not None:
            eos = value
            break
    pad = tok.pad_token_id
    if pad is None:
        pad = getattr(model.config, "pad_token_id", None)
    if pad is None:
        pad = eos[0] if isinstance(eos, list) else eos
    if pad is None:
        pad = 0
    return dict(eos_token_id=eos, pad_token_id=pad)


@torch.inference_mode()
def decode(model, tok, sequences, budget):
    config = GenerationConfig(**GREEDY, **generation_tokens(model, tok), max_new_tokens=budget)
    width = max(map(len, sequences))
    ids = torch.full(
        (len(sequences), width), config.pad_token_id, dtype=torch.long, device=model.device
    )
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        ids[i, -len(seq) :] = torch.as_tensor(seq, device=model.device)
        mask[i, -len(seq) :] = 1
    result = model.generate(
        input_ids=ids,
        attention_mask=mask,
        generation_config=config,
        use_model_defaults=False,
    )
    # A tokenizer may treat both model EOS and post-EOS padding as ordinary words.
    eos = config.eos_token_id
    stops = set(eos) if isinstance(eos, list) else {eos}
    continuations = result[:, width:].tolist()
    for tokens in continuations:
        for i, token in enumerate(tokens):
            if token in stops:
                del tokens[i:]
                break
    return tok.batch_decode(
        continuations, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def predict(model, tok, rows, task, length, limit, batch_size):
    budget = TASKS[task]["tokens_to_generate"]
    results = []
    valid = []
    for row in rows:
        ids = prompt_ids(tok, row)
        error = length_error(len(ids), budget, length, limit)
        record = dict(
            index=row["index"],
            input=row["input"] + row["answer_prefix"],
            outputs=row["outputs"],
            others={},
            pred="",
            prompt_tokens=len(ids),
            error=error,
        )
        results.append(record)
        if error:
            print(f"Skipping {length}/{task}/{row['index']}: {error}", flush=True)
        else:
            valid.append((record, ids))
    valid.sort(key=lambda pair: len(pair[1]))
    batch_size = batch_size or (4 if length <= 8192 else 2 if length <= 16384 else 1)
    i = 0
    while i < len(valid):
        batch = valid[i : i + batch_size]
        try:
            texts = decode(model, tok, [ids for _, ids in batch], budget)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                batch[0][0]["error"] = "CUDA out of memory at batch size one"
                i += 1
            batch_size = max(1, len(batch) // 2)
            print(f"CUDA out of memory at {length}/{task}, batch size now {batch_size}", flush=True)
        else:
            for (record, _), text in zip(batch, texts, strict=True):
                record["pred"] = text
            i += len(batch)
            continue
        gc.collect()
        torch.cuda.empty_cache()
    return results


def evaluate(a):
    infos = checkpoints(a.ckpt_path, a.checkpoint_list)
    sources = open_data(a.seq_lengths, a.tasks, a.dataset_repo, a.data_dirs, a.dataset_revision)
    data = {}
    for length, s in sources.items():
        # Raw generator outputs have no manifest. Freeze their canonical row hashes
        # so every shard and the offline summary agree on the expected inputs.
        if "task_sha256" not in s["meta"]:
            s["meta"]["task_sha256"] = {task: content_hash(rows_for(s, task)) for task in a.tasks}
        count = s["meta"]["num_samples"]
        data[str(length)] = {
            **{k: s[k] for k in ("meta", "repo", "revision", "fingerprint")},
            "folder": str(s["folder"].resolve()),
            "count": min(count, a.limit or count),
        }
    run = dict(
        protocol=3,
        decoding=dict(
            **GenerationConfig(**GREEDY).to_dict(), use_model_defaults=False, trim_at_first_eos=True
        ),
        tags=[i["tag"] for i in infos],
        data=data,
        tasks=list(a.tasks),
        limit=a.limit,
        batch_size=a.batch_size,
        num_shards=a.num_shards,
        strict_tokenizer=a.strict_tokenizer,
        base_config=a.base_config,
        tokenizer=a.tokenizer,
        max_position_embeddings=a.max_position_embeddings,
    )
    write_json(a.out_dir / f"run_meta.shard{a.shard}.json", run)
    work = units(run)[a.shard :: a.num_shards]
    print(f"Shard {a.shard} of {a.num_shards}: {work}", flush=True)
    for ckpt in infos:
        selected = [(length, task) for tag, length, task in work if tag == ckpt["tag"]]
        if not selected:
            continue
        model, tok, info = load_model(
            ckpt["ckpt_path"],
            max(a.seq_lengths),
            a.base_config,
            a.max_position_embeddings,
            a.device,
            torch.float32 if a.device == "cpu" else torch.bfloat16,
            a.tokenizer,
        )
        info["fingerprint"] = tokenizer_fingerprint(tok)
        info["generation_tokens"] = generation_tokens(model, tok)
        for expected in {
            digest(s["fingerprint"]): s["fingerprint"] for s in sources.values()
        }.values():
            check_tokenizer(info["fingerprint"], expected, a.strict_tokenizer)
        write_json(a.out_dir / "checkpoints" / info["tag"] / f"info.shard{a.shard}.json", info)
        for length, task in selected:
            # Validate the entire task against the manifest even for a limited run
            # or a completed unit. Invalid source data must never count as a cache hit.
            rows = rows_for(sources[length], task)[: a.limit]
            try:
                completed = read_unit(a.out_dir, run, info, length, task)
            except (OSError, ValueError, KeyError):
                completed = None
            if completed and not completed["errors"]:
                print(f"Reusing {info['tag']} {length} {task}", flush=True)
                continue
            start = time.monotonic()
            predictions = predict(
                model, tok, rows, task, length, info["max_position_embeddings"], a.batch_size
            )
            elapsed = time.monotonic() - start
            meta = publish(a.out_dir, run, info, length, task, predictions, elapsed)
            print(
                f"{info['tag']} {length} {task}: {meta['score']}%, {len(rows)} rows, "
                f"{len(meta['errors'])} errors, {elapsed:.1f}s",
                flush=True,
            )
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    checkpoints = p.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--ckpt_path")
    checkpoints.add_argument("--checkpoint_list")
    data = p.add_mutually_exclusive_group()
    data.add_argument("--data_dirs", type=Path, nargs="+")
    data.add_argument("--dataset_repo")
    p.add_argument("--dataset_revision")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--base_config")
    p.add_argument("--tokenizer")
    p.add_argument("--max_position_embeddings", type=int)
    p.add_argument("--strict_tokenizer", action="store_true")
    p.add_argument("--limit", type=int, help="First N samples per task for smoke tests")
    p.add_argument("--batch_size", type=int, help="Default 4/2/1/1 at 8k/16k/32k/64k")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    a = parse_selection(p)
    if not a.dataset_repo and not a.data_dirs:
        a.dataset_repo = HF_DATASET_REPO
    if not 0 <= a.shard < a.num_shards or any(
        n is not None and n <= 0 for n in [a.batch_size, a.limit, a.max_position_embeddings]
    ):
        p.error("Invalid shard, length, limit or batch size")
    return a


if __name__ == "__main__":
    evaluate(parse_args())
