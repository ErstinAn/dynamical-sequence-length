"""Evaluate TorchTitan checkpoints on fixed RULER data (one or more sequence lengths).

Per checkpoint: check the training tokenizer, build the model from the run's own config builder,
load the DCP weights, check the KV cache against the model's own forward pass, then decode greedily
on every data folder and task. Results go to <out_dir>/checkpoints/<tag>/. A finished checkpoint
has a DONE file and is skipped on a rerun. Run `summarize.py` afterwards to merge the results.

Decoding is greedy (argmax, RULER's TEMPERATURE=0.0). The prompt is BOS + input + answer_prefix,
as in RULER's HF path. Output stops at EOS or at RULER's tokens_to_generate for the task.
Scores use the metric functions in the RULER checkout (eval/synthetic/constants.py).

Several GPUs: start one process per GPU with --shard i --num_shards N (see run_eval.sbatch).
"""

import argparse
import datetime as dt
import gc
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_TASKS,
    REPO,
    Tokenizer,
    build_trainer_config,
    check_checkpoint_tokenizer,
    checkpoint_tag,
    dcp_metadata,
    fingerprint_diff,
    postprocess_pred,
    read_checkpoint_list,
    read_train_state,
    ruler_task_configs,
    run_dir_of,
    step_of,
    tokenizer_fingerprint,
)

KV_CHECK_TOLERANCE = 1.0  # max |logit difference| allowed between cached and full forward


def load_data_dir(data_dir, tasks, configs, tokenizer, expected_fp):
    """Read and check one data folder made by prepare_data.sh. Raise on any problem."""
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "data_meta.json").read_text())
    fp_file = data_dir / "tokenizer_fingerprint.json"
    diff = fingerprint_diff(json.loads(fp_file.read_text()), expected_fp)
    if diff:
        raise ValueError(f"data in {data_dir} was built with another tokenizer: {diff}")
    max_len, num = meta["max_seq_length"], meta["num_samples"]
    data, problems = {}, []
    for task in tasks:
        rows = [json.loads(line) for line in (data_dir / task / "validation.jsonl").read_text()
                .splitlines() if line.strip()]
        if len(rows) != num:
            problems.append(f"{task}: {len(rows)} rows, expected {num}")
        max_new = configs[task]["tokens_to_generate"]
        for row in rows:
            for key in ("index", "input", "outputs", "answer_prefix"):
                if key not in row or row[key] in (None, "", []):
                    problems.append(f"{task}/{row.get('index')}: missing {key}")
            if not all(isinstance(o, str) and o for o in row.get("outputs", [])):
                problems.append(f"{task}/{row.get('index')}: bad outputs {row.get('outputs')}")
            row["prompt_ids"] = tokenizer.prompt_ids(row["input"] + row["answer_prefix"])
            if len(row["prompt_ids"]) + max_new > max_len:
                problems.append(f"{task}/{row['index']}: {len(row['prompt_ids']) + max_new} > {max_len}")
        if len({r["index"] for r in rows}) != len(rows):
            problems.append(f"{task}: duplicate index")
        data[task] = rows
    if problems:
        raise ValueError(f"data check failed in {data_dir}:\n" + "\n".join(problems[:50]))
    for task, rows in data.items():
        lens = [len(r["prompt_ids"]) for r in rows]
        print(f"[data] seq{max_len} {task}: {len(rows)} rows, prompt tokens {min(lens)}-{max(lens)}, "
              f"max_new {configs[task]['tokens_to_generate']}, "
              f"max total {max(lens) + configs[task]['tokens_to_generate']}", flush=True)
    return {"dir": str(data_dir), "max_seq_length": max_len, "num_samples": num, "meta": meta,
            "tasks": data}


def build_model(checkpoint, device, max_len):
    """Build the model from the run's config builder and load the DCP weights."""
    import torch.distributed.checkpoint as dcp

    trainer_config, builder = build_trainer_config(checkpoint)
    config = trainer_config.model_spec.model
    for layer in config.layers:  # the RoPE table must cover the eval length
        rope = getattr(getattr(layer, "attention", None), "rope", None)
        if rope is not None and rope.max_seq_len < max_len:
            if trainer_config.model_spec.flavor == "portable":
                raise ValueError(f"Evaluation length {max_len} exceeds model context {rope.max_seq_len}")
            rope.max_seq_len = max_len
    with torch.device("meta"):
        model = config.build()
    model.to_empty(device=device)
    with torch.no_grad():
        model.init_states(buffer_device=device)
    state = model.state_dict()
    saved = dcp_metadata(checkpoint)
    missing = [key for key in state if key not in saved]
    if missing:
        raise KeyError(f"checkpoint lacks {len(missing)} model keys, e.g. {missing[:3]}")
    dcp.load(state, storage_reader=dcp.FileSystemReader(str(checkpoint)),
             planner=dcp.DefaultLoadPlanner(allow_partial_load=True))
    model.load_state_dict(state)
    if getattr(model, "enable_weight_tying", False) and not torch.equal(
            model.tok_embeddings.weight, model.lm_head.weight):
        raise ValueError("tied embedding and lm_head differ after load")
    model.eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    return model, builder, n_params


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def evaluate_checkpoint(ckpt, args, datasets, configs, tokenizer, expected_fp, device):
    """Evaluate one checkpoint. Returns True if it finished without a checkpoint-level failure."""
    from kv_cache import KVCacheDecoder, check_against_full_forward

    tag = checkpoint_tag(ckpt)
    cdir = args.out_dir / "checkpoints" / tag
    cdir.mkdir(parents=True, exist_ok=True)
    info = {"checkpoint": ckpt, "tag": tag, "run_name": Path(ckpt).parts[-4] if len(Path(ckpt).parts) >= 4 else "",
            "run_dir": str(run_dir_of(ckpt)), "step": step_of(ckpt)}
    rows, errors = [], []

    def finish(status, reason=None, tb=None):
        if reason:
            print(f"[ckpt] FAILED ({status}): {reason}", flush=True)
            errors.append({**info, "task": None, "index": None, "error": f"{status}: {reason}",
                           "traceback": tb})
            for ds in datasets:
                for task, data in ds["tasks"].items():
                    rows.append({**info, "max_seq_length": ds["max_seq_length"], "task": task,
                                 "expected": len(data), "processed": 0, "errors": len(data),
                                 "score": None, "status": f"{status}: {reason}"})
        (cdir / "rows.json").write_text(json.dumps(rows, indent=1))
        (cdir / "errors.json").write_text(json.dumps(errors, indent=1))
        (cdir / "info.json").write_text(json.dumps(info, indent=1))
        if status == "ok":
            (cdir / "DONE").write_text(dt.datetime.now(dt.timezone.utc).isoformat() + "\n")
        return status == "ok"

    print(f"\n[ckpt] {tag}: {ckpt}", flush=True)
    try:
        status, detail = check_checkpoint_tokenizer(ckpt, expected_fp)
    except Exception as exc:
        status, detail = "check_failed", f"{type(exc).__name__}: {exc}"
    info["tokenizer_check"] = {"status": status, "detail": detail}
    print(f"[tokenizer] {status}: {detail}", flush=True)
    if status == "missing_checkpoint":
        return finish("load_failed", detail)
    if status != "ok" and not (status == "unverified" and args.allow_unverified_tokenizer):
        return finish(f"tokenizer_{status}", detail)

    model = decoder = None
    max_len = max(ds["max_seq_length"] for ds in datasets)
    try:
        t0 = time.time()
        info["train_state"] = read_train_state(ckpt)
        model, builder, n_params = build_model(ckpt, device, max_len)
        info.update(builder=builder, n_params=n_params)
        decoder = KVCacheDecoder(model, max_len, device, tokenizer.eos)
        print(f"[ckpt] {builder}, {n_params / 1e6:.1f}M params, train_state {info['train_state']}, "
              f"loaded in {time.time() - t0:.1f}s", flush=True)
        first = datasets[0]["tasks"][args.tasks[0]][0]["prompt_ids"][:args.kv_check_tokens]
        kv = check_against_full_forward(decoder, first, steps=8)
        info["kv_check"] = kv
        print(f"[kv-check] {kv}", flush=True)
        if max(kv["max_abs_logit_diff"], kv["max_choice_gap"]) > KV_CHECK_TOLERANCE:
            raise RuntimeError(f"KV cache disagrees with the full forward pass: {kv}")
    except Exception as exc:
        del decoder, model
        torch.cuda.empty_cache()
        return finish("load_failed", f"{type(exc).__name__}: {exc}", traceback.format_exc())

    for ds in datasets:
        L = ds["max_seq_length"]
        for task, data in ds["tasks"].items():
            max_new = configs[task]["tokens_to_generate"]
            records, t0 = [], time.time()
            for start in range(0, len(data), args.batch_size):
                batch = data[start:start + args.batch_size]
                try:
                    results = decoder.generate([r["prompt_ids"] for r in batch], max_new)
                except Exception:  # retry one by one so an error stays with its sample
                    torch.cuda.empty_cache()
                    results = []
                    for row in batch:
                        try:
                            results.append(decoder.generate([row["prompt_ids"]], max_new)[0])
                        except Exception as exc:
                            reason = f"{type(exc).__name__}: {exc}"
                            results.append(reason)
                            errors.append({**info, "max_seq_length": L, "task": task,
                                           "index": row["index"], "error": reason,
                                           "traceback": traceback.format_exc()})
                            print(f"[seq{L} {task}] sample {row['index']} FAILED: {reason}", flush=True)
                            torch.cuda.empty_cache()
                for row, res in zip(batch, results):
                    rec = {"index": row["index"], "input_tokens": len(row["prompt_ids"]),
                           "ruler_length": row["length"], "max_new_tokens": max_new,
                           "outputs": row["outputs"]}
                    if isinstance(res, str):
                        rec.update(pred=None, generated_tokens=0, stopped_on_eos=False,
                                   hit_max_new=False, error=res)
                    else:
                        ids, stopped = res
                        rec.update(pred=tokenizer.decode(ids), generated_tokens=len(ids),
                                   stopped_on_eos=stopped, hit_max_new=not stopped, error=None)
                    rec["pred_post"] = postprocess_pred(rec["pred"]) if rec["pred"] is not None else None
                    records.append(rec)
            seconds = time.time() - t0
            ok = [r for r in records if r["error"] is None]
            # A failed sample counts as an empty prediction; the score keeps all samples.
            score = configs[task]["metric_fn"]([r["pred_post"] or "" for r in records],
                                               [r["outputs"] for r in records])
            sdir = cdir / f"seq{L}"
            (sdir / "ruler_format").mkdir(parents=True, exist_ok=True)
            with open(sdir / f"{task}.jsonl", "w") as f:
                for r in records:
                    f.write(json.dumps({**r, "checkpoint": ckpt, "task": task}) + "\n")
            with open(sdir / "ruler_format" / f"{task}.jsonl", "w") as f:  # for RULER evaluate.py
                for r, row in zip(records, data):
                    f.write(json.dumps({"index": r["index"], "pred": r["pred"] or "", "input": row["input"],
                                        "outputs": r["outputs"], "others": {}, "truncation": -1,
                                        "length": row["length"]}) + "\n")
            n_empty = sum(1 for r in ok if not r["pred_post"])
            n_max = sum(1 for r in ok if r["hit_max_new"])
            rows.append({**info, "max_seq_length": L, "task": task, "expected": len(records),
                         "processed": len(ok), "errors": len(records) - len(ok), "score": score,
                         "metric": configs[task]["metric_name"], "eval_seconds": round(seconds, 1),
                         "empty_preds": n_empty, "hit_max_new": n_max,
                         "status": "ok" if len(ok) == len(records) else "partial"})
            print(f"[seq{L} {task}] score {score} | ok {len(ok)}/{len(records)} | empty {n_empty} | "
                  f"hit_max_new {n_max} | {seconds:.1f}s", flush=True)

    del decoder, model
    gc.collect()
    torch.cuda.empty_cache()
    return finish("ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint_list", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="tokenizer folder used to build the data and to run the models")
    parser.add_argument("--data_dirs", type=Path, nargs="+", required=True,
                        help="folders made by prepare_data.sh, e.g. one per sequence length")
    parser.add_argument("--ruler_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16,
                        help="samples decoded together (prefill stays one sample at a time)")
    parser.add_argument("--kv_check_tokens", type=int, default=1024,
                        help="prompt length of the per-checkpoint KV cache check")
    parser.add_argument("--allow_unverified_tokenizer", action="store_true",
                        help="evaluate checkpoints whose training tokenizer cannot be found")
    parser.add_argument("--redo", action="store_true", help="ignore DONE files")
    args = parser.parse_args()

    expected_fp = tokenizer_fingerprint(args.tokenizer)
    configs = ruler_task_configs(args.ruler_dir, args.tasks)
    tokenizer = Tokenizer(args.tokenizer)
    datasets = [load_data_dir(d, args.tasks, configs, tokenizer, expected_fp) for d in args.data_dirs]
    checkpoints = read_checkpoint_list(args.checkpoint_list)
    mine = checkpoints[args.shard::args.num_shards]

    device = torch.device("cuda")
    torch.manual_seed(0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "ruler_commit": git_rev(args.ruler_dir),
        "repo_commit": git_rev(REPO),
        "data": [{k: v for k, v in ds.items() if k != "tasks"} for ds in datasets],
        "checkpoint_list": str(args.checkpoint_list),
        "num_checkpoints": len(checkpoints),
        "shard": [args.shard, args.num_shards],
        "tokenizer": expected_fp,
        "decoding": {"method": "greedy (argmax = temperature 0)", "kv_cache": True,
                     "batch_size": args.batch_size,
                     "prompt": "BOS + input + answer_prefix",
                     "stop": "EOS or RULER tokens_to_generate",
                     "dtype": "fp32 weights, bf16 autocast"},
        "tasks": {t: {k: v for k, v in c.items() if k != "metric_fn"} for t, c in configs.items()},
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    (args.out_dir / f"run_meta.shard{args.shard}.json").write_text(json.dumps(meta, indent=2))

    failed = 0
    for i, ckpt in enumerate(mine):
        done = args.out_dir / "checkpoints" / checkpoint_tag(ckpt) / "DONE"
        if done.exists() and not args.redo:
            print(f"[skip] {ckpt} (DONE)", flush=True)
            continue
        print(f"[shard {args.shard}] checkpoint {i + 1}/{len(mine)}", flush=True)
        failed += not evaluate_checkpoint(ckpt, args, datasets, configs, tokenizer, expected_fp, device)
    print(f"\n[done] shard {args.shard}: {len(mine)} checkpoints, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
