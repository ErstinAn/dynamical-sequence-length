"""Check inputs without a GPU.

--checkpoint_list: each checkpoint's training tokenizer equals --tokenizer, and its model builds.
--data_dirs: each data folder matches --tokenizer and passes the data check.
Exit code 1 on a tokenizer mismatch, an unverifiable run, or a bad data folder.
A missing checkpoint or a model config that does not build is only a warning.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_TASKS,
    Tokenizer,
    build_trainer_config,
    check_checkpoint_tokenizer,
    read_checkpoint_list,
    ruler_task_configs,
    tokenizer_fingerprint,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--checkpoint_list", type=Path)
    parser.add_argument("--data_dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--ruler_dir", type=Path)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--allow_unverified_tokenizer", action="store_true")
    args = parser.parse_args()

    expected = tokenizer_fingerprint(args.tokenizer)
    print(f"[tokenizer] input {expected}", flush=True)
    bad = 0
    if args.checkpoint_list:
        counts = {}
        for ckpt in read_checkpoint_list(args.checkpoint_list):
            status, detail = check_checkpoint_tokenizer(ckpt, expected)
            if status in ("ok", "unverified"):
                try:
                    _, builder = build_trainer_config(ckpt)
                    detail += f"; model builder {builder}"
                except Exception as exc:
                    status, detail = "bad_model_config", f"{type(exc).__name__}: {exc}"
            counts[status] = counts.get(status, 0) + 1
            print(f"[tokenizer] {status}: {ckpt}\n            {detail}", flush=True)
            if status == "mismatch" or (
                    status == "unverified" and not args.allow_unverified_tokenizer):
                bad += 1
        print(f"[tokenizer] summary {counts} (missing_checkpoint and bad_model_config are only "
              "warnings: ruler_eval.py records those checkpoints as load_failed)", flush=True)
    if args.data_dirs:
        from ruler_eval import load_data_dir

        configs = ruler_task_configs(args.ruler_dir, args.tasks)
        tokenizer = Tokenizer(args.tokenizer)
        for data_dir in args.data_dirs:
            try:
                load_data_dir(data_dir, args.tasks, configs, tokenizer, expected)
            except Exception as exc:
                print(f"[data] FAILED {data_dir}: {exc}", flush=True)
                bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
