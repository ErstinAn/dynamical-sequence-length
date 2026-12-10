"""Find DCP checkpoints under run folders and write a checkpoint list.

A checkpoint is `<root>/.../<run name>/<run id>/checkpoint/step-N/.metadata`.

Usage:
  python scripts/ruler/find_checkpoints.py ROOT [ROOT ...] --out list.txt [--expect 10]
      [--include REGEX] [--exclude REGEX]

The script prints one line per run: number of checkpoints, steps, final step, nominal tokens.
It exits with code 1 if a run does not have exactly --expect checkpoints (unless --expect 0).
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_train_state, run_dir_of, step_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect", type=int, default=10, help="checkpoints per run; 0 = no check")
    parser.add_argument("--include", help="keep run folders whose path matches this regex")
    parser.add_argument("--exclude", help="drop run folders whose path matches this regex")
    parser.add_argument("--final_only", action="store_true", help="list only the last step of each run")
    args = parser.parse_args()

    runs = defaultdict(list)
    for root in args.roots:
        for meta in root.rglob("checkpoint/step-*/.metadata"):
            ckpt = meta.parent
            run = run_dir_of(ckpt)
            if args.include and not re.search(args.include, str(run)):
                continue
            if args.exclude and re.search(args.exclude, str(run)):
                continue
            runs[run].append(ckpt)

    lines, bad = [], 0
    for run in sorted(runs):
        ckpts = sorted(runs[run], key=step_of)
        steps = [step_of(c) for c in ckpts]
        try:
            final_state = read_train_state(ckpts[-1])
        except Exception as exc:
            final_state = f"unreadable ({type(exc).__name__})"
        flag = ""
        if args.expect and len(ckpts) != args.expect:
            flag, bad = f"  <-- expected {args.expect}", bad + 1
        print(f"{run}\n    {len(ckpts)} checkpoints, steps {steps}, final {final_state}{flag}")
        lines += [str(ckpts[-1])] if args.final_only else [str(c) for c in ckpts]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"\n{len(runs)} runs, {len(lines)} checkpoints -> {args.out}"
          + (f"; {bad} runs with a wrong checkpoint count" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
