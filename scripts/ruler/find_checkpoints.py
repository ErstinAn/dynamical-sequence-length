"""Collect HF and Mid-training checkpoints as one absolute path per line."""

import argparse
from pathlib import Path

from common import atomic, checkpoint_info, is_hf


def discover(roots):
    folders = set()
    for root in roots:
        for file in Path(root).rglob("progress_milestone.json"):
            if (file.parent / ".metadata").is_file():
                folders.add(file.parent.resolve())
        for file in Path(root).rglob("config.json"):
            if is_hf(file.parent):
                folders.add(file.parent.resolve())
    return sorted(
        map(checkpoint_info, folders),
        key=lambda i: (i["schedule_name"], i["step"] or 0, i["ckpt_path"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+")
    p.add_argument("--out", default="checkpoints.txt")
    a = p.parse_args()
    infos = discover(a.roots)
    if not infos:
        p.error("No checkpoints found")
    keys = "schedule_name run_name step percent rope_theta ckpt_format ckpt_path".split()
    print(*keys, sep="\t")
    for info in infos:
        print(*(info[k] for k in keys), sep="\t")
    atomic(a.out, "".join(i["ckpt_path"] + "\n" for i in infos))
