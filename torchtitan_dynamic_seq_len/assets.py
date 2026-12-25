"""Bind an experiment to its prepared model, tokenizer and dataset."""

import hashlib
import json
import os
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def specification(config):
    return {key: config[key] for key in ("model", "dataset", "validation")}


def bind_assets(config):
    root = Path(config["paths"]["bundle"]).expanduser().resolve()
    info = read_json(root / "bundle.json")
    if info["spec"] != specification(config):
        raise ValueError("Prepared assets differ from this experiment. Prepare a new paths.bundle.")
    for name, expected in info["hashes"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Prepared asset changed: {name}")
    if config.get("assets_identity", info) != info:
        raise ValueError("The original run used different assets.")
    config["assets_identity"] = info
    os.environ["DYNAMIC_SEQ_LEN_BUNDLE"] = str(root)
    return info


def assets():
    root = Path(os.environ["DYNAMIC_SEQ_LEN_BUNDLE"])
    info = read_json(root / "bundle.json")
    return root, info, read_json(root / "validation/manifest.json")


def initialization(root, info):
    """Set the upstream weight source for a fresh run. A saved DCP takes precedence."""
    mode = info["spec"]["model"]["initialization"]
    if mode not in ("random", "pretrained"):
        raise ValueError("Choose random or pretrained model initialization")
    pretrained = mode == "pretrained"
    return dict(
        initial_load_in_hf=pretrained,
        initial_load_model_only=pretrained,
        initial_load_path=str(root / "model") if pretrained else None,
    )
