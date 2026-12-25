"""Shared helpers: RULER task configs, tokenizer identity, and run metadata of TorchTitan checkpoints.

A checkpoint is a DCP folder `<dump root>/<run name>/<run id>/checkpoint/step-N`.
`scripts/train.py` writes `experiment.yaml` and `command.txt` in `<run id>/`.
"""

import hashlib
import importlib
import importlib.util
import json
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_TASKS = ["niah_multikey_2", "niah_multivalue", "vt"]
FINGERPRINT_KEYS = ("tokenizer_json_sha256", "vocab_size", "bos_id", "eos_id")
TRAIN_STATE_KEYS = ("train_state.step", "train_state.ntokens_seen", "train_state.nominal_tokens_seen")


# ---------------------------------------------------------------- RULER

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ruler_task_configs(ruler_dir, tasks):
    """Each task's official output budget and metric, read from the RULER checkout."""
    scripts = Path(ruler_dir) / "scripts"
    custom = yaml.safe_load((scripts / "synthetic.yaml").read_text())
    data_tasks = load_module(scripts / "data/synthetic/constants.py", "ruler_data_constants").TASKS
    eval_tasks = load_module(scripts / "eval/synthetic/constants.py", "ruler_eval_constants").TASKS
    configs = {}
    for task in tasks:
        base = custom[task]["task"]
        configs[task] = {
            "base_task": base,
            "tokens_to_generate": data_tasks[base]["tokens_to_generate"],
            "metric_fn": eval_tasks[base]["metric_fn"],
            "metric_name": eval_tasks[base]["metric_fn"].__name__,
            "args": custom[task]["args"],
        }
    return configs


def postprocess_pred(text):
    """Copy of RULER eval/evaluate.py postprocess_pred."""
    text = text.strip()
    return re.compile(r"[\x00-\x1f]").sub("\n", text).strip()


# ---------------------------------------------------------------- tokenizer

def special_ids(path, tok):
    """BOS and EOS ids: tokenizer_source.json if present, else tokenizer_config.json."""
    path = Path(path)
    source = path / "tokenizer_source.json"
    if source.is_file():
        data = json.loads(source.read_text())
        return data["bos_id"], data["eos_id"]
    config = json.loads((path / "tokenizer_config.json").read_text())
    ids = []
    for key in ("bos_token", "eos_token"):
        token = config.get(key)
        token = token.get("content") if isinstance(token, dict) else token
        ids.append(tok.token_to_id(token) if token else None)
    return tuple(ids)


class Tokenizer:
    def __init__(self, path):
        from tokenizers import Tokenizer as HFTokenizer

        path = Path(path)
        self.tok = HFTokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        self.bos, self.eos = special_ids(path, self.tok)

    def prompt_ids(self, text):
        return [self.bos] + self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tokenizer_fingerprint(path):
    """Identity of a tokenizer folder. tokenizer.json holds the vocabulary, merges and added tokens."""
    from tokenizers import Tokenizer as HFTokenizer

    path = Path(path).resolve()
    tok = HFTokenizer.from_file(str(path / "tokenizer.json"))
    bos, eos = special_ids(path, tok)
    return {"path": str(path), "tokenizer_json_sha256": sha256(path / "tokenizer.json"),
            "vocab_size": tok.get_vocab_size(with_added_tokens=True), "bos_id": bos, "eos_id": eos}


def fingerprint_diff(a, b):
    return [f"{k}: {a[k]} != {b[k]}" for k in FINGERPRINT_KEYS if a[k] != b[k]]


# ---------------------------------------------------------------- runs and checkpoints

def run_dir_of(checkpoint):
    return Path(checkpoint).parent.parent  # .../<run id>/checkpoint/step-N


def checkpoint_tag(checkpoint):
    """<run name>__<first 8 chars of run id>__step-N. Unique when a run name has several ids."""
    path = Path(checkpoint)
    parts = path.parts
    if len(parts) >= 4 and parts[-2] == "checkpoint":
        return f"{parts[-4]}__{parts[-3][:8]}__{parts[-1]}"
    return "__".join(parts[-3:])


def step_of(checkpoint):
    match = re.fullmatch(r"step-(\d+)", Path(checkpoint).name)
    return int(match.group(1)) if match else None


def read_experiment(checkpoint):
    path = run_dir_of(checkpoint) / "experiment.yaml"
    return yaml.safe_load(path.read_text()) if path.is_file() else {}


def read_command(checkpoint):
    path = run_dir_of(checkpoint) / "command.txt"
    return path.read_text() if path.is_file() else ""


def model_builder(checkpoint):
    """(module, builder) the run trained with: command.txt --module/--config, else experiment.yaml."""
    command = read_command(checkpoint)
    module = re.search(r"--module[ =](\S+)", command)
    builder = re.search(r"--config[ =](\S+)", command)
    exp = read_experiment(checkpoint)
    module = module.group(1) if module else "torchtitan_dynamic_seq_len.experiment"
    builder = builder.group(1) if builder else exp.get("torchtitan_config")
    if not builder:
        raise ValueError(f"no --config in command.txt and no torchtitan_config in {run_dir_of(checkpoint)}")
    return module, builder


def build_trainer_config(checkpoint):
    """Call the run's config builder. Fail if the run overrides model fields on the command line."""
    module, builder = model_builder(checkpoint)
    overrides = re.findall(r"--(model[._]\S+)", read_command(checkpoint))
    overrides += [k for k in (read_experiment(checkpoint).get("fixed") or {}) if k.startswith("model")]
    if overrides:
        raise ValueError(f"run overrides model fields {overrides}; extend build_trainer_config")
    if str(REPO) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(REPO))
    experiment = read_experiment(checkpoint)
    if "assets_identity" in experiment:
        from types import SimpleNamespace

        from torchtitan_dynamic_seq_len.models import model_spec
        info = experiment["assets_identity"]
        spec = model_spec(info["hf"], info["spec"]["model"].get("attention", "varlen"))
        return SimpleNamespace(model_spec=spec), f"{module}.{builder}"
    return getattr(importlib.import_module(module), builder)(), f"{module}.{builder}"


def wandb_hf_assets_path(checkpoint):
    """hf_assets_path from the run's local W&B config.yaml, which records the value in use."""
    for path in sorted(run_dir_of(checkpoint).glob("tb/*/wandb/run-*/files/config.yaml")):
        value = (yaml.safe_load(path.read_text()).get("hf_assets_path") or {}).get("value")
        if value:
            return value, str(path)
    return None, None


def training_tokenizer_path(checkpoint):
    """(path, source) of the tokenizer the run trained with, in order of reliability."""
    value = (read_experiment(checkpoint).get("fixed") or {}).get("hf_assets_path")
    if value:
        return value, "experiment.yaml"
    match = re.search(r"--hf_assets_path[ =](\S+)", read_command(checkpoint))
    if match:
        return match.group(1), "command.txt"
    value, source = wandb_hf_assets_path(checkpoint)
    if value:
        return value, source
    try:
        config, name = build_trainer_config(checkpoint)
        return config.hf_assets_path, f"default of {name} (weak: not recorded by the run)"
    except Exception as exc:
        return None, f"no record ({type(exc).__name__}: {exc})"


def dcp_metadata(checkpoint):
    import torch.distributed.checkpoint as dcp

    return dcp.FileSystemReader(str(checkpoint)).read_metadata().state_dict_metadata


def read_train_state(checkpoint):
    import torch.distributed.checkpoint as dcp

    meta = dcp_metadata(checkpoint)
    state = {key: None for key in TRAIN_STATE_KEYS if key in meta}
    if state:
        dcp.load(state, storage_reader=dcp.FileSystemReader(str(checkpoint)),
                 planner=dcp.DefaultLoadPlanner(allow_partial_load=True))
    return {key.split(".", 1)[1]: (int(v) if v is not None else None) for key, v in state.items()}


def path_map():
    """Prefix map from RULER_TOKENIZER_PATH_MAP="OLD=NEW[;OLD2=NEW2]", for runs trained elsewhere."""
    import os

    pairs = [item.split("=", 1) for item in os.environ.get("RULER_TOKENIZER_PATH_MAP", "").split(";")
             if "=" in item]
    return [(old.rstrip("/"), new.rstrip("/")) for old, new in pairs]


def local_tokenizer_path(recorded):
    """The recorded tokenizer folder on this machine: as recorded, relative to this repository
    (TorchTitan defaults such as ./assets/...), or with a RULER_TOKENIZER_PATH_MAP prefix replaced."""
    candidates = [Path(recorded) if Path(recorded).is_absolute() else REPO / recorded]
    for old, new in path_map():
        if recorded == old or recorded.startswith(old + "/"):
            candidates.append(Path(new + recorded[len(old):]))
    for candidate in candidates:
        if (candidate / "tokenizer.json").is_file():
            return candidate
    return None


def check_checkpoint_tokenizer(checkpoint, expected):
    """Compare the checkpoint's training tokenizer and embedding rows with the expected fingerprint.

    Returns (status, detail). status is ok, mismatch, unverified, or missing_checkpoint.
    """
    path = Path(checkpoint)
    if not (path / ".metadata").is_file():
        return "missing_checkpoint", f"no DCP .metadata in {path}"
    identity = read_experiment(path).get("assets_identity")
    if identity:
        recorded = dict(identity["tokenizer"], tokenizer_json_sha256=identity["hashes"]["model/tokenizer.json"])
        diff = fingerprint_diff(recorded, expected)
        if diff:
            return "mismatch", "; ".join(diff)
        rows = dcp_metadata(path)["tok_embeddings.weight"].size[0]
        if rows != identity["hf"]["vocab_size"] or rows < expected["vocab_size"]:
            return "mismatch", "Checkpoint embedding size differs from the recorded vocabulary"
        return "ok", "Verified against the saved model and tokenizer fingerprint"
    tok_path, source = training_tokenizer_path(path)
    if tok_path is None:
        return "unverified", f"training tokenizer unknown: {source}"
    recorded, tok_path = tok_path, local_tokenizer_path(tok_path)
    if tok_path is None:
        return "unverified", (f"training tokenizer {recorded} (from {source}) is not on this machine; "
                              "set RULER_TOKENIZER_PATH_MAP if the folder moved")
    if str(tok_path) != recorded:
        source += f", recorded as {recorded}"
    diff = fingerprint_diff(tokenizer_fingerprint(tok_path), expected)
    meta = dcp_metadata(path)
    rows = meta["tok_embeddings.weight"].size[0] if "tok_embeddings.weight" in meta else None
    if rows is None or rows < expected["vocab_size"]:
        diff.append(f"embedding rows {rows} < tokenizer vocab {expected['vocab_size']}")
    if diff:
        return "mismatch", f"training tokenizer {tok_path} (from {source}): " + "; ".join(diff)
    return "ok", f"training tokenizer {tok_path} (from {source}) matches; embedding rows {rows}"


def read_checkpoint_list(path):
    return [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")]
