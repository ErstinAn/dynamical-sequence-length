"""Prepare one immutable experiment directory from a model and its tokenizer."""

import argparse
import json
import shutil
import sys
import tempfile
from array import array
from itertools import islice
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torchtitan_dynamic_seq_len.assets import bind_assets, digest, read_json, specification
from torchtitan_dynamic_seq_len.run_config import load_config


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def prepare_model(spec, folder):
    init = spec["initialization"]
    if init not in ("pretrained", "random"):
        raise ValueError("model.initialization must be pretrained or random")
    patterns = [
        "config.json",
        "tokenizer*.json",
        "special_tokens_map.json",
        "generation_config.json",
        "merges.txt",
        "vocab.json",
        "*.model",
        "*.jinja",
    ]
    if init == "pretrained":
        patterns += ["model*.safetensors", "model.safetensors.index.json"]
    src = Path(snapshot_download(spec["id"], revision=spec["revision"], allow_patterns=patterns))
    folder.mkdir()
    for file in src.iterdir():
        if file.is_file() and any(file.match(p) for p in patterns):
            shutil.copyfile(file, folder / file.name)
    if init == "pretrained" and not list(folder.glob("*.safetensors")):
        raise ValueError("Expected standard model*.safetensors files")
    hf = read_json(folder / "config.json")
    from torchtitan_dynamic_seq_len.models import model_spec

    model_spec(hf, spec.get("attention", "varlen"))
    return hf, src.name


def prepare_tokenizer(folder, hf, repo_id, revision):
    """Resolve document delimiters using the tokenizer from this exact snapshot."""
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    settings = read_json(folder / "tokenizer_config.json")

    def special_id(key):
        token = settings.get(key)
        token = token["content"] if isinstance(token, dict) else token
        value = tok.token_to_id(token) if token else hf.get(key + "_id")
        if isinstance(value, list):
            value = value[0]
        if value is not None and tok.id_to_token(value) is None:
            raise ValueError(f"Unknown {key} ID")
        return value

    bos, eos = special_id("bos_token"), special_id("eos_token")
    if eos is None or max(tok.get_vocab().values()) >= hf["vocab_size"]:
        raise ValueError("Tokenizer must provide EOS and fit the model embedding table")
    # For decoders without a dedicated BOS use the model's end-of-text delimiter.
    meta = dict(
        bos_id=eos if bos is None else bos,
        eos_id=eos,
        vocab_size=tok.get_vocab_size(),
        model=repo_id,
        revision=revision,
    )
    write(folder / "tokenizer_source.json", meta)
    return tok, meta


def records(spec, split):
    """Stream HF datasets, or read local JSONL files with the same text column."""
    if "files" in spec:
        with Path(spec["files"][split]).expanduser().open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
        return
    from datasets import load_dataset

    yield from load_dataset(
        spec["id"],
        spec.get("subset"),
        revision=spec["revision"],
        split=spec[split + "_split"],
        streaming=True,
    )


def prepare_split(root, spec, split, tokenizer):
    limit = spec.get("max_documents")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("max_documents must be positive or omitted")
    tokens = root / f"{split}.bin"
    index = root / f"{split}.npy"
    total, count = 0, 0
    rows = array("Q")
    column = spec.get("text_column", "text")
    texts = (item[column] for item in records(spec, split))
    texts = (s for s in texts if s and s.strip())
    with tokens.open("wb") as stream:
        while limit is None or count < limit:
            batch = list(islice(texts, min(256, limit - count) if limit else 256))
            if not batch:
                break
            for encoded in tokenizer.encode_batch(batch, add_special_tokens=False):
                if encoded.ids:
                    ids = np.asarray(encoded.ids, dtype="<u4")
                    rows.extend((total, len(ids)))
                    count += 1
                    stream.write(ids.tobytes())
                    total += len(ids)
    if not rows:
        raise ValueError(f"No nonempty {split} documents")
    np.save(index, np.frombuffer(rows, dtype=np.uint64).reshape(count, 2))
    print(f"{split}: {count} documents, {total} tokens", flush=True)
    return dict(
        split=split,
        documents=count,
        tokens=total,
        text={"path": split},
        token_ids=dict(path=tokens.name, sha256=digest(tokens)),
        index=dict(path=index.name, sha256=digest(index)),
    )


def build(root, config):
    from torchtitan_dynamic_seq_len.data.prepare_validation import prepare_packed

    spec = config["dataset"]
    sources = spec.get("files") or {s: spec[s + "_split"] for s in ("train", "validation")}
    if "files" in spec:
        sources = {key: Path(value).expanduser().resolve() for key, value in sources.items()}
    if sources["train"] == sources["validation"]:
        raise ValueError("Use separate training and validation splits")
    folder = root / "model"
    hf, revision = prepare_model(config["model"], folder)
    tokenizer, meta = prepare_tokenizer(folder, hf, config["model"]["id"], revision)
    files = [prepare_split(root, spec, split, tokenizer) for split in ("train", "validation")]
    train = root / "manifest.json"
    write(
        train,
        dict(
            complete=True,
            files=files,
            selection={"minimum_tokens": 1},
            tokenizer_sha256=digest(root / "model/tokenizer.json"),
            tokenizer=meta,
        ),
    )
    write(root / "verification.json", dict(passed=True, manifest_sha256=digest(train)))
    val = config["validation"]
    if val["length"] > hf["max_position_embeddings"]:
        raise ValueError("Validation length exceeds the selected model context")
    prepare_packed(
        root,
        root / "validation",
        root / "model",
        val["length"],
        val["windows"],
        repo_id=spec.get("id", "local"),
        sample_seed=val.get("seed"),
    )
    hashes = {
        f: digest(root / f)
        for f in (
            "manifest.json",
            "validation/manifest.json",
            "model/config.json",
            "model/tokenizer.json",
            "model/tokenizer_config.json",
            "model/tokenizer_source.json",
        )
    }
    weights = {f.name: digest(f) for f in folder.glob("model*.safetensors*")}
    write(
        root / "bundle.json",
        dict(spec=specification(config), hashes=hashes, weights=weights, hf=hf, tokenizer=meta),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config["paths"]["bundle"]).expanduser().resolve()
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir()
            build(stage, config)
            stage.rename(root)
    info = bind_assets(config)
    for name, expected in info["weights"].items():
        if digest(root / "model" / name) != expected:
            raise ValueError(f"Corrupt pretrained weights: {name}")
    for item in read_json(root / "manifest.json")["files"]:
        for key in ("index", "token_ids"):
            entry = item[key]
            if digest(root / entry["path"]) != entry["sha256"]:
                raise ValueError(f"Corrupt cache file {entry['path']}")
    print("Ready:", root)


if __name__ == "__main__":
    main()
