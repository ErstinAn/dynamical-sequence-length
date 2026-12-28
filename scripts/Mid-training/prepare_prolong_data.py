"""Build a packed stream from ProLong MDS v2. By default fetch one shard per demo domain."""

import argparse
import json
import os
import shutil
import struct
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from torchtitan_dynamic_seq_len.assets import digest, read_json
from torchtitan_dynamic_seq_len.data.prepare_validation import prepare_packed

ASSETS = Path("/scratch/jhu/sma76/ext-kang/mid_training_assets")
MODEL = "HuggingFaceTB/SmolLM3-3B-checkpoints"
REV = "20e7817e636d6b1f63cffbee0f384721b1f4bb67"
REF = "princeton-nlp/Llama-3-8B-ProLong-64k-Base"
REF_REV = "ee4b1380059c70aaeab703934ca669f368cc7905"
DATA = "princeton-nlp/prolong-data-64K"
DATA_REV = "1447128c751f0fbc7d2082b2a113a938426a9bba"
DEMO = ["book-65536", "thestackv1_concat_by_repo-65536", "fineweb-edu"]
ALL = DEMO + [
    "arxiv",
    "dclm-baseline",
    "dolmawiki",
    "fineweb-2023-50",
    "openwebmath",
    "stackexchange",
    "textbooks",
    "tuluv2",
]


def fetch(path, repo, revision, filename):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            with urlopen(
                f"https://huggingface.co/{repo}/resolve/{revision}/{filename}", timeout=180
            ) as r:
                shutil.copyfileobj(r, f)
        os.replace(f.name, path)
    return path


def compare_tokenizers(model, reference):
    a, b = read_json(model / "tokenizer.json"), read_json(reference)

    def merges(t):
        return [m.split(" ") if isinstance(m, str) else m for m in t["model"]["merges"]]

    vocab = a["model"]["vocab"]
    if (
        vocab != b["model"]["vocab"]
        or sorted(vocab.values()) != list(range(128000))
        or merges(a) != merges(b)
        or a["decoder"] != b["decoder"]
    ):
        raise ValueError("Llama-3 BPE IDs, merges or byte decoder differ")

    def special(t):
        items = {x["id"]: x["content"] for x in t["added_tokens"]}
        if sorted(items) != list(range(128000, 128256)):
            raise ValueError("Incomplete special-token range")
        return items

    target, source = special(a), special(b)
    config = read_json(model / "config.json")
    for key, i, name in [
        ("bos_token_id", 128000, "<|begin_of_text|>"),
        ("eos_token_id", 128001, "<|end_of_text|>"),
    ]:
        if target[i] != name or source[i] != name or config[key] != i:
            raise ValueError("Unexpected boundary ID")
    return dict(
        bpe_ids=len(vocab),
        merges=len(merges(a)),
        reference=REF,
        revision=REF_REV,
        reference_sha256=digest(reference),
        special_tokens_checked=len(source),
        special_differences={i: [source[i], target[i]] for i in source if source[i] != target[i]},
    )


def ndarray(raw):
    # MDS shape header packs ndim into the upper six bits, log2(width) into the lower two.
    ndim, code = divmod(raw[0], 4)
    width = 1 << code
    shape = tuple(map(int, np.frombuffer(raw, f"<u{width}", ndim, 1)))
    return np.frombuffer(raw, "<u4", offset=1 + ndim * width).reshape(shape)


def records(path, entry):
    b = path.read_bytes()
    if len(b) != entry["raw_data"]["bytes"] or entry["compression"] is not None:
        raise ValueError("Missing or compressed MDS data")
    n = struct.unpack_from("<I", b)[0]
    offsets = np.frombuffer(b, "<u4", n + 1, 4)
    if n != entry["samples"] or offsets[-1] != len(b) or np.any(offsets[:-1] >= offsets[1:]):
        raise ValueError("Corrupt MDS offset table")
    header = json.loads(b[4 * (n + 2) : offsets[0]])
    if header["version"] != 2 or any(entry[k] != v for k, v in header.items()):
        raise ValueError("MDS schema differs from index")
    sizes = header["column_sizes"]
    for i, j in zip(offsets, offsets[1:]):
        sample = memoryview(b)[i:j]
        dynamic = iter(np.frombuffer(sample, "<u4", sizes.count(None)))
        pos = 4 * sizes.count(None)
        row = {}
        for key, enc, size in zip(
            header["column_names"], header["column_encodings"], sizes, strict=True
        ):
            end = pos + (int(next(dynamic)) if size is None else size)
            raw = sample[pos:end]
            if key in ("input_ids", "indices"):
                if enc != "ndarray:uint32":
                    raise ValueError(enc)
                row[key] = ndarray(raw)
            elif key == "length" and int.from_bytes(raw, "little") != 65536:
                raise ValueError("Unexpected packed length")
            pos = end
        ids, idx = row["input_ids"], row["indices"]
        if (
            pos != len(sample)
            or ids.shape != (65536,)
            or idx.ndim != 2
            or idx.shape[1] != 2
            or not len(idx)
            or idx[0, 0]
            or idx[-1, 1] != len(ids)
            or np.any(idx[:, 0] >= idx[:, 1])
            or np.any(idx[:-1, 1] != idx[1:, 0])
        ):
            raise ValueError("Document intervals must partition one 64k record")
        yield ids, idx


def documents(ids, idx, special):
    special.update(map(int, ids[ids >= 128000]))
    for start, end in idx:
        doc = ids[start:end]
        if doc[0] == 128000:
            doc = doc[1:]
        if len(doc) and doc[-1] == 128001:
            doc = doc[:-1]
        if np.any(doc >= 128000):
            raise ValueError("Unsupported special ID within document")
        yield doc


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def prepare(root, domains, max_shards, windows, name, seed=123):
    model = root / "smollm3_stage3_4720000"
    for filename in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors.index.json",
        "generation_config.json",
    ]:
        fetch(model / filename, MODEL, REV, filename)
    for filename in set(read_json(model / "model.safetensors.index.json")["weight_map"].values()):
        fetch(model / filename, MODEL, REV, filename)
    check = compare_tokenizers(model, fetch(root / "llama3.json", REF, REF_REV, "tokenizer.json"))
    dest = root / name
    if dest.exists():
        raise FileExistsError(dest)
    tmp = Path(tempfile.mkdtemp(dir=root, prefix=name + ".partial-"))
    (tmp / "model").symlink_to(model.resolve(), target_is_directory=True)
    data = tmp / "data"
    data.mkdir()
    files = []
    counts = Counter()
    sources = []
    splits = ["train", "validation"]
    offsets = dict.fromkeys(splits, 0)
    with (
        (data / "train.bin").open("wb") as tr,
        (data / "validation.bin").open("wb") as val,
        (data / "train.idx").open("wb") as ti,
        (data / "validation.idx").open("wb") as vi,
    ):
        for domain_idx, domain in enumerate(domains):

            def get(file):
                return fetch(
                    root / "mds" / domain / file, "datasets/" + DATA, DATA_REV, domain + "/" + file
                )

            entries = read_json(get("index.json"))["shards"]
            quota = (domain_idx + 1) * windows // len(domains) - domain_idx * windows // len(
                domains
            )
            held = 0
            for entry in entries[:max_shards]:
                file = entry["raw_data"]["basename"]
                path = get(file)
                sources.append(
                    dict(domain=domain, path=file, sha256=digest(path), records=entry["samples"])
                )
                for ids, idx in records(path, entry):
                    # Hold out whole records before splitting into documents.
                    holdout = held < quota
                    held += int(holdout)
                    split = splits[int(holdout)]
                    out, index = (val, vi) if holdout else (tr, ti)
                    for doc in documents(ids, idx, counts):
                        index.write(struct.pack("<QQ", offsets[split], len(doc)))
                        out.write(doc.tobytes())
                        offsets[split] += len(doc)

    def describe(path):
        return dict(path=path.name, sha256=digest(path), bytes=path.stat().st_size)

    document_orders = {}
    for split in splits:
        index = data / f"{split}.idx"
        locations = np.memmap(index, dtype="<u8", mode="r").reshape(-1, 2)
        if (
            locations[0, 0]
            or np.any(locations[:-1].sum(axis=1) != locations[1:, 0])
            or locations[-1].sum() * 4 != (data / f"{split}.bin").stat().st_size
        ):
            raise ValueError("Output index does not cover token file")
        np.save(data / f"{split}.npy", locations)
        index.unlink()
        if split == "train":
            order = np.random.Generator(np.random.PCG64(seed)).permutation(len(locations)).astype(
                np.uint64
            )
            order_path = data / "train_order.npy"
            np.save(order_path, order)
            document_orders["train"] = describe(order_path)
        files.append(
            dict(
                split=split,
                index=describe(data / f"{split}.npy"),
                documents=len(locations),
                text={"path": split + ".bin"},
                token_ids=describe(data / f"{split}.bin"),
            )
        )
    manifest = dict(
        complete=True,
        files=files,
        sources=sources,
        document_orders=document_orders,
        shuffle_seed=seed,
        selection={"minimum_tokens": 0},
        tokenizer_sha256=digest(model / "tokenizer.json"),
        tokenizer=dict(vocab_size=128256, bos_id=128000, eos_id=128001),
    )
    save(data / "manifest.json", manifest)
    save(
        data / "verification.json",
        dict(
            passed=True,
            manifest_sha256=digest(data / "manifest.json"),
            observed_special_counts=counts,
            policy="strip one outer BOS/EOS, reject other special IDs, stream repacks",
            **check,
        ),
    )
    frozen = prepare_packed(data, tmp / "validation", model, 65536, windows, repo_id=DATA)
    spec = dict(
        model=dict(repo_id=MODEL, revision=REV, initialization="pretrained"),
        dataset=dict(
            repo_id=DATA,
            revision=DATA_REV,
            domains=domains,
            max_shards=max_shards,
            packing="stream",
            shuffle_seed=seed,
        ),
        validation=dict(sequence_length=65536, token_budget=frozen["token_budget"]),
    )
    hashes = {
        str(p.relative_to(tmp)): digest(p)
        for d in ["model", "data", "validation"]
        for p in (tmp / d).iterdir()
        if p.is_file()
    }
    save(tmp / "bundle.json", dict(spec=spec, hashes=hashes))
    tmp.rename(dest)
    print(dest, files, counts, len(check["special_differences"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ASSETS)
    ap.add_argument("--domains", nargs="+", choices=ALL)
    ap.add_argument("--max-shards", type=int, default=1, help="per domain")
    ap.add_argument("--full", action="store_true", help="explicitly ingest all shards and domains")
    ap.add_argument(
        "--windows",
        type=int,
        default=None,
        help="number of 64k frozen validation windows (default: 32 for --full, 4 for smoke)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=123,
        help="deterministic PCG64 seed for global train document permutation (default: 123)",
    )
    ap.add_argument("--name")
    args = ap.parse_args()
    windows = args.windows if args.windows is not None else (32 if args.full else 4)
    if args.max_shards < 1 or windows < 1:
        ap.error("Need positive shard and window counts")
    prepare(
        args.root,
        args.domains or (ALL if args.full else DEMO),
        None if args.full else args.max_shards,
        windows,
        args.name or ("full" if args.full else "bundle"),
        seed=args.seed,
    )
