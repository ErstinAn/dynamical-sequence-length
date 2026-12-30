"""Portable RULER protocol, prompt and checkpoint utilities."""

import hashlib
import json
import os
import re
import tempfile
import warnings
from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM3-3B-Base"
HF_DATASET_REPO = "Erstin/ruler-smollm3-8k-64k-n100"
RULER_LENGTHS = (8192, 16384, 32768, 65536)
RULER_TASKS_13 = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)
TASKS = {
    name: dict(
        tokens_to_generate=budget,
        metric_name="string_match_part" if name.startswith("qa_") else "string_match_all",
    )
    for name, budget in zip(RULER_TASKS_13, [128] * 8 + [30, 120, 50, 32, 32], strict=True)
}


def validate_selection(lengths, tasks):
    if not lengths or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError("Expected positive sequence lengths")
    if len(lengths) != len(set(lengths)):
        raise ValueError("Duplicate sequence lengths")
    if (
        not isinstance(tasks, (tuple, list))
        or not tasks
        or any(task not in RULER_TASKS_13 for task in tasks)
    ):
        raise ValueError("Expected a nonempty selection of RULER tasks")
    if len(tasks) != len(set(tasks)):
        raise ValueError("Duplicate tasks")


def parse_selection(parser, default_tasks=RULER_TASKS_13):
    # Extend across repeated flags so a second flag cannot hide duplicates.
    parser.add_argument("--seq_lengths", type=int, nargs="+", action="extend")
    parser.add_argument("--tasks", nargs="+", choices=RULER_TASKS_13, action="extend")
    args = parser.parse_args()
    args.seq_lengths = args.seq_lengths or RULER_LENGTHS
    args.tasks = args.tasks or default_tasks
    try:
        validate_selection(args.seq_lengths, RULER_TASKS_13 if args.tasks is None else args.tasks)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", delete=False) as f:
        try:
            f.write(text)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def write_json(path, obj):
    atomic(path, json.dumps(obj, indent=2) + "\n")


def jsonl(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def load_tokenizer(source):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(source, padding_side="left")


def bos_id(tok):
    """Respect explicit BOS policy or the tokenizer's standard prefix."""
    bos = tok.bos_token_id
    enabled = getattr(tok, "add_bos_token", None)
    if bos is not None and enabled is None:
        enabled = tok.encode("RULER", add_special_tokens=True)[:1] == [bos]
    return bos if enabled else None


def prompt_ids(tok, row):
    ids = tok.encode(row["input"] + row["answer_prefix"], add_special_tokens=False)
    bos = bos_id(tok)
    return ids if bos is None else [bos, *ids]


def tokenizer_fingerprint(tok):
    if tok.is_fast:
        config = json.loads(tok.backend_tokenizer.to_str())
        for k in ("padding", "truncation"):
            config.pop(k, None)
    else:
        config = [type(tok).__name__, tok.get_vocab(), tok.special_tokens_map]
    return dict(
        tokenizer_sha256=digest(config),
        vocab_size=len(tok),
        bos_id=bos_id(tok),
        eos_id=tok.eos_token_id,
    )


def check_tokenizer(actual, expected, strict=False):
    if actual != expected:
        msg = "Tokenizer fingerprint mismatch. Retokenizing and checking every prompt."
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
        return False
    return True


def length_error(size, budget, length, model_limit):
    limit = min(length, model_limit) if model_limit else length
    if size + budget > limit:
        return f"Prompt {size} + generation {budget} exceeds {limit} tokens"
    return None


def is_hf(path):
    return (path / "config.json").is_file() and any(
        any(path.glob(pattern)) for pattern in ("model*.safetensors", "pytorch_model*.bin")
    )


def file_stamp(path):
    stat = path.stat()
    return [path.name, stat.st_size, stat.st_mtime_ns]


def checkpoint_info(source):
    path = Path(source).expanduser()
    fmt, state, meta = "hf", {}, {}
    local_files = None
    if path.exists():
        path = path.resolve()
        local_files = digest(
            [
                file_stamp(f)
                for f in sorted(path.iterdir())
                if f.name
                in {"config.json", "generation_config.json", ".metadata", "progress_milestone.json"}
                or f.suffix in {".bin", ".safetensors", ".distcp"}
            ]
        )
        marker = path / "progress_milestone.json"
        if marker.is_file() and (path / ".metadata").is_file():
            fmt = "midtrain_dcp"
            meta = read_json(marker)
            state = meta["midtrain_state"]
        elif is_hf(path):
            state = read_json(path / "config.json")
        else:
            raise ValueError(f"Missing HF weights/config or DCP metadata at {path}")
    elif str(source).startswith((".", "/", "~")) or len(path.parts) > 2:
        raise FileNotFoundError(source)
    step = re.fullmatch(r"(?:step|checkpoint)-(\d+)", path.name)
    parent = path.parent
    if parent.name in {"checkpoint", "checkpoints"}:
        parent = parent.parent
    run = meta.get("run_name") or state.get("run_name") or (parent.name if step else path.name)
    schedule = meta.get("schedule_name") or state.get("schedule_name") or run
    tag = re.sub(r"[^\w.-]", "_", f"{run}_{path.name}" if step else run)[:100]
    return dict(
        ckpt_path=str(path),
        ckpt_format=fmt,
        tag=f"{tag}_{digest(str(path))[:10]}",
        run_name=run,
        schedule_name=schedule,
        percent=meta.get("percent", state.get("percent")),
        local_files=local_files,
        step=state.get("step", int(step[1]) if step else None),
        rope_theta=state.get("rope_theta"),
    )


def checkpoints(ckpt_path, checkpoint_list):
    names = (
        [ckpt_path]
        if ckpt_path
        else [
            line.strip()
            for line in Path(checkpoint_list).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    )
    infos = [checkpoint_info(name) for name in names]
    if not infos or len({i["tag"] for i in infos}) != len(infos):
        raise ValueError("Empty or duplicate checkpoint selection")
    return infos
