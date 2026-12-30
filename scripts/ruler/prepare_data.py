"""Run the pinned NVIDIA task scripts with the base templates from prepare.py."""

import argparse
import ast
import gc
import hashlib
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import yaml
from common import (
    MODEL,
    TASKS,
    atomic,
    bos_id,
    load_tokenizer,
    parse_selection,
    prompt_ids,
    read_json,
    tokenizer_fingerprint,
    write_json,
)
from ruler_data import jsonl_rows, validate_rows


class TokenCounts:
    """NVIDIA tasks only call len(text_to_tokens(...)). Cache the exact prompt counts."""

    def __init__(self, tok):
        self.tok = tok
        if tok.is_fast:
            tok.backend_tokenizer.no_truncation()
            tok.backend_tokenizer.no_padding()
        self.counts = {}

    def text_to_tokens(self, text):
        key = hashlib.sha256(text.encode()).digest()
        if key not in self.counts:
            if self.tok.is_fast:
                count = len(
                    self.tok.backend_tokenizer.encode_batch_fast([text], add_special_tokens=False)[
                        0
                    ]
                )
            else:
                count = len(self.tok.encode(text, add_special_tokens=False))
            self.counts[key] = count
        return range(self.counts[key])


def validate(path, meta, task, tok):
    rows = list(jsonl_rows(path, task, meta["max_seq_length"]))
    validate_rows(rows, task, meta)
    for row in rows:
        # Re-encode through the evaluator, bypassing both the cache and fast counter.
        size = len(prompt_ids(tok, row)) + row["tokens_to_generate"]
        if size != row["length"] + meta["bos_reserved"] or size > meta["max_seq_length"]:
            raise ValueError(f"Invalid token count at {path} index={row['index']}, {size} tokens")
    print(f"Validated {path} ({len(rows)} rows)")


MAX_ATTEMPTS = 256


def qa_doc_counts(required, initial, decrement):
    """Reserve the last attempt for exactly the required context documents."""
    count = initial
    for _ in range(MAX_ATTEMPTS - 1):
        if count <= required:
            break
        yield count
        count -= decrement
    yield required
    raise ValueError(f"Required documents ({required}) exceed the prompt budget")


class BoundedLoops(ast.NodeTransformer):
    """Guard the pinned generators in memory. Their bare except catches even timeouts."""

    def __init__(self, script):
        self.qa = script.stem == "qa"

    def visit_While(self, node):
        self.generic_visit(node)
        # Check outside the try block, including when a retry fails before tokenization.
        # Also bound the frequency task's word-count search for degenerate tokenizers.
        if isinstance(node.test, ast.Constant) and node.test.value is True:
            body = node.body
            # In pinned qa.py the retry handler decrements by ten or stalls at ten.
            # Let the iterator choose each count, retaining the original success break.
            if self.qa:
                loop = ast.parse(
                    "for used_docs in _qa_doc_counts("
                    "len(QAS[index + args.pre_samples]['context']), num_docs, incremental): pass"
                ).body[0]
                loop.body = body
                return ast.copy_location(loop, node)
        elif isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Call):
            stop = ast.If(
                test=ast.UnaryOp(op=ast.Not(), operand=node.test), body=[ast.Break()], orelse=[]
            )
            body = [stop, *node.body]
        else:
            return node  # Finite binary search and heap traversal.
        return ast.copy_location(
            ast.For(
                target=ast.Name(id="_attempt", ctx=ast.Store()),
                iter=ast.Call(func=ast.Name(id="_attempts", ctx=ast.Load()), args=[], keywords=[]),
                body=body,
                orelse=node.orelse,
            ),
            node,
        )

    def visit_ExceptHandler(self, node):
        if node.type is None:
            node.type = ast.Name(id="AssertionError", ctx=ast.Load())
            if self.qa:
                node.body = [ast.Continue()]  # qa_doc_counts owns the retry schedule.
        return node


def load_generator(script):
    source = script.read_text()
    if script.stem == "freq_words_extraction":
        # The pinned script passes a logging argument without a placeholder.
        source = source.replace(
            "logger.info('num_example_words:',", "logger.info('num_example_words: %s',"
        )
    tree = BoundedLoops(script).visit(ast.parse(source, filename=str(script)))
    module = {"__name__": script.stem, "__file__": str(script), "_qa_doc_counts": qa_doc_counts}
    exec(compile(ast.fix_missing_locations(tree), str(script), "exec", optimize=0), module)
    return module


def run_generator(module, task, length, count):
    index = 0

    def attempts():
        yield from range(MAX_ATTEMPTS)
        raise ValueError(f"No feasible prompt after {MAX_ATTEMPTS} attempts")

    def progress(indices):
        nonlocal index
        for index in tqdm(indices):
            yield index

    tqdm = module["tqdm"]
    module.update(_attempts=attempts, tqdm=progress)
    try:
        if task.startswith("qa_"):
            questions = module["QAS"]
            if count > len(questions):
                index = len(questions)
                raise ValueError(f"Requested {count} samples but only {index} questions exist")
        module["main"]()
    except Exception as exc:
        raise ValueError(f"task={task} length={length} example_index={index}: {exc}") from exc
    finally:
        module["tqdm"] = tqdm


def generate(a, root):
    import nltk.tokenize

    data = root / "RULER/scripts/data"
    sys.path[:0] = [str(data / "synthetic"), str(data)]
    import tokenizer
    from constants import TASKS as specs
    from template import Templates

    custom = yaml.safe_load((data.parent / "synthetic.yaml").read_text())
    tok = load_tokenizer(a.tokenizer)
    counter = TokenCounts(tok)
    # Reuse a single tokenizer and sentence segmentation across repeated haystacks.
    tokenizer.select_tokenizer = lambda *args: counter
    nltk.tokenize.sent_tokenize = lru_cache(maxsize=16)(nltk.tokenize.sent_tokenize)
    fingerprint = tokenizer_fingerprint(tok)
    reserved = int(bos_id(tok) is not None)
    for task in a.tasks:
        for length in a.seq_lengths:
            budget = length - reserved - TASKS[task]["tokens_to_generate"]
            if task == "fwe" and budget < 200:
                raise ValueError(
                    f"task={task} length={length} example_index=0: "
                    "Need at least 200 prompt tokens for three coded words and one noise entry"
                )
            if budget <= 0:
                raise ValueError(f"task={task} length={length} example_index=0: No prompt budget")
    print(fingerprint)
    commit = subprocess.check_output(["git", "-C", data, "rev-parse", "HEAD"], text=True).strip()
    assets = data / "synthetic/json"
    hashes = "".join(
        hashlib.sha256((assets / file).read_bytes()).hexdigest() + "  " + file + "\n"
        for file in ["PaulGrahamEssays.json", "squad.json", "hotpotqa.json", "english_words.json"]
    )
    for length in a.seq_lengths:
        out = a.out / f"seq{length}"
        meta = dict(
            max_seq_length=length,
            ruler_max_seq_length=length - reserved,
            bos_reserved=reserved,
            num_samples=a.num_samples,
            random_seed=a.seed,
            template="base",
            tasks=list(a.tasks),
            ruler_commit=commit,
            tokenizer=a.tokenizer,
        )
        for name, obj in [("data_meta.json", meta), ("tokenizer_fingerprint.json", fingerprint)]:
            if (out / name).exists() and read_json(out / name) != obj:
                raise ValueError(f"Settings differ at {out / name}. Choose another --out.")
        if (out / "haystack_sha256.txt").exists() and (
            out / "haystack_sha256.txt"
        ).read_text() != hashes:
            raise ValueError(f"Source files changed for {out}")
        if any(out.glob("*/validation.jsonl")) and not all(
            (out / f).exists()
            for f in ["data_meta.json", "tokenizer_fingerprint.json", "haystack_sha256.txt"]
        ):
            raise ValueError(f"Unknown provenance at {out}")
        write_json(out / "data_meta.json", meta)
        write_json(out / "tokenizer_fingerprint.json", fingerprint)
        atomic(out / "haystack_sha256.txt", hashes)

    for task in a.tasks:
        module = None
        gc.collect()
        for length in a.seq_lengths:
            out = a.out / f"seq{length}"
            meta = read_json(out / "data_meta.json")
            path = out / task / "validation.jsonl"
            if not path.is_file():
                base = custom[task]["task"]
                spec = specs[base]
                template = (
                    Templates["base"].format(task_template=spec["template"]) + spec["answer_prefix"]
                )
                script = data / f"synthetic/{base}.py"
                kwargs = dict(
                    save_dir=out / ".partial",
                    save_name=task,
                    subset="validation",
                    tokenizer_path=a.tokenizer,
                    tokenizer_type="hf",
                    max_seq_length=length - reserved,
                    tokens_to_generate=spec["tokens_to_generate"],
                    num_samples=a.num_samples,
                    random_seed=a.seed,
                    template=template,
                    **custom[task]["args"],
                )
                sys.argv = [str(script)] + [f"--{k}={v}" for k, v in kwargs.items()]
                print(f"Generating {length} {task}")
                # NIAH sorts six million words at startup. Reuse its immutable
                # vocabulary across lengths, resetting both official RNGs each time.
                if module is None or base != "niah":
                    module = load_generator(script)
                else:
                    module["args"].max_seq_length = length - reserved
                    module["args"].save_dir = out / ".partial"
                    module["random"].seed(a.seed)
                    module["np"].random.seed(a.seed)
                run_generator(module, task, length, a.num_samples)
                gc.collect()
                temp = out / ".partial" / task / path.name
                validate(temp, meta, task, tok)
                path.parent.mkdir(exist_ok=True)
                temp.replace(path)
            else:
                validate(path, meta, task, tok)
            counter.counts.clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--num_samples", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", default=MODEL)
    a = parse_selection(p)
    if a.num_samples < 1:
        p.error("Use a positive sample count")
    root = Path(os.environ["RULER_ROOT"]).resolve()
    a.out = a.out or root / "data"
    generate(a, root)
