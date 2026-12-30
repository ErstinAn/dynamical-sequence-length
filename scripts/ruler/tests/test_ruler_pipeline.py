import os
import runpy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as c
import metrics
from find_checkpoints import discover


def test_metrics():
    assert metrics.postprocess_pred(" \tx\x00 Y\r\n\x1fa \t") == "x\n Y\n\n\na"
    preds, refs = ["Apple PIE", "b", ""], [["apple", "xyz"], ["A", "B"], ["Z"]]
    assert metrics.string_match_part(preds, refs) == 66.67
    assert metrics.string_match_all(preds, refs) == 33.33


def test_tokens():
    class Tokenizer:
        bos_token_id = None

        def encode(self, text, add_special_tokens):
            assert text == "abc"
            return [2, 3]

    tok = Tokenizer()
    row = {"input": "a", "answer_prefix": "bc"}
    assert c.prompt_ids(tok, row) == [2, 3]
    tok.bos_token_id = 0
    tok.add_bos_token = True
    assert c.prompt_ids(tok, row) == [0, 2, 3]
    tok.add_bos_token = False
    assert c.prompt_ids(tok, row) == [2, 3]
    assert c.length_error(12, 4, 16, 32) is None
    assert c.length_error(12, 4, 32, 15)
    assert c.length_error(13, 4, 16, None)
    with pytest.warns(UserWarning, match="fingerprint"):
        assert not c.check_tokenizer({"bos_id": None}, {"bos_id": 0})
    with pytest.raises(ValueError, match="fingerprint"):
        c.check_tokenizer({"bos_id": None}, {"bos_id": 0}, True)


def test_discover(tmp_path):
    c.write_json(tmp_path / "hf/config.json", {})
    (tmp_path / "hf/model.safetensors").touch()
    step = tmp_path / "linear/checkpoints/step-23"
    c.write_json(
        step / "progress_milestone.json",
        dict(percent=10, midtrain_state=dict(step=23, rope_theta=2e6)),
    )
    (step / ".metadata").touch()
    hf, dcp = discover([tmp_path])
    assert hf["ckpt_format"] == "hf"
    assert (dcp["schedule_name"], dcp["step"], dcp["percent"], dcp["rope_theta"]) == (
        "linear",
        23,
        10,
        2e6,
    )
    assert dcp["ckpt_format"] == "midtrain_dcp"


@pytest.mark.skipif(not os.getenv("RULER_ROOT"), reason="Run setup_ruler.sh first")
def test_ruler_checkout():
    import yaml

    root = Path(os.environ["RULER_ROOT"]) / "RULER/scripts"
    import ast
    import re

    tree = ast.parse((root / "eval/evaluate.py").read_text())
    tree.body = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "postprocess_pred"
    ]
    namespace = {"re": re}
    exec(compile(tree, "evaluate.py", "exec"), namespace)
    for text in ["", "  hello\n world ", "Ünicode", "".join(map(chr, range(128)))]:
        assert namespace["postprocess_pred"](text, {}) == metrics.postprocess_pred(text)
    official = runpy.run_path(str(root / "eval/synthetic/constants.py"))["TASKS"]
    tasks = runpy.run_path(str(root / "data/synthetic/constants.py"))["TASKS"]
    config = yaml.safe_load((root / "synthetic.yaml").read_text())
    assert tuple(config) == c.RULER_TASKS_13
    for name, meta in c.TASKS.items():
        base = config[name]["task"]
        assert tasks[base]["tokens_to_generate"] == meta["tokens_to_generate"]
        fn = official[base]["metric_fn"]
        assert fn.__name__ == meta["metric_name"]
        for n in range(1, 101):
            preds = (["", "x", "xy", "XYz", "İ"] * 20)[:n]
            refs = [["x", "y", "z"]] * n
            assert fn(preds, refs) == getattr(metrics, fn.__name__)(preds, refs)


def test_dcp_and_hf_loader(tmp_path):
    import model_loader
    import torch
    import torch.distributed.checkpoint as dcp
    from ruler_eval import decode
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, SmolLM3Config, SmolLM3ForCausalLM

    torch.manual_seed(209)
    folder = tmp_path / "hf"
    config = SmolLM3Config(
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        rope_theta=50000,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=1,
        max_position_embeddings=32,
    )
    hf = SmolLM3ForCausalLM(config)
    hf.save_pretrained(folder)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"<pad>": 0, "<eos>": 1, "unk": 2, **{str(i): i for i in range(3, 128)}},
                unk_token="unk",
            )
        ),
        pad_token="<pad>",
        eos_token="<eos>",
    )
    tok.save_pretrained(folder)
    state = hf.state_dict()
    native = {
        "tok_embeddings.weight": state["model.embed_tokens.weight"],
        "norm.weight": state["model.norm.weight"],
    }
    for i in range(4):
        for source, dest in model_loader.PROJECTIONS.items():
            key = f"layers.{i}._checkpoint_wrapped_module.{source}.weight"
            native[key] = state[f"model.layers.{i}.{dest}.weight"]
    step = tmp_path / "schedule/step-1"
    dcp.save(dict(model=native), checkpoint_id=step, no_dist=True)
    c.write_json(
        step / "progress_milestone.json",
        dict(percent=10, midtrain_state=dict(step=1, rope_theta=2e6)),
    )
    model, tok, info = model_loader.load_model(
        str(step), 65536, folder, device="cpu", dtype=torch.float32
    )
    assert info["rope_theta"] == 2e6 and model.config.max_position_embeddings == 65536
    assert model.config.no_rope_layers == [1, 1, 1, 0]
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert (
        model_loader.hf_key("layers.3.feed_forward._checkpoint_wrapped_module.w2.weight")
        == "model.layers.3.mlp.down_proj.weight"
    )
    for k, v in model.state_dict().items():
        assert torch.equal(state[k], v)
    loaded, tok, info = model_loader.load_model(
        str(folder), 2048, device="cpu", dtype=torch.float32
    )
    assert info["max_position_embeddings"] == 32
    batch = [[3, 5], [4, 6, 7, 9]]
    answers = decode(loaded, tok, batch, 4)
    assert all(answers)
    assert answers == [decode(loaded, tok, [seq], 4)[0] for seq in batch]


def test_atomic_shards(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from results import publish, read_unit, units
    from summarize import summarize

    run = dict(
        protocol=1,
        tags=["tag"],
        data={str(n): dict(count=100) for n in c.RULER_LENGTHS},
        tasks=list(c.RULER_TASKS_13),
        num_shards=4,
        batch_size=1,
        limit=None,
    )
    info = dict(c.checkpoint_info(c.MODEL), tag="tag")
    rows = [dict(index=i, input="q", outputs=["Y", "Z"], pred="Yes", others={}) for i in range(100)]
    root = tmp_path / "checkpoints/tag"

    def worker(i):
        c.write_json(tmp_path / f"run_meta.shard{i}.json", run)
        c.write_json(root / f"info.shard{i}.json", info)
        assigned = units(run)[i::4]
        assert len(assigned) == 13
        for _, length, task in assigned:
            publish(tmp_path, run, info, length, task, rows, 1.0)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
    assert not (root / "info.json").exists() and not list(tmp_path.rglob("*.tmp"))
    marker = root / "seq8192/vt.DONE"
    marker.write_text("partial")
    with pytest.raises(ValueError):
        summarize(tmp_path, True)
    assert "51/52" in (tmp_path / "report.md").read_text()
    marker.unlink()
    with pytest.raises(ValueError, match="Missing DONE"):
        read_unit(tmp_path, run, info, 8192, "vt")
    duplicate = [rows[1], *rows[1:]]
    publish(tmp_path, run, info, 8192, "vt", duplicate, 1)
    with pytest.raises(ValueError):
        summarize(tmp_path, True)
    publish(tmp_path, run, info, 8192, "vt", rows, 1)
    summarize(tmp_path, True)
    assert "COMPLETE  52/52 units, 5200/5200" in (tmp_path / "report.md").read_text()
    assert (tmp_path / "errors.jsonl").stat().st_size == 0
    assert read_unit(tmp_path, run, info, 8192, "vt")["score"] == 50
    assert read_unit(tmp_path, run, info, 8192, "qa_2")["score"] == 100


def test_overflow_and_oom(monkeypatch):
    import ruler_eval
    import torch

    class Tok:
        bos_token_id = None

        def encode(self, text, add_special_tokens):
            return [5] * len(text)

    rows = [
        dict(index=i, input="a" * n, answer_prefix="x", outputs=["X"])
        for i, n in enumerate([5, 3, 8])
    ]

    def decode(model, tok, sequences, budget):
        if len(sequences) > 1:
            raise torch.cuda.OutOfMemoryError()
        return [str(len(sequences[0]))]

    monkeypatch.setattr(ruler_eval, "decode", decode)
    preds = ruler_eval.predict(None, Tok(), rows, "qa_1", 40, 44, 2)
    assert [r["pred"] for r in preds] == ["6", "4", ""]
    assert "exceeds 40" in preds[-1]["error"]


def test_plots(tmp_path):
    import csv

    import matplotlib as mpl
    from PIL import Image
    from plot_ruler import check_fonts, compare, demo, panel_sizes, style, verification
    from pypdf import PdfReader
    from summarize import final_rows

    style()
    demo(tmp_path)
    with (tmp_path / "demo.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 3 * 10 * 4
    verification(
        [dict(r, ckpt_path=c.MODEL) for r in data[:4]], tmp_path / "smollm3_ruler_verification"
    )
    for stem, count in [
        ("demo_final_comparison", 1),
        ("demo_trajectory_10ckpt", 4),
        ("smollm3_ruler_verification", 1),
    ]:
        pdf = tmp_path / f"{stem}.pdf"
        check_fonts(pdf)
        page = PdfReader(pdf).pages[0]
        assert not page.images
        for font in page["/Resources"]["/Font"].get_object().values():
            descriptor = font.get_object()["/DescendantFonts"][0].get_object()["/FontDescriptor"]
            assert descriptor["/FontFile2"].get_data()
            if "Arial" in mpl.rcParams["font.family"]:
                assert "ArialMT" in font.get_object()["/BaseFont"]
        sizes = panel_sizes(page)
        if stem == "smollm3_ruler_verification":
            assert len(sizes) == 2
            sizes = sizes[:1]
            assert 1.35 <= sizes[0][0] / sizes[0][1] <= 1.55
            for value in ("32k (76.35%)", "64k (67.85%)", "61.03% at 128k", "outside this study"):
                assert value in page.extract_text()
        assert len(sizes) == count
        assert all(width > height > 0 and width / height >= 1.25 for width, height in sizes)
        with Image.open(tmp_path / f"{stem}.png") as img:
            assert img.width > img.height and all(round(d) == 300 for d in img.info["dpi"])

    data = [r for r in data if (r["tag"], r["max_seq_length"]) != ("demo0-10", "65536")]
    assert {r["tag"] for r in final_rows(data)} == {"demo0-10", "demo1-10", "demo2-10"}
    with pytest.raises(ValueError, match="65536"):
        compare(data, "final", tmp_path / "incomplete")
    assert not list(tmp_path.glob("incomplete.*"))


@pytest.fixture
def comparison_summaries():
    def rows(tag, offset):
        result = []
        for j, length in enumerate(c.RULER_LENGTHS):
            scores = {task: offset + 3 * i + j / 4 for i, task in enumerate(c.RULER_TASKS_13)}
            result.append(
                dict(
                    tag=tag,
                    ckpt_path=tag,
                    schedule_name="constant",
                    run_name=tag,
                    ckpt_format="hf",
                    step=100,
                    percent=25,
                    rope_theta=50000 if tag == "baseline" else 5000000,
                    max_seq_length=length,
                    mean=sum(scores.values()) / 13,
                    **scores,
                )
            )
        return result

    return rows("baseline", 0), rows(c.MODEL, 55)


@pytest.mark.parametrize("side", ["--input", "--reference_csv"])
@pytest.mark.parametrize(
    "fault",
    ["tag", "ckpt_path", "max_seq_length", "mean", "niah_single_1", " tag\t", "short", "long"],
)
def test_comparison_rejects_malformed_csv(tmp_path, comparison_summaries, side, fault):
    import csv
    import subprocess
    from unittest.mock import patch

    import plot_ruler

    out = tmp_path / "invalid"
    args = ["--mode", "comparison", "--out", str(out)]
    for option, rows in zip(("--input", "--reference_csv"), comparison_summaries, strict=True):
        path = tmp_path / f"{option[2:]}.csv"
        header = list(rows[0])
        records = [list(row.values()) for row in rows]
        if option == side:
            if fault == "short":
                records[-1].pop()
            elif fault == "long":
                records[-1].append("extra")
            else:
                # Leave the last occurrence valid to expose silent overwrites.
                header.insert(0, fault)
                for record in records:
                    record.insert(0, "conflict")
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)
        args.extend([option, str(path)])

    reason = (
        "Ragged CSV row"
        if fault in ("short", "long")
        else f"Duplicate CSV column(s): {fault.strip()}"
    )
    with patch.object(plot_ruler.plt, "subplots") as subplots, pytest.raises(ValueError) as exc:
        plot_ruler.main(args)
    assert str(exc.value).startswith(f"{side}: {reason}")
    subplots.assert_not_called()
    result = subprocess.run(
        [sys.executable, plot_ruler.__file__, *args], capture_output=True, text=True, timeout=60
    )
    assert result.returncode != 0
    assert f"ValueError: {side}: {reason}" in result.stderr
    assert not out.with_suffix(".pdf").exists()
    assert not out.with_suffix(".png").exists()


@pytest.mark.parametrize(
    "contents,reason",
    [
        ("", "Missing CSV header"),
        ("\n", "Missing CSV header"),
        ("tag,\n", "Blank CSV column"),
        ("tag, \t\n", "Blank CSV column"),
        ('tag,mean\n"unclosed,0', "Invalid CSV at line 2"),
    ],
)
def test_read_csv_rows_rejects_invalid_csv(tmp_path, contents, reason):
    from plot_ruler import read_csv_rows

    path = tmp_path / "invalid.csv"
    path.write_text(contents)
    with pytest.raises(ValueError, match=f"^summary: {reason}"):
        read_csv_rows(path)


def test_read_csv_rows_preserves_quoted_values(tmp_path):
    from plot_ruler import read_csv_rows

    path = tmp_path / "summary.csv"
    path.write_text('\ufeff tag , ckpt_path \n" first,\nsecond ",dir\n')
    assert read_csv_rows(path) == [{"tag": " first,\nsecond ", "ckpt_path": "dir"}]


@pytest.mark.parametrize("mode", ["verification", "trajectory", "final"])
def test_plot_modes_reject_duplicate_columns(tmp_path, mode):
    from unittest.mock import patch

    import plot_ruler

    path = tmp_path / "invalid.csv"
    path.write_text("tag,tag\na,b\n")
    out = tmp_path / "invalid"
    with (
        patch.object(plot_ruler.plt, "subplots") as subplots,
        pytest.raises(ValueError, match="^--input: Duplicate CSV column"),
    ):
        plot_ruler.main(["--mode", mode, "--input", str(path), "--out", str(out)])
    subplots.assert_not_called()
    assert not out.with_suffix(".pdf").exists()
    assert not out.with_suffix(".png").exists()


@pytest.mark.parametrize("side", ["--input", "--reference_csv"])
@pytest.mark.parametrize(
    "problem,value,reason",
    [
        ("missing", None, "one row per length"),
        ("duplicate", None, "one row per length"),
        ("max_seq_length", 8192.5, "invalid max_seq_length"),
        ("max_seq_length", 8192.0, "invalid max_seq_length"),
        ("max_seq_length", True, "invalid max_seq_length"),
        ("max_seq_length", "+8192", "invalid max_seq_length"),
        ("max_seq_length", "8_192", "invalid max_seq_length"),
        ("missing_column", None, "blank checkpoint tag"),
        ("tag", None, "blank checkpoint tag"),
        ("all_tags", "", "blank checkpoint tag"),
        ("all_tags", " \t ", "blank checkpoint tag"),
        ("tag", "other", "Inconsistent checkpoint tag"),
        ("ckpt_path", "other/path", "Inconsistent checkpoint ckpt_path"),
        ("schedule_name", "linear", "Inconsistent checkpoint schedule_name"),
        ("run_name", "another-run", "Inconsistent checkpoint run_name"),
        ("ckpt_format", "midtrain_dcp", "Inconsistent checkpoint ckpt_format"),
        ("step", 101, "Inconsistent checkpoint step"),
        ("percent", 50, "Inconsistent checkpoint percent"),
        ("rope_theta", 100000, "Inconsistent checkpoint rope_theta"),
        ("rope_theta", "50000.000000000000001", "Inconsistent checkpoint rope_theta"),
        ("rope_theta", "", "Inconsistent checkpoint rope_theta"),
        ("rope_theta", "invalid", "Invalid rope_theta"),
        ("rope_theta", "inf", "Invalid rope_theta"),
        ("qa_2", "", "invalid score"),
        ("qa_2", "nan", "Expected percentages"),
        ("mean", 42, "Inconsistent 13-task mean"),
    ],
)
def test_comparison_rejects_invalid_summary(
    tmp_path, comparison_summaries, side, problem, value, reason
):
    from unittest.mock import patch

    import plot_ruler
    from summarize import write_csv

    inputs = dict(zip(("--input", "--reference_csv"), comparison_summaries, strict=True))
    rows = inputs[side]
    if problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows[-1] = rows[0]
    elif problem == "max_seq_length":
        rows[0][problem] = value
    elif problem == "missing_column":
        for row in rows:
            del row["tag"]
    elif problem == "all_tags":
        for row in rows:
            row["tag"] = value
    else:
        rows[-1][problem] = value

    out = tmp_path / "invalid"
    args = ["--mode", "comparison", "--out", str(out)]
    for option, summary in inputs.items():
        path = tmp_path / f"{option[2:]}.csv"
        write_csv(path, summary, list(summary[0]))
        args.extend([option, str(path)])
    # Check the original Python types as well as their CSV representations.
    match = f"^{side}: .*{reason}"
    with patch.object(plot_ruler.plt, "subplots") as subplots:
        with pytest.raises(ValueError, match=match):
            plot_ruler.comparison_rows(rows, side)
        with pytest.raises(ValueError, match=match):
            plot_ruler.comparison(*comparison_summaries, out, "A", "B", "Title", "Caption")
        with pytest.raises(ValueError, match=match):
            plot_ruler.main(args)
    subplots.assert_not_called()
    assert not out.with_suffix(".pdf").exists()
    assert not out.with_suffix(".png").exists()


def test_comparison_normalizes_checkpoint_fields(comparison_summaries):
    from plot_ruler import comparison_rows
    from summarize import FIELDS

    rows, _ = comparison_summaries
    expected = comparison_rows(rows)
    rows[0]["max_seq_length"] = " \t8192 "
    for field in FIELDS:
        rows[0][field] = f" \t{rows[0][field]} "
    rows[1]["rope_theta"] = "50000.0"
    rows[2]["rope_theta"] = "5e4"
    assert comparison_rows(rows) == expected
    for row in rows:
        row.update(step=None, percent="")
    assert comparison_rows(rows) == expected


def test_comparison_cli(tmp_path, comparison_summaries):
    from unittest.mock import patch

    import matplotlib as mpl
    import plot_ruler
    from PIL import Image
    from pypdf import PdfReader
    from summarize import write_csv

    data, ref = comparison_summaries
    baseline, archive = tmp_path / "a.csv", tmp_path / "b.csv"
    write_csv(baseline, data[::-1], list(data[0]))
    write_csv(archive, ref[1:] + ref[:1], list(ref[0]))
    out = tmp_path / "comparison"
    args = ["--mode", "comparison", "--input", str(baseline), "--out", str(out)]
    with pytest.raises(SystemExit) as exc:
        plot_ruler.main(args)
    assert exc.value.code == 2
    with patch.object(plot_ruler, "save", wraps=plot_ruler.save) as save:
        plot_ruler.main(
            args
            + [
                "--reference_csv",
                str(archive),
                "--label",
                "Stage 3",
                "--reference_label",
                "Extended model",
                "--title",
                "Context length study",
                "--caption",
                "Equal task weights. Input scores only.",
            ]
        )
    fig = save.call_args.args[0]
    ax, heat, bar = fig.axes
    assert list(ax.get_yticks()) == list(bar.get_xticks()) == [0, 20, 40, 60, 80, 100]
    for line, rows in zip(ax.lines, (data, ref), strict=True):
        assert list(line.get_ydata()) == [row["mean"] for row in rows]
    expected = [[row[task] for row in data] for task in c.RULER_TASKS_13]
    assert heat.collections[0].get_array().tolist() == expected
    assert [label.get_text() for label in heat.get_yticklabels()] == list(c.RULER_TASKS_13)
    assert {t.get_position(): float(t.get_text()) for t in heat.texts} == {
        (j + 0.5, i + 0.5): value for i, row in enumerate(expected) for j, value in enumerate(row)
    }
    assert mpl.rcParams["pdf.fonttype"] == mpl.rcParams["ps.fonttype"] == 42
    page = PdfReader(out.with_suffix(".pdf")).pages[0]
    assert not page.images
    (width, height), _ = plot_ruler.panel_sizes(page)
    assert 1.35 <= width / height <= 1.55
    for value in page["/Resources"]["/Font"].get_object().values():
        font = value.get_object()
        name = "ArialMT" if "Arial" in mpl.rcParams["font.family"] else "Helvetica"
        assert name in font["/BaseFont"]
        child = font["/DescendantFonts"][0].get_object()
        assert child["/Subtype"] == "/CIDFontType2"
        assert child["/FontDescriptor"]["/FontFile2"].get_data()
    text = page.extract_text()
    for phrase in ("Stage 3", "Extended model", "Context length study", "Input scores only."):
        assert phrase in text
    with Image.open(out.with_suffix(".png")) as img:
        assert all(round(d) == 300 for d in img.info["dpi"])

    # The existing verification mode still takes only one CSV and shows model-card values.
    verify = tmp_path / "verify"
    plot_ruler.main(["--mode", "verification", "--input", str(archive), "--out", str(verify)])
    page = PdfReader(verify.with_suffix(".pdf")).pages[0]
    assert "32k (76.35%) and 64k (67.85%)" in page.extract_text()


@pytest.fixture
def local_dataset(tmp_path):
    import json

    data = tmp_path / "data"
    src = data / "seq512"
    meta = dict(
        max_seq_length=512,
        num_samples=2,
        bos_reserved=0,
        tasks=["qa_1", "vt"],
        tokenizer="fixture",
        random_seed=42,
        ruler_commit="fixture",
    )
    c.write_json(src / "data_meta.json", meta)
    c.write_json(src / "tokenizer_fingerprint.json", {"bos_id": None})
    c.atomic(src / "haystack_sha256.txt", "test")
    for task in meta["tasks"]:
        c.atomic(
            src / task / "validation.jsonl",
            "".join(
                json.dumps(dict(index=i, input="abc", answer_prefix=" ", outputs=["É"], length=50))
                + "\n"
                for i in range(2)
            ),
        )
    return data


def test_local_parquet(tmp_path, local_dataset):
    from ruler_data import open_data, rows_for
    from upload_dataset import package

    data = local_dataset
    meta = c.read_json(data / "seq512/data_meta.json")
    stage = tmp_path / "stage"
    stage.mkdir()
    package(data, stage, [512], "owner/dataset")
    local = open_data([512], meta["tasks"], dirs=[data])[512]
    remote = dict(
        folder=stage / "seq512",
        repo="owner/dataset",
        meta=c.read_json(stage / "seq512/data_meta.json"),
    )
    for task in meta["tasks"]:
        assert rows_for(local, task) == rows_for(remote, task)
    offline = open_data([512], meta["tasks"], dirs=[stage])[512]
    assert rows_for(offline, "vt") == rows_for(local, "vt")
    remote["meta"]["task_sha256"]["vt"] = "modified"
    with pytest.raises(ValueError, match="hash mismatch"):
        rows_for(remote, "vt")


@pytest.mark.parametrize(
    "defaults",
    [
        {"num_beams": 2, "num_return_sequences": 2},
        {"no_repeat_ngram_size": 1},
        {
            "do_sample": True,
            "temperature": 0.3,
            "top_k": 3,
            "top_p": 0.5,
            "repetition_penalty": 4.0,
        },
    ],
)
def test_checkpoint_generation_defaults(tmp_path, monkeypatch, defaults):
    import torch
    from results import read_unit
    from ruler_eval import decode, evaluate, parse_args
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        GenerationConfig,
        PreTrainedTokenizerFast,
        SmolLM3Config,
        SmolLM3ForCausalLM,
    )

    torch.manual_seed(194)
    checkpoint = tmp_path / "checkpoint"
    model = SmolLM3ForCausalLM(
        SmolLM3Config(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=4,
            vocab_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
            pad_token_id=0,
            bos_token_id=None,
            eos_token_id=1,
        )
    ).eval()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"<pad>": 0, "<eos>": 1, "unk": 2, **{str(i): i for i in range(3, 16)}},
                unk_token="unk",
            )
        ),
        pad_token="<pad>",
        eos_token="<eos>",
    )
    sequences = [[3], [5, 7, 8]]
    model.generation_config = GenerationConfig(eos_token_id=[1, 15])
    expected = decode(model, tok, sequences, 4)
    assert len(expected) == 2 and all(expected)
    model.generation_config = GenerationConfig(eos_token_id=[1, 15], **defaults)
    model.save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    loaded = SmolLM3ForCausalLM.from_pretrained(checkpoint)
    assert all(getattr(loaded.generation_config, k) == v for k, v in defaults.items())
    assert decode(loaded, tok, sequences, 4) == expected
    assert all(getattr(loaded.generation_config, k) == v for k, v in defaults.items())

    data, out = tmp_path / "data", tmp_path / "output"
    c.write_json(
        data / "data_meta.json",
        dict(
            max_seq_length=128,
            num_samples=1,
            tasks=["qa_1"],
            bos_reserved=0,
        ),
    )
    c.write_json(data / "tokenizer_fingerprint.json", c.tokenizer_fingerprint(tok))
    c.atomic(
        data / "qa_1/validation.jsonl",
        '{"input":"1","answer_prefix":"2","outputs":["12"],"index":0,"length":33}\n',
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ruler_eval.py",
            "--ckpt_path",
            str(checkpoint),
            "--device",
            "cpu",
            "--data_dirs",
            str(data),
            "--out_dir",
            str(out),
            "--seq_lengths",
            "128",
            "--tasks",
            "qa_1",
        ],
    )
    evaluate(parse_args())
    run = c.read_json(out / "run_meta.shard0.json")
    info = c.read_json(out / "checkpoints" / run["tags"][0] / "info.shard0.json")
    config = read_unit(out, run, info, 128, "qa_1")["decoding"]
    assert config["eos_token_id"] == [1, 15] and config["pad_token_id"] == 0
    assert config["use_cache"] and not config["do_sample"] and not config["use_model_defaults"]
    assert config["num_beams"] == config["num_return_sequences"] == 1
    assert config["max_new_tokens"] == 32 and config["no_repeat_ngram_size"] == 0
    assert config["repetition_penalty"] == config["temperature"] == config["top_p"] == 1
    run["decoding"]["no_repeat_ngram_size"] = 1
    with pytest.raises(ValueError, match="Stale"):
        read_unit(out, run, info, 128, "qa_1")


def test_saved_tokenizer_truncation_and_padding(tmp_path):
    import json

    from prepare_data import TokenCounts, validate
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(WordLevel({"pad": 0, "X": 1}, unk_token="X"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="pad")
    tok.backend_tokenizer.enable_truncation(max_length=512)
    tok.backend_tokenizer.enable_padding(length=512, pad_token="pad")
    tok.save_pretrained(tmp_path)
    loaded = c.load_tokenizer(tmp_path)
    backend = loaded.backend_tokenizer
    assert backend.truncation["max_length"] == backend.padding["length"] == 512
    row = dict(index=0, input="X " * 1501, answer_prefix="X", outputs=["X"], length=1534)
    prompt = row["input"] + row["answer_prefix"]
    assert [len(backend.encode(text)) for text in ("X", prompt)] == [512, 512]
    counter = TokenCounts(loaded)
    assert backend.truncation is backend.padding is None
    assert len(counter.text_to_tokens("X")) == 1
    assert len(counter.text_to_tokens(prompt)) == len(c.prompt_ids(loaded, row)) == 1502
    path = tmp_path / "validation.jsonl"
    meta = dict(max_seq_length=2048, num_samples=1, bos_reserved=0)
    c.atomic(path, json.dumps(row))
    validate(path, meta, "qa_1", loaded)
    c.atomic(path, json.dumps(dict(row, length=544)))
    with pytest.raises(ValueError, match="1534 tokens"):
        validate(path, meta, "qa_1", loaded)


@pytest.mark.parametrize(
    "field,value",
    [
        ("outputs", "Paris"),
        ("outputs", []),
        ("outputs", [""]),
        ("outputs", [None]),
        ("outputs", {"Paris": 1}),
        ("outputs", ("Paris",)),
        ("outputs", [["Paris"]]),
        ("input", ["Question"]),
        ("answer_prefix", {"Paris": 1}),
        ("index", False),
        ("length", True),
        ("length", 50.0),
        ("max_seq_length", 512.0),
        ("tokens_to_generate", 32.0),
    ],
)
def test_strict_row_schema(field, value):
    from ruler_data import validate_rows

    row = dict(
        task="qa_1",
        index=0,
        input="Q",
        answer_prefix=" ",
        outputs=["Paris"],
        length=50,
        max_seq_length=512,
        **c.TASKS["qa_1"],
    )
    meta = dict(max_seq_length=512, num_samples=1, bos_reserved=0)
    validate_rows([row], "qa_1", meta)
    row[field] = value
    with pytest.raises(ValueError, match="Invalid sample"):
        validate_rows([row], "qa_1", meta)


def test_invalid_local_references_rejected_everywhere(tmp_path):
    from prepare_data import validate
    from ruler_data import rows_for
    from upload_dataset import package

    folder = tmp_path / "seq512"
    meta = dict(
        max_seq_length=512,
        num_samples=1,
        bos_reserved=0,
        tasks=["qa_1"],
        tokenizer="fixture",
        random_seed=42,
    )
    c.write_json(folder / "data_meta.json", meta)
    path = folder / "qa_1/validation.jsonl"
    c.atomic(path, '{"index":0,"input":"Q","answer_prefix":" ","outputs":"Paris","length":50}\n')
    with pytest.raises(ValueError, match="Invalid sample"):
        validate(path, meta, "qa_1", None)
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ValueError, match="Invalid sample"):
        package(tmp_path, stage, [512], "local/test")
    with pytest.raises(ValueError, match="Invalid sample"):
        rows_for(dict(folder=folder, meta=meta, repo=None), "qa_1")


@pytest.mark.skipif(not os.getenv("RULER_ROOT"), reason="Run setup_ruler.sh first")
@pytest.mark.parametrize(
    "length,task,count,index,reason",
    [
        (192, "fwe", 1, 0, "at least 200 prompt tokens"),
        (248, "fwe", 1, 0, "at least 200 prompt tokens"),
        (1024, "qa_2", 1, 0, "Required documents"),
        (8192, "qa_2", 7406, 7405, "only 7405 questions"),
        (153, "vt", 1, 0, "256 attempts"),
    ],
)
def test_ruler_checkout_bounded_generation(tmp_path, length, task, count, index, reason):
    import subprocess

    script = Path(__file__).resolve().parents[1] / "prepare_data.sh"
    result = subprocess.run(
        [
            "bash",
            str(script),
            "--out",
            str(tmp_path),
            "--seq_lengths",
            str(length),
            "--tasks",
            task,
            "--num_samples",
            str(count),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert f"task={task} length={length} example_index={index}" in result.stderr, result.stderr
    assert reason in result.stderr
    assert not list(tmp_path.rglob("validation.jsonl"))


@pytest.mark.parametrize("missing", [(65536,), c.RULER_LENGTHS])
def test_final_checkpoint_missing_lengths(tmp_path, missing):
    import csv

    from plot_ruler import compare
    from results import publish
    from summarize import summarize

    run = dict(
        protocol=1,
        tags=["demo0-9", "demo0-10"],
        num_shards=1,
        data={str(n): dict(count=1) for n in c.RULER_LENGTHS},
        tasks=list(c.RULER_TASKS_13),
        batch_size=1,
        limit=None,
    )
    c.write_json(tmp_path / "run_meta.shard0.json", run)
    for step, tag in enumerate(run["tags"], 9):
        info = dict(c.checkpoint_info(c.MODEL), tag=tag, step=step, schedule_name="Constant 8k")
        c.write_json(tmp_path / "checkpoints" / tag / "info.shard0.json", info)
        for n in c.RULER_LENGTHS:
            for task in run["tasks"]:
                if step == 10 and n in missing and task == "vt":
                    continue
                rows = [dict(index=0, input="Q", outputs=["Y"], pred="Yes", others={})]
                publish(tmp_path, run, info, n, task, rows, 1)
    with pytest.raises(ValueError, match="errors.jsonl"):
        summarize(tmp_path)
    with (tmp_path / "final_table.csv").open() as f:
        finals = list(csv.DictReader(f))
    assert len(finals) == 4 and {r["tag"] for r in finals} == {"demo0-10"}
    assert [int(r["max_seq_length"]) for r in finals if not r["mean"]] == list(missing)
    assert "demo0-10 | 65536 | missing" in (tmp_path / "final_table.md").read_text()
    with (tmp_path / "summary.csv").open() as f, pytest.raises(ValueError, match="Missing"):
        compare(list(csv.DictReader(f)), "final", tmp_path / "invalid")


@pytest.mark.parametrize(
    "mask", ["", "-1", "0,-1", "NoDevFiles", "1,1", "2,,1", ",2", "0,", "0, 1"]
)
def test_launcher_invalid_masks(tmp_path, mask):
    import subprocess

    script = Path(__file__).resolve().parents[1] / "run_eval.sh"
    probe = tmp_path / "nvidia-smi"
    probe.write_text('#!/bin/sh\ntouch "$PWD/probed"\necho 0\n')
    probe.chmod(0o755)
    env = dict(
        PATH=f"{tmp_path}:{os.environ['PATH']}", EVAL_PYTHON="/bin/echo", CUDA_VISIBLE_DEVICES=mask
    )
    result = subprocess.run(
        ["bash", str(script), "--out_dir", "out"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0 and "CUDA_VISIBLE_DEVICES" in result.stderr
    assert not (tmp_path / "probed").exists() and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "mask,expected,full",
    [
        (None, ["0", "1"], False),
        ("3,1", ["3", "1"], True),
        ("GPU-0abc", ["GPU-0abc"], False),
    ],
)
def test_launcher_visible_devices_and_hint(tmp_path, mask, expected, full):
    import subprocess

    script = Path(__file__).resolve().parents[1] / "run_eval.sh"
    probe = tmp_path / "nvidia-smi"
    probe.write_text('#!/bin/sh\ntouch "$PWD/probed"\necho 0\necho 1\n')
    worker = tmp_path / "worker"
    worker.write_text('#!/bin/sh\necho "$CUDA_VISIBLE_DEVICES"\n')
    for program in (worker, probe):
        program.chmod(0o755)
    env = dict(
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        EVAL_PYTHON=str(worker),
        NUM_NODES="2",
        NODE_RANK="0",
        RULER_FULL=str(int(full)),
    )
    if mask is not None:
        env["CUDA_VISIBLE_DEVICES"] = mask
    result = subprocess.run(
        ["bash", str(script), "--out_dir", "out"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert (tmp_path / "probed").exists() == (mask is None)
    assert ("--require_full" in result.stdout) == full
    assert [
        p.read_text().strip() for p in sorted((tmp_path / "out/logs").glob("shard*.log"))
    ] == expected


@pytest.mark.skipif(not os.getenv("RULER_ROOT"), reason="Run setup_ruler.sh first")
@pytest.mark.parametrize(
    "length,tasks,count",
    [(8192, ["fwe", "qa_2"], 1), (250, ["fwe"], 5), (2048, ["qa_2"], 5)],
)
def test_ruler_checkout_valid_generation(tmp_path, length, tasks, count):
    import subprocess

    from ruler_data import open_data, rows_for

    script = Path(__file__).resolve().parents[1] / "prepare_data.sh"
    result = subprocess.run(
        [
            "bash",
            str(script),
            "--out",
            str(tmp_path),
            "--seq_lengths",
            str(length),
            "--tasks",
            *tasks,
            "--num_samples",
            str(count),
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "Traceback" not in result.stderr
    source = open_data([length], tasks, dirs=[tmp_path])[length]
    for task in tasks:
        rows = rows_for(source, task)
        assert len(rows) == count and all(0 < r["length"] <= length for r in rows)
        if task == "fwe":
            assert all(len(set(r["outputs"])) == len(r["outputs"]) == 3 for r in rows)
        if task == "qa_2" and length == 2048:
            assert rows[2]["length"] == 1625
            assert all("Document 10:" in r["input"] for r in rows)


@pytest.fixture
def eos_checkpoint(tmp_path):
    """A tiny decoder whose next token depends only on its last input token."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, SmolLM3Config, SmolLM3ForCausalLM

    folder = tmp_path / "eos-model"
    vocab = ["4", "stop", "end", "short", "long", "wide", "word", "unk"]
    raw = Tokenizer(WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="unk"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="unk")
    tok.save_pretrained(folder)
    model = SmolLM3ForCausalLM(
        SmolLM3Config(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=4,
            vocab_size=len(vocab),
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=False,
            pad_token_id=None,
            bos_token_id=None,
            eos_token_id=1,
        )
    )
    with torch.no_grad():
        # Residual paths preserve one-hot embeddings. The output head implements
        # short -> 4 -> stop and long -> wide -> word -> end -> stop.
        for weight in model.parameters():
            weight.zero_()
        model.model.embed_tokens.weight.copy_(torch.eye(len(vocab), 32))
        model.model.norm.weight.fill_(1)
        for key, value in [(3, 0), (0, 1), (4, 5), (5, 6), (6, 2), (2, 1)]:
            model.lm_head.weight[value, key] = 1
    model.save_pretrained(folder)
    return folder, tok


@pytest.mark.parametrize("eos", [1, [1, 2], (2, 1)])
def test_first_eos_in_mixed_batch(eos_checkpoint, eos):
    import torch
    from model_loader import load_model
    from ruler_eval import generation_tokens, predict

    folder, _ = eos_checkpoint
    model, tok, _ = load_model(str(folder), device="cpu", dtype=torch.float32)
    assert tok.pad_token_id is tok.eos_token_id is None
    assert tok.encode("4", add_special_tokens=False) == [0]
    assert model.config.eos_token_id == 1
    model.generation_config.eos_token_id = eos
    assert generation_tokens(model, tok)["pad_token_id"] == (1 if eos == 1 else eos[0])
    rows = [
        dict(index=0, input="long ", answer_prefix="short", outputs=["4"]),
        dict(index=1, input="lo", answer_prefix="ng", outputs=["4"]),
    ]
    expected = ["4", "wide word end" if eos == 1 else "wide word"]
    for pad in (None, 0):
        model.config.pad_token_id = pad
        single, batch = [predict(model, tok, rows, "qa_1", 128, 128, size) for size in (1, 2)]
        assert single == batch
        assert [r["pred"] for r in batch] == expected
        assert metrics.score("string_match_part", batch) == 50


def test_pad_and_eos_fallback_order():
    from types import SimpleNamespace

    from ruler_eval import generation_tokens

    tok = SimpleNamespace(pad_token_id=0, eos_token_id=4)
    model = SimpleNamespace(
        config=SimpleNamespace(pad_token_id=6, eos_token_id=3),
        generation_config=SimpleNamespace(eos_token_id=(1, 2)),
    )
    assert generation_tokens(model, tok) == dict(pad_token_id=0, eos_token_id=[1, 2])
    tok.pad_token_id = None
    assert generation_tokens(model, tok)["pad_token_id"] == 6
    model.config.pad_token_id = None
    model.generation_config.eos_token_id = None
    assert generation_tokens(model, tok) == dict(pad_token_id=3, eos_token_id=3)
    model.config.eos_token_id = []
    assert generation_tokens(model, tok) == dict(pad_token_id=4, eos_token_id=4)
    tok.eos_token_id = 0
    assert generation_tokens(model, tok) == dict(pad_token_id=0, eos_token_id=0)
    tok.eos_token_id = None
    assert generation_tokens(model, tok) == dict(pad_token_id=0, eos_token_id=None)


def test_resume_uses_actual_task_content(eos_checkpoint, tmp_path, monkeypatch):
    from unittest.mock import Mock

    import ruler_eval
    from results import read_unit
    from ruler_data import content_hash, local_rows
    from summarize import summarize

    checkpoint, tok = eos_checkpoint
    data, out = tmp_path / "data", tmp_path / "output"
    tasks = ["qa_1", "qa_2"]
    c.write_json(
        data / "data_meta.json",
        dict(max_seq_length=128, num_samples=1, tasks=tasks, bos_reserved=0),
    )
    c.write_json(data / "tokenizer_fingerprint.json", c.tokenizer_fingerprint(tok))
    for task in tasks:
        c.atomic(
            data / task / "validation.jsonl",
            '{"input":"sh","answer_prefix":"ort","outputs":["4"],"index":0,"length":33}\n',
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ruler_eval.py",
            "--ckpt_path",
            str(checkpoint),
            "--device",
            "cpu",
            "--data_dirs",
            str(data),
            "--out_dir",
            str(out),
            "--seq_lengths",
            "128",
            "--tasks",
            *tasks,
        ],
    )
    args = ruler_eval.parse_args()
    ruler_eval.evaluate(args)
    run = c.read_json(out / "run_meta.shard0.json")
    assert run["protocol"] == 3 and run["decoding"]["trim_at_first_eos"]
    folder = out / "checkpoints" / run["tags"][0]
    info = c.read_json(folder / "info.shard0.json")
    before = read_unit(out, run, info, 128, "qa_1")
    other = read_unit(out, run, info, 128, "qa_2")
    assert before["score"] == 100
    source = data / "qa_1/validation.jsonl"
    stat = source.stat()
    source.write_text(source.read_text().replace('"4"', '"6"'))
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert (source.stat().st_size, source.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
    predict = Mock(wraps=ruler_eval.predict)
    monkeypatch.setattr(ruler_eval, "predict", predict)
    ruler_eval.evaluate(args)
    predict.assert_called_once()
    assert predict.call_args.args[3] == "qa_1"
    updated = c.read_json(out / "run_meta.shard0.json")
    after = read_unit(out, updated, info, 128, "qa_1")
    assert after["score"] == 0 and after["signature"] != before["signature"]
    assert after["task_content_sha256"] == content_hash(local_rows(data, "qa_1", 128))
    assert next(c.jsonl(folder / "seq128/qa_1.jsonl"))["outputs"] == ["6"]
    assert read_unit(out, updated, info, 128, "qa_2") == other
    with pytest.raises(ValueError, match="Stale"):
        read_unit(out, run, info, 128, "qa_1")
    summarize(out)
    # A packaged manifest is authoritative. Validate its rows before a cache hit.
    c.write_json(data / "data_meta.json", updated["data"]["128"]["meta"])
    source.write_text(source.read_text().replace('"6"', '"4"'))
    with pytest.raises(ValueError, match="Content hash mismatch"):
        ruler_eval.evaluate(args)
    predict.assert_called_once()


@pytest.mark.parametrize(
    "outputs", [["a"], ["a", "b"], ["a", "b", "b"], ["a", "b", "c", "d"], ["a", "b", ""]]
)
def test_fwe_reference_count(outputs):
    from ruler_data import validate_rows

    row = dict(
        task="fwe",
        index=0,
        input="words",
        answer_prefix=" ",
        outputs=outputs,
        length=201,
        max_seq_length=250,
        **c.TASKS["fwe"],
    )
    meta = dict(max_seq_length=250, num_samples=1, bos_reserved=0)
    with pytest.raises(ValueError, match="Invalid sample"):
        validate_rows([row], "fwe", meta)
    validate_rows([dict(row, outputs=["a", "b", "c"])], "fwe", meta)


@pytest.mark.parametrize(
    "required,initial,expected",
    [
        (10, 16, [16, 10]),
        (10, 10, [10]),
        (10, 6, [10]),
        (1, 20, [20, 10, 1]),
        (10, 10000, [*range(10000, 7450, -10), 10]),
    ],
)
def test_qa_retry_minimum_once(required, initial, expected):
    from prepare_data import qa_doc_counts

    attempts = []
    with pytest.raises(ValueError, match="Required documents"):
        for n in qa_doc_counts(required, initial, 10):
            attempts.append(n)
    assert attempts == expected and len(attempts) <= 256


@pytest.mark.parametrize(
    "script,required",
    [
        ("prepare_data", []),
        ("ruler_eval", ["--ckpt_path", "owner/model", "--out_dir", "unused"]),
        ("upload_dataset", ["--data", "unused"]),
    ],
)
@pytest.mark.parametrize(
    "selection",
    [
        ["--tasks", "qa_1", "fwe", "fwe"],
        ["--seq_lengths", "128", "512", "512"],
        ["--tasks", "qa_1", "fwe", "--tasks", "fwe"],
        ["--seq_lengths", "512", "--seq_lengths", "512"],
    ],
)
def test_duplicate_selection_fails_before_io(monkeypatch, capsys, script, required, selection):
    from unittest.mock import Mock

    import ruler_eval
    import upload_dataset

    api = Mock()
    monkeypatch.setattr(upload_dataset, "HfApi", api)
    monkeypatch.setattr(sys, "argv", [script, *required, *selection])
    with pytest.raises(SystemExit) as error:
        if script == "prepare_data":
            runpy.run_path(str(Path(c.__file__).with_name("prepare_data.py")), run_name="__main__")
        elif script == "ruler_eval":
            ruler_eval.parse_args()
        else:
            upload_dataset.main()
    assert error.value.code == 2 and "Duplicate" in capsys.readouterr().err
    api.assert_not_called()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("metadata", "Duplicate tasks"),
        ("source", "Invalid sample"),
        ("duplicate", "Duplicate .*index"),
        ("missing", "Incorrect task distribution"),
        ("unbalanced", "Incorrect task distribution"),
        ("reference", "Content hash mismatch"),
    ],
)
def test_reject_bad_upload_before_hub(local_dataset, monkeypatch, fault, reason):
    import json
    from unittest.mock import Mock

    import pyarrow as pa
    import pyarrow.parquet as pq
    import upload_dataset

    api = Mock()
    monkeypatch.setattr(upload_dataset, "HfApi", api)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upload_dataset.py",
            "--data",
            str(local_dataset),
            "--seq_lengths",
            "512",
            "--repo_id",
            "local/test",
        ],
    )
    src = local_dataset / "seq512"
    if fault == "metadata":
        meta = c.read_json(src / "data_meta.json")
        meta["tasks"] = ["qa_1", "fwe", "fwe"]
        c.write_json(src / "data_meta.json", meta)
    elif fault == "source":
        path = src / "vt/validation.jsonl"
        first = next(c.jsonl(path))
        c.atomic(path, (json.dumps(first) + "\n") * 2)
    else:
        package = upload_dataset.package

        def corrupt(data, stage, *args):
            package(data, stage, *args)
            path = stage / "seq512/validation.parquet"
            rows = pq.read_table(path).to_pylist()
            if fault == "duplicate":
                rows[-1]["index"] = 0
            elif fault == "missing":
                rows.pop()
            elif fault == "unbalanced":
                rows[-1]["task"] = "qa_1"
            elif fault == "reference":
                rows[-1]["outputs"] = ["X"]
            pq.write_table(pa.Table.from_pylist(rows), path)

        monkeypatch.setattr(upload_dataset, "package", corrupt)
    with pytest.raises(ValueError, match=reason):
        upload_dataset.main()
    api.assert_not_called()
    api.return_value.create_repo.assert_not_called()
    api.return_value.upload_folder.assert_not_called()


def test_staged_subset_verified_before_publication(local_dataset, monkeypatch):
    from unittest.mock import Mock

    import upload_dataset

    events = []
    api = Mock()
    api.return_value.dataset_info.return_value.private = False
    api.return_value.create_repo.side_effect = lambda *a, **kw: events.append("create")
    api.return_value.upload_folder.side_effect = lambda **kw: events.append("upload")
    monkeypatch.setattr(upload_dataset, "HfApi", api)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upload_dataset.py",
            "--data",
            str(local_dataset),
            "--seq_lengths",
            "512",
            "--tasks",
            "vt",
            "--repo_id",
            "local/test",
        ],
    )
    verify = upload_dataset.verify

    def verify_split(repo, revision, stage, lengths, local=False):
        assert c.read_json(stage / "seq512/data_meta.json")["tasks"] == ["vt"]
        if local:
            verify(repo, revision, stage, lengths, local=True)
            events.append("local")
        else:
            events.append("remote")

    monkeypatch.setattr(upload_dataset, "verify", verify_split)
    upload_dataset.main()
    assert events == ["local", "create", "upload", "remote"]


@pytest.mark.parametrize(
    "reverse_tasks,reverse_lengths", [(True, False), (False, True), (True, True)]
)
def test_require_full_permutations(tmp_path, reverse_tasks, reverse_lengths):
    from results import publish, units
    from summarize import summarize

    tasks = list(c.RULER_TASKS_13)
    lengths = list(c.RULER_LENGTHS)
    if reverse_tasks:
        tasks.reverse()
    if reverse_lengths:
        lengths.reverse()
    run = dict(
        protocol=3,
        decoding=dict(trim_at_first_eos=True),
        tags=["tag"],
        data={
            str(n): dict(
                count=100, meta=dict(task_sha256={task: c.digest([n, task]) for task in tasks})
            )
            for n in lengths
        },
        tasks=tasks,
        num_shards=2,
        batch_size=1,
        limit=None,
    )
    info = dict(
        c.checkpoint_info(c.MODEL),
        tag="tag",
        generation_tokens=dict(pad_token_id=1, eos_token_id=1),
    )
    rows = [dict(index=i, input="Q", outputs=["Y"], pred="Y") for i in range(100)]
    for i in range(2):
        c.write_json(tmp_path / f"run_meta.shard{i}.json", run)
        c.write_json(tmp_path / f"checkpoints/tag/info.shard{i}.json", info)
        assigned = units(run)[i::2]
        assert assigned[0] == ("tag", lengths[0], tasks[i])
        for _, length, task in assigned:
            publish(tmp_path, run, info, length, task, rows, 1)
    summarize(tmp_path, require_full=True)
    assert (
        "COMPLETE  52/52 units, 5200/5200 unique predictions"
        in (tmp_path / "report.md").read_text()
    )
    assert not (tmp_path / "errors.jsonl").read_text()

    # All shards must use the same iteration order even for identical sets.
    c.write_json(
        tmp_path / "run_meta.shard1.json", dict(run, data=dict(reversed(run["data"].items())))
    )
    with pytest.raises(ValueError, match="errors.jsonl"):
        summarize(tmp_path, require_full=True)
    assert "Inconsistent run parameters" in (tmp_path / "errors.jsonl").read_text()

    for invalid in [
        dict(run, tasks=tasks[:-1]),
        dict(run, data=dict(list(run["data"].items())[:-1])),
        dict(run, data={**run["data"], "8192": dict(run["data"]["8192"], count=99)}),
    ]:
        for i in range(2):
            c.write_json(tmp_path / f"run_meta.shard{i}.json", invalid)
        with pytest.raises(ValueError, match="errors.jsonl"):
            summarize(tmp_path, require_full=True)
        assert "INCOMPLETE" in (tmp_path / "report.md").read_text()
    for invalid in [
        dict(run, tasks=[*tasks, tasks[1]]),
        dict(run, data={**run["data"], "08192": dict(count=100)}),
    ]:
        c.write_json(tmp_path / "run_meta.shard0.json", invalid)
        with pytest.raises(ValueError, match="Duplicate"):
            summarize(tmp_path, require_full=True)


def test_repeated_json_length_key(tmp_path):
    from summarize import summarize

    (tmp_path / "run_meta.shard0.json").write_text('{"data":{"8192":{},"8192":{}}}')
    with pytest.raises(ValueError, match="Duplicate run metadata key"):
        summarize(tmp_path, require_full=True)
