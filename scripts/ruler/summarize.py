"""Merge the per-checkpoint results of ruler_eval.py into tables and a report.

Usage: python scripts/ruler/summarize.py OUT_DIR [--checkpoint_list LIST]

Writes in OUT_DIR:
  summary.csv      one row per checkpoint x sequence length x task (all checkpoints; for curves)
  final_table.csv  one row per run: its last evaluated checkpoint, scores per length x task
  final_table.md   the same table in Markdown
  errors.jsonl     all errors
  report.md        settings, completeness, anomalies, RULER evaluate.py cross-check, examples

With --checkpoint_list, checkpoints in the list without a DONE file are reported as missing.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import checkpoint_tag, read_checkpoint_list  # noqa: E402

FIELDS = ["run_name", "run_dir", "step", "nominal_tokens_seen", "ntokens_seen", "is_final",
          "max_seq_length", "task", "expected", "processed", "errors", "score", "ruler_evaluate_score",
          "metric", "eval_seconds", "empty_preds", "hit_max_new", "status", "checkpoint", "tag"]


def short(text, head=160, tail=240):
    text = (text or "").replace("\n", "\\n")
    return text if len(text) <= head + tail + 5 else f"{text[:head]} … {text[-tail:]}"


def ruler_evaluate_scores(sdir):
    """Scores from RULER evaluate.py summary.csv (rows: Tasks, Score, Nulls), if it ran."""
    scores = {}
    for path in (sdir / "ruler_format").glob("summary*.csv"):  # summary-<task>.csv for one task
        table = {row[0]: row[1:] for row in list(csv.reader(path.open()))[1:]}
        scores.update({t: float(s) for t, s in zip(table.get("Tasks", []), table.get("Score", []))})
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--checkpoint_list", type=Path)
    args = parser.parse_args()
    out = args.out_dir

    rows, errors, infos = [], [], {}
    for cdir in sorted((out / "checkpoints").glob("*")):
        if not (cdir / "rows.json").exists():
            continue
        info = json.loads((cdir / "info.json").read_text())
        infos[cdir.name] = {**info, "done": (cdir / "DONE").exists()}
        errors += json.loads((cdir / "errors.json").read_text())
        for row in json.loads((cdir / "rows.json").read_text()):
            state = info.get("train_state") or {}
            row.update(nominal_tokens_seen=state.get("nominal_tokens_seen"),
                       ntokens_seen=state.get("ntokens_seen"))
            official = ruler_evaluate_scores(cdir / f"seq{row['max_seq_length']}")
            row["ruler_evaluate_score"] = official.get(row["task"])
            rows.append(row)

    # The final checkpoint of a run is its largest evaluated step.
    last = defaultdict(int)
    for row in rows:
        if row["step"] is not None and row["score"] is not None:
            last[row["run_dir"]] = max(last[row["run_dir"]], row["step"])
    for row in rows:
        row["is_final"] = row["step"] == last.get(row["run_dir"])
    rows.sort(key=lambda r: (r["run_name"], r["run_dir"], r["step"] or 0, r["max_seq_length"], r["task"]))

    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with open(out / "errors.jsonl", "w") as f:
        for e in errors:
            f.write(json.dumps(e) + "\n")

    # Final-checkpoint table: one row per run.
    lengths = sorted({r["max_seq_length"] for r in rows})
    tasks = sorted({r["task"] for r in rows})
    cols = [(L, t) for L in lengths for t in tasks]
    table = defaultdict(dict)
    for row in rows:
        if row["is_final"]:
            key = (row["run_name"], row["run_dir"], row["step"], row["nominal_tokens_seen"])
            table[key][(row["max_seq_length"], row["task"])] = row["score"]
    header = (["run_name", "run_dir", "step", "nominal_tokens_seen"]
              + [f"{t}@{L}" for L, t in cols] + [f"mean@{L}" for L in lengths])
    final_rows = []
    for key, scores in sorted(table.items()):
        means = []
        for L in lengths:
            vals = [scores.get((L, t)) for t in tasks]
            means.append(round(sum(vals) / len(vals), 2) if all(v is not None for v in vals) else None)
        final_rows.append(list(key) + [scores.get(c) for c in cols] + means)
    with open(out / "final_table.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + final_rows)
    md = ["| " + " | ".join(h for h in header if h != "run_dir") + " |",
          "|" + "---|" * (len(header) - 1)]
    for r in final_rows:
        md.append("| " + " | ".join("" if v is None else str(v) for i, v in enumerate(r) if i != 1) + " |")
    (out / "final_table.md").write_text("\n".join(md) + "\n")

    # Report.
    metas = sorted(out.glob("run_meta.shard*.json"))
    meta = json.loads(metas[0].read_text()) if metas else {}
    listed = read_checkpoint_list(args.checkpoint_list) if args.checkpoint_list else []
    missing = [c for c in listed if not infos.get(checkpoint_tag(c), {}).get("done")]
    mismatch = [r for r in rows if r["ruler_evaluate_score"] is not None and r["score"] is not None
                and abs(r["ruler_evaluate_score"] - r["score"]) > 1e-6]
    no_official = [r for r in rows if r["score"] is not None and r["ruler_evaluate_score"] is None]
    kv = [(tag, i.get("kv_check")) for tag, i in infos.items() if i.get("kv_check")]
    lines = [f"# RULER evaluation: {out}", "",
             f"- RULER commit `{meta.get('ruler_commit')}`; repo commit `{meta.get('repo_commit')}`",
             f"- Tokenizer: `{(meta.get('tokenizer') or {}).get('path')}` "
             f"(tokenizer.json sha256 `{(meta.get('tokenizer') or {}).get('tokenizer_json_sha256')}`)",
             "- Data: " + "; ".join(f"`{d['dir']}` (seq {d['max_seq_length']}, {d['num_samples']}/task)"
                                     for d in meta.get("data", [])),
             "- Output budget: " + ", ".join(f"{t}={c['tokens_to_generate']}"
                                              for t, c in (meta.get("tasks") or {}).items()),
             f"- Decoding: {meta.get('decoding')}", f"- GPU: {meta.get('gpu')}; torch {meta.get('torch')}",
             "", "## Completeness", "",
             f"- Checkpoints with results: {len(infos)}; finished (DONE): "
             f"{sum(i['done'] for i in infos.values())}",
             f"- Listed but not finished: {len(missing)}" if listed else "- No checkpoint list given.",
             *[f"  - `{c}`" for c in missing],
             f"- Rows with errors > 0: {sum(1 for r in rows if r['errors'])}",
             f"- Empty predictions: {sum(r.get('empty_preds') or 0 for r in rows)}; "
             f"outputs that used the full budget without EOS: {sum(r.get('hit_max_new') or 0 for r in rows)} "
             f"of {sum(r['processed'] for r in rows)}",
             f"- RULER evaluate.py cross-check: {len(mismatch)} score mismatches, "
             f"{len(no_official)} rows without an evaluate.py result",
             "- KV cache check (max |logit diff| / argmax agree / max choice gap): "
             + (", ".join(f"{d['max_abs_logit_diff']:.3f}/{d['argmax_agree']}/{d.get('max_choice_gap', float('nan')):.3f}" for _, d in kv[:20])
                + (" …" if len(kv) > 20 else "") if kv else "none"),
             "", "## Errors", ""]
    lines += [f"- `{e.get('checkpoint')}` seq{e.get('max_seq_length', '')} {e.get('task') or ''} "
              f"{e.get('index') if e.get('index') is not None else ''}: {e['error'][:300]}"
              for e in errors[:100]] or ["None."]
    lines += ["", "## Final checkpoints", "", *md, "", "## Examples (final checkpoint of the first run)", ""]
    final_tags = [r["tag"] for r in rows if r["is_final"] and r["score"] is not None]
    if final_tags:
        cdir = out / "checkpoints" / final_tags[0]
        for sfile in sorted(cdir.glob("seq*/*.jsonl")):
            recs = [json.loads(line) for line in sfile.read_text().splitlines()][:2]
            data_dir = next((d["dir"] for d in meta.get("data", [])
                             if f"seq{d['max_seq_length']}" == sfile.parent.name), None)
            lines.append(f"### {final_tags[0]} / {sfile.parent.name} / {sfile.stem}")
            for rec in recs:
                inp = ""
                if data_dir:
                    for line in open(Path(data_dir) / sfile.stem / "validation.jsonl"):
                        d = json.loads(line)
                        if d["index"] == rec["index"]:
                            inp = d["input"] + d["answer_prefix"]
                            break
                lines += ["", f"- index {rec['index']}, input tokens {rec['input_tokens']}, "
                              f"generated {rec['generated_tokens']}, eos {rec['stopped_on_eos']}",
                          f"  - input: `{short(inp)}`", f"  - reference: `{rec['outputs']}`",
                          f"  - model: `{short(rec['pred'], 300, 80)}`"]
            lines.append("")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} rows -> {out / 'summary.csv'}; {len(final_rows)} runs -> {out / 'final_table.csv'}; "
          f"{len(errors)} errors; {len(missing)} listed checkpoints not finished; "
          f"{len(mismatch)} evaluate.py mismatches")


if __name__ == "__main__":
    main()
