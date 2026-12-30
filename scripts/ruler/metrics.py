"""NVIDIA RULER synthetic metrics (Apache-2.0, db43f92), including task rounding."""

import re


def postprocess_pred(text, task_config=None):
    return re.sub(r"[\x00-\x1f]", "\n", text.strip()).strip()


def string_match_all(preds, refs):
    fractions = [sum(r.lower() in p.lower() for r in ref) / len(ref) for p, ref in zip(preds, refs)]
    return round(sum(fractions) / len(preds) * 100, 2)


def string_match_part(preds, refs):
    hits = [max(r.lower() in p.lower() for r in ref) for p, ref in zip(preds, refs)]
    return round(sum(hits) / len(preds) * 100, 2)


def score(metric, rows):
    fn = {"string_match_all": string_match_all, "string_match_part": string_match_part}[metric]
    return fn([postprocess_pred(r["pred"]) for r in rows], [r["outputs"] for r in rows])
