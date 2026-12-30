"""Time a real 64k prefill and greedy generation before multi-GPU evaluation."""

import argparse
import time

import torch
import transformers
from common import HF_DATASET_REPO, MODEL, RULER_LENGTHS, TASKS, prompt_ids
from model_loader import load_model
from ruler_data import open_data, rows_for
from ruler_eval import decode


def timed(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = call()
    torch.cuda.synchronize()
    return time.perf_counter() - start, output


@torch.inference_mode()
def benchmark(revision, dirs):
    print(torch.__version__, transformers.__version__, torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for benchmark.py")
    ngpu = torch.cuda.device_count()
    print(f"{ngpu}x {torch.cuda.get_device_name()}")
    model, tok, info = load_model(MODEL, 65536, device="cuda:0")
    print(
        f"model max_position_embeddings={info['max_position_embeddings']} "
        f"bos_token_id={tok.bos_token_id}"
    )
    task = "niah_single_1"
    source = open_data([65536], [task], None if dirs else HF_DATASET_REPO, dirs, revision)[65536]
    ids = prompt_ids(tok, rows_for(source, task)[0])
    budget = TASKS[task]["tokens_to_generate"]
    x = torch.tensor([ids], device=model.device)
    decode(model, tok, [ids[:128]], 4)
    torch.cuda.reset_peak_memory_stats()
    pre, _ = timed(lambda: model(x, logits_to_keep=1, use_cache=True).logits.shape)
    total, answers = timed(lambda: decode(model, tok, [ids], budget))
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"64k prompt={len(ids)} prefill={pre:.3f}s full={total:.3f}s "
        f"prefill_rate={len(ids) / pre:.1f} tok/s peak={peak:.2f} GiB "
        f"output_chars={len(answers[0].strip())}"
    )
    # Approximate shorter prefills with linear scaling and keep full decode time.
    seconds = (
        sum((pre * n / 65536 + max(0, total - pre)) * len(TASKS) * 100 for n in RULER_LENGTHS)
        / ngpu
    )
    print(
        f"Projected GPU phase {seconds / 3600:.2f} h for {ngpu} GPUs, "
        "excluding setup and tokenization"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset_revision")
    data.add_argument("--data_dirs", nargs="+")
    a = p.parse_args()
    benchmark(a.dataset_revision, a.data_dirs)
