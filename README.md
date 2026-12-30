# Dynamic sequence length training

Train a causal language model on a changing sequence length and batch size.
The example starts from SmolLM2-135M and its tokenizer, packs WikiText-2 documents,
and checks that restoring step 4 produces exactly the same step 8 as uninterrupted training.

1. Follow the [setup and Slurm guide](docs/codebase_kick_off/getting_started.md).
2. Edit [the experiment YAML](configs/smoke.yaml) to select a model, corpus and validation split.
3. Use [formal training](docs/formal_training.md) for token or FLOPs budgets and resume.
4. Use [RULER](scripts/ruler/README.md) for Hugging Face models and SmolLM3
   checkpoints from `scripts/Mid-training/`. The evaluator cannot load the
   distributed checkpoints from `scripts/train.py` directly.

## Boundaries and supported models

The launcher uses the pinned TorchTitan version on one node, with one GPU or replicated
data parallelism. The HF importer builds dense Llama or Qwen3 decoders with standard
SiLU, full causal attention, and a fast tokenizer from the same snapshot. Use standard
safetensors for pretrained weights. Unsupported architectures, custom remote code,
quantized checkpoints, MoE and sliding-window attention need separate adapters.
Only the example model has been exercised through the complete workflow.

Training packs documents and their tails into fixed-size windows. Each document gets
a BOS and EOS. A document start resets positions to zero. Varlen or Flex attention
isolates each fragment and applies causal attention inside it. The label for predicting
the next document's BOS is ignored, as are padded targets. The final token of a window
can still predict a token in the next window of the same document. Validation uses
a frozen set of packed windows and counts only valid labels. By default the main
trainer logs both `validation_metrics/loss_fixed` at the frozen window length and
`validation_metrics/loss_aligned` at the last completed update's training length.
Use [fixed-length loss](docs/formal_training.md#validation-lengths) to compare schedules.

The [schedule archive](docs/sl_schedule_docs/) contains historical experiment designs.
Its model names, data references, budgets and submission settings describe earlier runs.
Use the current YAML and the guides above to launch new experiments.

See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
