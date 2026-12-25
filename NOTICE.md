# Source and assets

This project builds on PyTorch TorchTitan by Meta Platforms and its affiliates.
The [license](LICENSE) covers the derived source code. Retain the copyright
notices when redistributing it. The exact upstream revision is in
[requirements-lock.txt](requirements-lock.txt).

The preparation script retrieves the model, tokenizer and dataset selected in the
experiment YAML. The example uses [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
and [WikiText](https://huggingface.co/datasets/Salesforce/wikitext).
Check the upstream terms for the assets you select. The RULER setup fetches
[NVIDIA RULER](https://github.com/NVIDIA/RULER) into its own workspace.
Keep downloaded assets outside the Git checkout.
