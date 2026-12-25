"""Fixed-length monitor builders using the same model and validation assets as training."""

import os

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.config import TrainingConfig

from torchtitan_dynamic_seq_len.assets import assets, initialization
from torchtitan_dynamic_seq_len.data.fixed_validation import FixedBudgetValidator
from torchtitan_dynamic_seq_len.data.long_documents import LongDocumentDataLoader
from torchtitan_dynamic_seq_len.grad_var.metrics import GradVarMetricsProcessor
from torchtitan_dynamic_seq_len.grad_var.trainer import GradVarTrainer
from torchtitan_dynamic_seq_len.grad_var.validation import XValidator
from torchtitan_dynamic_seq_len.models import model_spec
from torchtitan_dynamic_seq_len.optimizer import ExperimentOptimizers
from torchtitan_dynamic_seq_len.seq_grad.metrics import SeqGradMetricsProcessor
from torchtitan_dynamic_seq_len.seq_grad.trainer import SeqGradTrainer


def _monitor(trainer, metrics, validator, packing):
    root, info, val = assets()
    data = LongDocumentDataLoader.Config(
        dataset_path=str(root),
        expected_manifest_sha256=info["hashes"]["manifest.json"],
        packing=packing,
        infinite=False,
        pin_memory=True,
    )
    config = trainer.Config(
        model_spec=model_spec(info["hf"], "flex"),
        hf_assets_path=str(root / "model"),
        loss=ChunkedLossWrapper.Config(
            num_chunks=8,
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=info["hf"]["vocab_size"]),
        ),
        optimizer=ExperimentOptimizers.Config(method="adamw"),
        dataloader=data,
        training=TrainingConfig(seq_len=val["sequence_length"], local_batch_size=1),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=0, decay_type="linear", min_lr_factor=1.0
        ),
        metrics=metrics.Config(log_freq=1),
        validator=validator.Config(
            enable=True,
            freq=50,
            dataloader=data,
            artifact_path=str(root / "validation"),
            eval_seq_len=val["sequence_length"],
            token_budget=val["token_budget"],
            eval_local_batch_size=1,
        ),
        checkpoint=CheckpointManager.Config(
            enable=True, last_save_model_only=False, **initialization(root, info)
        ),
    )
    config.parallelism.data_parallel_replicate_degree = int(os.environ.get("WORLD_SIZE", "1"))
    config.parallelism.data_parallel_shard_degree = 1
    return config


def grad_var() -> GradVarTrainer.Config:
    config = _monitor(GradVarTrainer, GradVarMetricsProcessor, XValidator, "none")
    config.grad_var_monitor.enable = True
    config.grad_var_monitor.mode = "x"
    return config


def seq_grad() -> SeqGradTrainer.Config:
    return _monitor(SeqGradTrainer, SeqGradMetricsProcessor, FixedBudgetValidator, "stream")
