"""Dynamic sequence training with a prepared HF model and text corpus."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch.distributed as dist
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.tools.logging import logger

from torchtitan_dynamic_seq_len.assets import assets, initialization
from torchtitan_dynamic_seq_len.data.fixed_validation import FixedBudgetValidator
from torchtitan_dynamic_seq_len.data.long_documents import LongDocumentBatchDataLoader
from torchtitan_dynamic_seq_len.dynamic_seq_bs.trainer import DynamicSeqBSTrainer
from torchtitan_dynamic_seq_len.models import model_spec
from torchtitan_dynamic_seq_len.optimizer import ExperimentOptimizers
from torchtitan_dynamic_seq_len.token_metrics import TokenMetricsProcessor
from torchtitan_dynamic_seq_len.token_progress import (
    TokenCheckpointManager,
    TokenPlan,
    progress_increment,
    validate_progress_mode,
)


class ExperimentValidator(FixedBudgetValidator):
    @dataclass(kw_only=True, slots=True)
    class Config(FixedBudgetValidator.Config):
        length_mode: Literal["fixed", "both"] = "fixed"
        """In both mode also evaluate the length of the last completed update."""
        token_intervals: int = 0
        """Positive values select equally spaced token targets, including a baseline at zero."""

    def should_validate(self, step):
        # The trainer evaluates token targets before the checkpoint at the same step.
        return not self.config.token_intervals and super().should_validate(step)

    def _validate(self, model_parts, step, *, extra_metrics=None):
        length = None
        if self.config.length_mode == "both":
            # The baseline has no completed update. Use the first scheduled length.
            length = self.seq_len_scheduler.length_for_step(max(1, step))
        return super()._validate(
            model_parts, step, extra_metrics=extra_metrics, aligned_length=length
        )

    def validate_milestone(self, model_parts, milestone, dump_folder):
        path = Path(dump_folder) / "validation" / f"point-{milestone.index:03d}.json"
        # A restart can replay updates beyond the restored checkpoint. All ranks
        # must make the same decision before entering the validator collectives.
        completed = [path.is_file() if self.dp_rank == 0 else False]
        if self.dp_world_size > 1:
            dist.broadcast_object_list(completed, src=0, group=self._dp_group)
        if completed[0]:
            return
        unit = "tokens" if milestone.flops is None else "flops"
        self.validate(
            model_parts,
            milestone.step,
            extra_metrics={
                "validation_metrics/index": milestone.index,
                f"validation_metrics/target_{unit}": milestone.threshold,
                "validation_metrics/completed_updates": milestone.step,
            },
        )
        if self.dp_rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            receipt = {**milestone.record(), **self.last_result}
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(receipt, indent=2) + "\n")
            temporary.replace(path)


class SequenceExperimentTrainer(DynamicSeqBSTrainer):
    @dataclass(kw_only=True, slots=True)
    class Config(DynamicSeqBSTrainer.Config):
        token_budget: int = 0
        """Budget in nominal tokens. Use it only in tokens mode."""
        progress_mode: str = "tokens"
        """Progress measure: "tokens" or "flops". It sets the budget unit, the
        checkpoint and validation steps, and the W&B x-axis of train and val loss."""
        flops_budget: int = 0
        """Budget in FLOPs. Use it only in FLOPs mode."""
        flops_c1: int = 1
        flops_c2: int = 0
        """One step adds global_batch * (flops_c1 * seq_len + flops_c2 * seq_len**2).
        Tokens mode requires (1, 0). FLOPs mode requires flops_c1 >= 0 and flops_c2 > 0."""
        smoke_test: bool = False

        def validate_progress(self):
            validate_progress_mode(self.progress_mode, self.flops_c1, self.flops_c2)
            if self.progress_mode == "tokens" and self.flops_budget:
                raise ValueError("Tokens mode uses token_budget. Set flops_budget to zero.")
            if self.progress_mode == "flops":
                if self.token_budget:
                    raise ValueError("FLOPs mode uses flops_budget. Set token_budget to zero.")
                if self.smoke_test:
                    raise ValueError("The smoke test supports tokens mode only.")
            # The trainer owns the axis. The metrics config follows the mode.
            self.metrics.x_axis = "n_flops_seen" if self.progress_mode == "flops" else "n_tokens_seen"

        def validate_dynamic(self):
            root, info, val = assets()
            if (not self.validator.enable or self.validator.eval_seq_len != val["sequence_length"]
                    or self.validator.token_budget != val["token_budget"]
                    or Path(self.validator.artifact_path) != root / "validation"):
                raise ValueError("Use the validation settings in the prepared bundle")
            if (self.dataloader.packing != "stream" or self.dataloader.infinite
                    or Path(self.dataloader.dataset_path) != root
                    or self.dataloader.expected_manifest_sha256 != info["hashes"]["manifest.json"]
                    or val["source"]["manifest_sha256"] != self.dataloader.expected_manifest_sha256):
                raise ValueError("The dataset, validation split or packing policy changed")
            if self.validator.eval_seq_len > self.training.seq_len:
                raise ValueError("training.seq_len must also cover the validation length")
            if self.training.seq_len > info["hf"]["max_position_embeddings"]:
                raise ValueError("Training length exceeds model context")
            if Path(self.hf_assets_path) != root / "model":
                raise ValueError("Use the paired model tokenizer")
            if any(getattr(self.checkpoint, key) != value
                   for key, value in initialization(root, info).items()):
                raise ValueError("Checkpoint initialization differs from the selected model")
            if not self.metrics.enable_wandb or not isinstance(self.metrics, TokenMetricsProcessor.Config):
                raise ValueError("The main experiment requires W&B and TokenMetricsProcessor.")
            if not isinstance(self.checkpoint, TokenCheckpointManager.Config):
                raise ValueError("The main experiment requires ten token checkpoint milestones.")
            self.checkpoint.validate_policy()
            self.validate_progress()
            lengths = super(SequenceExperimentTrainer.Config, self).validate_dynamic()
            self.build_token_plan(lengths)
            return lengths

        def build_token_plan(self, lengths=None):
            lengths = lengths or self.seq_len_scheduler.build(self.training.steps)
            batches = self.batch_size_scheduler.build(self.training.steps)
            if self.smoke_test:
                if self.validator.token_intervals:
                    raise ValueError("Smoke uses step-based validation. Set validator.token_intervals to zero.")
                actual_lengths = [lengths.length_for_step(s) for s in range(1, self.training.steps + 1)]
                global_batch = self.training.global_batch_size
                if any(batches.value_for_step(s) != global_batch for s in range(1, 9)):
                    raise ValueError("The smoke requires constant global batch size")
                return TokenPlan.smoke((global_batch * length for length in actual_lengths), self.token_budget)
            shapes = [(batches.value_for_step(step), lengths.length_for_step(step))
                      for step in range(1, self.training.steps + 1)]
            tokens = [progress_increment(batch, length) for batch, length in shapes]
            if self.progress_mode == "tokens":
                return TokenPlan.build(tokens, self.token_budget,
                                       validation_intervals=self.validator.token_intervals)
            c1, c2 = self.flops_c1, self.flops_c2
            return TokenPlan.build(
                [progress_increment(batch, length, c1, c2) for batch, length in shapes],
                self.flops_budget,
                validation_intervals=self.validator.token_intervals,
                token_increments=tokens,
                coefficients=(c1, c2),
            )

    def __init__(self, config):
        config.validate_dynamic()
        self.token_plan = config.build_token_plan()
        self.validation_by_step = {point.step: point for point in self.token_plan.validations}
        self.smoke_stop_after = int(os.environ.get("DYNAMIC_SEQ_LEN_SMOKE_STOP_AFTER", "0"))
        if self.smoke_stop_after and (not config.smoke_test or self.smoke_stop_after not in (2, 4, 6)):
            raise ValueError("Controlled smoke interruption requires a checkpoint at step 2, 4, or 6.")
        if self.token_plan.unit == "flops":
            c1, c2 = self.token_plan.coefficients
            logger.warning(
                "progress_mode=flops: budget, checkpoints, validation steps, and the W&B x-axis "
                "of train and val loss use n_flops_seen = sum of global_batch * "
                f"({c1} * seq_len + {c2} * seq_len**2). flops_budget={self.token_plan.budget}. "
                "n_tokens_seen is still logged.")
        super().__init__(config)
        self.validator.seq_len_scheduler = self.seq_len_scheduler
        if self.validator.artifact.manifest_sha256 != assets()[1]["hashes"]["validation/manifest.json"]:
            raise ValueError("Validation windows differ from the prepared artifact.")
        self._attach_progress_metrics()

    def _attach_progress_metrics(self):
        if self.token_plan.unit == "flops":
            self.metrics_processor.flops_for_tokens = self.token_plan.progress_for_tokens
        self.metrics_processor.set_training_tokens(self.nominal_tokens_seen)

    @property
    def nominal_tokens_seen(self):
        # Full microbatches give equal nominal counts on every replicated DP rank.
        # The inherited schedule signature rejects a changed DP degree on recovery.
        return self.ntokens_seen * self.parallel_dims.dp_replicate

    def train_step(self, data_iterator):
        if self.step == 1 and 0 in self.validation_by_step:
            # TorchTitan loads the checkpoint before entering the first update.
            self.validator.validate_milestone(
                self.model_parts, self.validation_by_step[0], self.config.dump_folder
            )
        try:
            result = super().train_step(data_iterator)
            if self.nominal_tokens_seen != self.token_plan.tokens[self.step]:
                raise RuntimeError("Training token count differs from the scheduled prefix.")
        finally:
            self.metrics_processor.set_training_tokens(self.nominal_tokens_seen)
        if self.step in self.validation_by_step:
            self.validator.validate_milestone(
                self.model_parts, self.validation_by_step[self.step], self.config.dump_folder
            )
        return result

    def _progress_state(self, tokens):
        plan = self.token_plan
        flops = plan.unit == "flops"
        state = {"token_budget": 0 if flops else plan.budget,
                 "checkpoint_steps": [item.step for item in plan.milestones],
                 "nominal_tokens_seen": tokens}
        if flops:
            # Tokens mode keeps the original checkpoint keys.
            state.update(progress_mode="flops", flops_budget=plan.budget,
                         flops_coefficients=list(plan.coefficients),
                         n_flops_seen=plan.progress_for_tokens(tokens))
        return state

    def state_dict(self):
        return {**super().state_dict(), **self._progress_state(self.nominal_tokens_seen)}

    def load_state_dict(self, state_dict):
        step = state_dict["step"]
        plan = self.token_plan
        valid = (0 <= step < len(plan.cumulative)
                 and state_dict.get("progress_mode", "tokens") == plan.unit
                 and state_dict["ntokens_seen"] * self.parallel_dims.dp_replicate
                 == state_dict.get("nominal_tokens_seen"))
        if valid:
            expected = self._progress_state(plan.tokens[step])
            valid = all(state_dict.get(key) == value for key, value in expected.items())
        if not valid:
            raise ValueError("Checkpoint progress budget or cumulative count differs from this run.")
        super().load_state_dict(state_dict)
        self._attach_progress_metrics()

    def train(self):
        super().train()
        stopped = getattr(self, "smoke_stop_after", 0)
        progress = self.token_plan.progress_for_tokens(self.nominal_tokens_seen)
        if progress < self.token_plan.budget and not (stopped and self.step == stopped):
            raise RuntimeError("Training stopped before the budget. Check data exhaustion.")

    def should_continue_training(self):
        stop = getattr(self, "smoke_stop_after", 0)
        return super().should_continue_training() and (not stop or self.step < stop)


def portable() -> SequenceExperimentTrainer.Config:
    root, info, val = assets()
    model = info["spec"]["model"]
    config = SequenceExperimentTrainer.Config(
        model_spec=model_spec(info["hf"], model.get("attention", "varlen")),
        hf_assets_path=str(root / "model"),
        loss=ChunkedLossWrapper.Config(num_chunks=8,
                loss_fn=CrossEntropyLoss.Config(global_vocab_size=info["hf"]["vocab_size"])),
        optimizer=ExperimentOptimizers.Config(method="adamw"),
        dataloader=LongDocumentBatchDataLoader.Config(
            dataset_path=str(root), expected_manifest_sha256=info["hashes"]["manifest.json"],
            packing="stream", infinite=False, pin_memory=True),
        training=TrainingConfig(steps=0, local_batch_size=1, global_batch_size=-1,
                                seq_len=val["sequence_length"], max_norm=1.0),
        lr_scheduler=LRSchedulersContainer.Config(),
        metrics=TokenMetricsProcessor.Config(log_freq=1),
        validator=ExperimentValidator.Config(
            enable=True, length_mode="both", artifact_path=str(root / "validation"),
            token_budget=val["token_budget"], eval_seq_len=val["sequence_length"], eval_local_batch_size=2),
        checkpoint=TokenCheckpointManager.Config(**initialization(root, info)),
        activation_checkpoint=SelectiveAC.Config(),
        debug=DebugConfig(seed=42, deterministic=False),
    )
    config.parallelism.data_parallel_replicate_degree = int(os.environ.get("WORLD_SIZE", "1"))
    config.parallelism.data_parallel_shard_degree = 1
    return config
