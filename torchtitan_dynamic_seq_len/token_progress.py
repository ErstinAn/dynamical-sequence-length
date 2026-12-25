"""Plan ten complete checkpoints from a cumulative training progress measure.

The progress measure is nominal tokens (the default) or nominal FLOPs. For a
step with global batch ``b`` and sequence length ``s``, one step adds
``b * s`` tokens, or ``b * (c1 * s + c2 * s**2)`` FLOPs. The budget, the
checkpoint steps, and the validation steps use the selected measure.
"""

import json
from bisect import bisect_left
from dataclasses import asdict, dataclass
from pathlib import Path

import torch.distributed as dist
from torchtitan.components.checkpoint import TRAIN_STATE, AsyncMode, CheckpointManager

PROGRESS_MODES = ("tokens", "flops")


def validate_progress_mode(mode, c1, c2):
    """Check the measure. Tokens mode is the special case c1 = 1, c2 = 0."""
    if mode not in PROGRESS_MODES:
        raise ValueError(f"progress_mode must be one of {PROGRESS_MODES}, not {mode!r}.")
    if any(type(value) is not int for value in (c1, c2)):
        raise ValueError("flops_c1 and flops_c2 must be integers. Scale both to remove fractions.")
    if mode == "tokens" and (c1, c2) != (1, 0):
        raise ValueError("Tokens mode requires flops_c1 = 1 and flops_c2 = 0. "
                         "Set progress_mode to flops to use other coefficients.")
    if mode == "flops" and (c1 < 0 or c2 <= 0):
        raise ValueError("FLOPs mode requires flops_c1 >= 0 and flops_c2 > 0. "
                         "With flops_c2 = 0 the measure is proportional to tokens.")


def progress_increment(batch, length, c1=1, c2=0):
    """Return one step of the measure: batch * (c1 * length + c2 * length**2)."""
    return batch * (c1 * length + c2 * length * length)


@dataclass(frozen=True)
class TokenMilestone:
    """A step where the measure first reaches a threshold.

    ``threshold`` and ``excess`` use the plan unit. ``tokens`` is always the
    cumulative nominal token count. ``flops`` is set only in FLOPs mode.
    """
    index: int
    step: int
    threshold: int
    tokens: int
    excess: int
    flops: int | None = None

    def record(self):
        # Tokens mode keeps the original receipt fields.
        record = asdict(self)
        if self.flops is None:
            record.pop("flops")
        else:
            record["unit"] = "flops"
        return record


@dataclass(frozen=True)
class TokenPlan:
    budget: int
    cumulative: tuple[int, ...]
    milestones: tuple[TokenMilestone, ...]
    validations: tuple[TokenMilestone, ...] = ()
    unit: str = "tokens"
    token_cumulative: tuple[int, ...] = ()
    """Cumulative nominal tokens. Empty in tokens mode, where it equals ``cumulative``."""
    coefficients: tuple[int, int] = (1, 0)

    @property
    def tokens(self):
        return self.token_cumulative or self.cumulative

    def progress_for_tokens(self, tokens):
        """Return the cumulative measure at the step boundary with this token count."""
        index = bisect_left(self.tokens, tokens)
        if index == len(self.tokens) or self.tokens[index] != tokens:
            raise ValueError("Token count is not at a step boundary of the schedule.")
        return self.cumulative[index]

    @classmethod
    def smoke(cls, increments, budget):
        increments = list(increments)
        if len(increments) != 8 or any(type(x) is not int or x <= 0 for x in increments):
            raise ValueError("The smoke test requires eight complete optimizer steps.")
        cumulative = [0]
        for value in increments:
            cumulative.append(cumulative[-1] + value)
        if type(budget) is not int or budget != cumulative[-1]:
            raise ValueError("Smoke token_budget must equal its complete eight-step schedule.")
        milestones = tuple(TokenMilestone(i, step, cumulative[step], cumulative[step], 0)
                           for i, step in enumerate((2, 4, 6, 8), 1))
        return cls(budget, tuple(cumulative), milestones)

    @classmethod
    def build(cls, increments, budget, validation_intervals=0, *,
              token_increments=None, coefficients=None):
        """Use ``increments`` as the measure.

        Tokens mode gives no ``token_increments``. FLOPs mode gives the FLOP
        increments, the token increments of the same steps, and (c1, c2).
        """
        flops = token_increments is not None
        name = "flops_budget" if flops else "token_budget"
        if type(budget) is not int or budget < 10:
            raise ValueError(f"Set {name} to an integer of at least 10.")

        def accumulate(values, what):
            total = [0]
            for value in values:
                if type(value) is not int or value < 1:
                    raise ValueError(f"Each optimizer step must have a positive integer {what} count.")
                total.append(total[-1] + value)
            return total

        cumulative = accumulate(increments, "FLOP" if flops else "token")
        tokens = accumulate(token_increments, "token") if flops else cumulative
        if len(tokens) != len(cumulative):
            raise ValueError("FLOP and token increments must cover the same steps.")
        if len(cumulative) < 2 or not cumulative[-2] < budget <= cumulative[-1]:
            raise ValueError(f"training.steps must end at the first complete step reaching {name}.")
        if type(validation_intervals) is not int or not 0 <= validation_intervals < len(cumulative):
            raise ValueError("Validation intervals must be between zero and the number of optimizer updates.")

        def milestone(index, intervals):
            threshold = (budget * index + intervals - 1) // intervals
            step = bisect_left(cumulative, threshold)
            return TokenMilestone(index, step, threshold, tokens[step], cumulative[step] - threshold,
                                  cumulative[step] if flops else None)

        milestones = tuple(milestone(i, 10) for i in range(1, 11))
        if len({item.step for item in milestones}) != 10:
            raise ValueError("One step crosses multiple checkpoint thresholds. Use ten distinct save steps.")
        validations = ()
        if validation_intervals:
            validations = tuple(milestone(i, validation_intervals) for i in range(validation_intervals + 1))
            if len({item.step for item in validations}) != len(validations):
                raise ValueError("One update crosses multiple validation targets. Use fewer validation intervals.")
        if not flops:
            return cls(budget, tuple(cumulative), milestones, validations)
        return cls(budget, tuple(cumulative), milestones, validations, "flops",
                   tuple(tokens), tuple(coefficients))

    def to_dict(self):
        if self.unit == "tokens":
            plan = {"token_budget": self.budget}
        else:
            c1, c2 = self.coefficients
            plan = {"progress_mode": "flops", "flops_budget": self.budget,
                    "flops_formula": "global_batch * (c1 * seq_len + c2 * seq_len**2)",
                    "flops_c1": c1, "flops_c2": c2, "actual_flops": self.cumulative[-1]}
        plan.update({"steps": len(self.cumulative) - 1, "actual_tokens": self.tokens[-1],
                     "checkpoints": [item.record() for item in self.milestones]})
        if self.validations:
            plan["validations"] = [item.record() for item in self.validations]
        return plan


class TokenCheckpointManager(CheckpointManager):
    """Retain the upstream checkpoint payload and change only the save trigger."""

    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        enable: bool = True
        interval: int = 1
        keep_latest_k: int = 0
        enable_first_step_checkpoint: bool = False
        last_save_model_only: bool = False
        initial_load_model_only: bool = False

        def validate_policy(self):
            if (not self.enable or self.load_only or self.keep_latest_k != 0
                    or self.last_save_model_only or self.last_save_in_hf
                    or self.create_seed_checkpoint or self.enable_first_step_checkpoint
                    or self.exclude_from_loading or self.initial_load_in_hf_quantized
                    or self.initial_load_in_hf != self.initial_load_model_only
                    or bool(self.initial_load_path) != self.initial_load_in_hf
                    or self.async_mode != AsyncMode.DISABLED):
                raise ValueError("Token checkpoints require full synchronous saves, full recovery, and retention of all milestone states.")

    def __init__(self, config, **kwargs):
        self.enable = False
        config.validate_policy()
        self.trainer = kwargs["states"][TRAIN_STATE]
        self.milestones = {item.step: item for item in self.trainer.token_plan.milestones}
        super().__init__(config, **kwargs)

    def _should_save(self, curr_step, last_step=False):
        return self.enable and not self.load_only and curr_step in self.milestones

    def save(self, curr_step, last_step=False):
        expected = self.trainer.token_plan.tokens[curr_step]
        if self.trainer.nominal_tokens_seen != expected:
            raise ValueError("Checkpoint token count differs from the completed schedule prefix.")
        saved = super().save(curr_step, last_step=last_step)
        if saved and (not dist.is_initialized() or dist.get_rank() == 0):
            path = Path(self._create_checkpoint_id(curr_step)) / "token_milestone.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.milestones[curr_step].record(), indent=2) + "\n")
            temporary.replace(path)
        return saved
