"""Schedule and accounting conventions shared by optimization, training and recovery."""

from dataclasses import dataclass
from decimal import Decimal
from math import cos, pi

T, H, MEAN = 12000, 65536, 49152
TOK = 2359296
LAYERS, DIM, FF, VOCAB = 36, 2048, 11008, 128256
C2 = 7 * LAYERS * DIM
LINEAR = LAYERS * (5 * DIM**2 + 6 * DIM * FF) + 2 * DIM * VOCAB
C1 = 3 * LINEAR + C2
PARAMETERS = LINEAR // 2 + (2 * LAYERS + 1) * DIM
BT = T * TOK
BF = BT * (C1 + C2 * MEAN)


def cost(length):
    s = int(length)
    return s * (C1 + C2 * s)


def lr_factors(total, mode):
    cycles = {"single_cosine": 1, "two_stage_cosine": 2}[mode]
    if total % cycles or total < 2 * cycles:
        raise ValueError("Need complete cycles with at least two updates each")
    n = total // cycles
    w = max(1, round(n * 0.05))
    decay = n - w
    ws = w + (n + 1 - w - decay)
    return [
        (u + 1) / w if u < w else 1.0 if u < ws else 0.5 * (1 + cos(pi * ((u + 1 - ws) / decay)))
        for u in range(n)
    ] * cycles


@dataclass(frozen=True)
class Step:
    length: int
    batch: int
    micro_bs: int | None = None


def expand(stages):
    plan = []
    for item in stages:
        i, j, s, n = (item[k] for k in ("start", "end", "length", "batch"))
        mb = item.get("micro_bs")
        if (
            any(type(x) is not int for x in (i, j, s, n))
            or (mb is not None and (type(mb) is not int or mb <= 0))
            or i != len(plan)
            or j <= i
            or s % 8
            or not 0 < s <= H
            or n <= 0
        ):
            raise ValueError(f"Bad schedule interval {item}")
        plan.extend([Step(s, n, mb)] * (j - i))
    return plan


class Progress:
    def __init__(self, stages, mode, reference_budget=None, include_step_zero=True):
        self.steps = expand(stages)
        self.tokens, self.flops = [0], [0]
        for step in self.steps:
            self.tokens.append(self.tokens[-1] + step.batch * step.length)
            self.flops.append(self.flops[-1] + step.batch * cost(step.length))
        self.mode = mode
        self.cumulative = {"tokens": self.tokens, "flops": self.flops}[mode]
        self.effective_budget = self.cumulative[-1]
        self.reference_budget = (
            self.effective_budget if reference_budget is None else reference_budget
        )
        if (
            type(self.reference_budget) is not int
            or not 0 < self.effective_budget <= self.reference_budget
        ):
            raise ValueError("Invalid budget or schedule exceeds reference")
        from bisect import bisect_left

        start_k = 0 if include_step_zero else 1
        expected = 11 if include_step_zero else 10
        self.milestones = {
            bisect_left(self.cumulative, (k * self.effective_budget + 9) // 10): 10 * k
            for k in range(start_k, 11)
        }
        if len(self.milestones) != expected:
            raise ValueError(f"Need {expected} distinct milestone steps")

    def summary(self):
        return dict(
            mode=self.mode,
            reference_budget=self.reference_budget,
            effective_budget=self.effective_budget,
            utilization_pct=str(Decimal(self.effective_budget) * 100 / self.reference_budget),
            tokens=self.tokens[-1],
            flops=self.flops[-1],
            steps=len(self.steps),
            milestones=self.milestones,
        )
