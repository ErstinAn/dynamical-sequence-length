"""Regression and exhaustive checks for the fixed-token integer solver."""

import io
import itertools
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __package__:
    from . import fixed_token_schedule as solver
else:
    import fixed_token_schedule as solver


class FixedTokenTests(unittest.TestCase):
    def test_against_exhaustive_search(self):
        # Include ties, missing H, unequal grid spacing and a concave upper tail.
        # The oracle permits all orders and revisiting a length.
        for levels, bb in [
            ([1, 2, 4, 8], [0.1, 0.2, 0.6, 0.9, 1.0]),
            ([2, 5, 7, 8], [1, 1, 1, 1]),
            ([1, 5, 6, 7], [0, 0.2, 0.2, 1]),
        ]:
            T = len(bb)

            def objective(seq):
                return sum(w * math.sqrt(8 / s - 1) for w, s in zip(bb, seq))

            candidates = [
                (sum(seq), 1 + sum(a != b for a, b in zip(seq, seq[1:])), objective(seq))
                for seq in itertools.product(levels, repeat=T)
            ]
            for K in range(1, len(levels) + 2):
                for budget in range(T * levels[0], T * levels[-1] + 1):
                    with self.subTest(levels=levels, K=K, budget=budget):
                        expected = min(v for cost, k, v in candidates if cost <= budget and k <= K)
                        stages = solver.exact_fixed_token_stages(bb, levels, 8, budget + 0.5, K)
                        seq = []
                        for a, b, s in stages:
                            self.assertEqual(a, len(seq))
                            self.assertGreater(b, a)
                            self.assertIn(s, levels)
                            seq.extend([s] * (b - a))
                        self.assertEqual(len(seq), T)
                        self.assertEqual(seq, sorted(seq))
                        self.assertLessEqual(len(stages), K)
                        self.assertLessEqual(sum(seq), budget)
                        self.assertAlmostEqual(objective(seq), expected, places=12)

    def test_experiment_boundaries(self):
        T = 19200
        levels = solver.feasible_lengths(1048576, 1024, 16384, 32, 1, 64)
        self.assertEqual(levels, [1024, 2048, 4096, 8192, 16384])
        for curve, cuts in [
            (np.ones(T), [940, 12404, 16479, 17342]),
            (solver.torchtitan_lr_factors(T, 960, 0.95), [958, 12401, 16478, 17341]),
            (solver.torchtitan_lr_factors(T, 960, 0.2), [5928, 13054, 15815, 16888]),
        ]:
            bb = solver.weights(curve)[1]
            stages = solver.fixed_token_stages(bb, None, levels, 16384, T * 4096, 5)
            self.assertEqual([s for _, _, s in stages], levels)
            self.assertEqual([b for _, b, _ in stages], cuts + [T])
            self.assertEqual(sum((b - a) * s for a, b, s in stages), T * 4096)

    def test_budget_and_weight_checks(self):
        solve = solver.exact_fixed_token_stages
        self.assertEqual(solve([1, 2], [1, 2, 4], 4, 2, 5), [[0, 2, 1]])
        self.assertEqual(solve([1, 2], [1, 2, 4], 4, 6, 1), [[0, 2, 2]])
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            solve([1, 2], [1, 2, 4], 4, 1, 5)
        with self.assertRaisesRegex(ValueError, 'nondecreasing'):
            solve([2, 1], [1, 2, 4], 4, 4, 5)
        with self.assertRaisesRegex(ValueError, 'positive'):
            solve([1, 2], [1, 2, 4], 4, 4, 0)

    def test_cli_discrete_only_and_integer_flops(self):
        args = ['--T', '19200', '--const-lr', '--H', '16384', '--s-lo', '1024',
                '--c1', '7414710272', '--c2', '229376', '--batch-multiple', '64']
        limit = 168192953407871385600
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            output = Path(tmp) / 'stages.json'
            with patch.object(solver, 'fixed_token_continuous', side_effect=AssertionError):
                solver.main(args + ['--discrete-only', '--out', str(output)])
                plan = json.loads(output.read_text())
                self.assertEqual(plan['stage_solver'], 'exact_discrete')
                self.assertIsNone(plan['continuous'])
                self.assertEqual(plan['flops_used'], limit)
                self.assertIsInstance(plan['flops_used'], int)
                self.assertEqual(plan['total_tokens'], 20132659200)
                for stage in plan['stages']:
                    self.assertEqual(stage['batch'] * stage['seq_len'], 1048576)
                # One FLOP below the common ceiling must survive parsing and division.
                tighter = solver.main(args + ['--discrete-only', '--budget-flops', str(limit - 1)])
                self.assertLess(tighter['flops_used'], limit)
            # The existing CLI still returns continuous diagnostics by default.
            original = solver.main(args + ['--out', str(output)])
            self.assertEqual(original['stages'], plan['stages'])
            self.assertEqual(len(json.loads(output.read_text())['s_continuous']), 19200)


if __name__ == '__main__':
    unittest.main()
