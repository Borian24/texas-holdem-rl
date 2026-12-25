"""Rotacje miejsc są jedną jednostką losowania przedziału ufności (#59)."""

import unittest
from unittest.mock import patch
import math

import numpy as np

import config

from evaluation.evaluator import BasePokerEvaluator, EvaluationAccumulator


class RotationIntervalTests(unittest.TestCase):
    def accumulator(self, results):
        accumulator = EvaluationAccumulator()
        for group, values in enumerate(results):
            for value in values:
                accumulator.record_trial({
                    "rotation_group": group,
                    "stop_reason": "action_limit",
                    "chip_delta": value,
                    "position": None,
                    "hands": 0, "hand_wins": 0, "vpip_hands": 0, "pfr_hands": 0,
                    "showdowns": 0, "showdown_wins": 0, "decisions": 0,
                    "illegal_actions": 0, "actions": {},
                    "actions_by_street": {}, "actions_by_hand_category": {},
                })
        return accumulator

    def test_duplicates_inside_each_group_add_no_independent_information(self):
        independent = [[-20], [0], [20], [40]]
        repeated = [group * 4 for group in independent]
        interval = self.accumulator(independent)._chip_delta_ci95(77, "random")
        self.assertGreater(interval, 0)
        self.assertEqual(interval, self.accumulator(repeated)._chip_delta_ci95(77, "random"))
        self.assertIsNone(self.accumulator([[10, 5, 0, -5]])._chip_delta_ci95(77, "random"))
        self.assertGreater(self.accumulator([[0, 0, 0, 0], [30]])._chip_delta_ci95(77, "random"), 0)

    def test_four_rotations_share_a_deck_seed_and_next_group_has_its_own(self):
        class Evaluator(BasePokerEvaluator):
            algorithm_name = "dqn"

        with patch.object(config, "EVAL_ROTATION_SCHEME", "shared_seed"):
            evaluator = Evaluator(num_tournaments=5)
        result = evaluator.evaluate(
            suites=("random",), learner_mode="random", save_report=False, seed_base=456,
        )["random"]
        trials = result.tournament_trials
        self.assertEqual([row["learner_seat"] for row in trials], [0, 1, 2, 3, 0])
        self.assertEqual([row["rotation_group"] for row in trials], [0, 0, 0, 0, 1])
        self.assertEqual(len({row["tournament_seed"] for row in trials[:4]}), 1)
        self.assertNotEqual(trials[0]["tournament_seed"], trials[4]["tournament_seed"])
        self.assertEqual(len({row["policy_seed"] for row in trials[:4]}), 4)
        self.assertIsNotNone(result.chip_delta_ci95)

    def test_independent_configuration_uses_separate_seeds_and_confidence_interval(self):
        class Evaluator(BasePokerEvaluator):
            algorithm_name = "dqn"

        with patch.object(config, "EVAL_ROTATION_SCHEME", "independent"):
            evaluator = Evaluator(num_tournaments=5)
        result = evaluator.evaluate(
            suites=("random",), learner_mode="random", save_report=False, seed_base=456,
        )["random"]
        trials = result.tournament_trials
        self.assertEqual([row["learner_seat"] for row in trials], [0, 1, 2, 3, 0])
        self.assertEqual(len({row["tournament_seed"] for row in trials}), 5)
        self.assertTrue(all(row["rotation_group"] is None for row in trials))
        deltas = [row["chip_delta"] for row in trials]
        expected = 1.96 * np.std(deltas, ddof=1) / math.sqrt(len(deltas))
        self.assertAlmostEqual(result.chip_delta_ci95, expected)

    def test_explicit_setting_overrides_configuration(self):
        class Evaluator(BasePokerEvaluator):
            algorithm_name = "dqn"

        with patch.object(config, "EVAL_ROTATION_SCHEME", "independent"):
            evaluator = Evaluator(rotation_scheme="shared_seed")
            self.assertEqual(evaluator.rotation_scheme, "shared_seed")
            with self.assertRaisesRegex(ValueError, "schemat rotacji"):
                Evaluator(rotation_scheme="invalid")
