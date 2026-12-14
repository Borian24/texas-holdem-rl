"""Surowe próby ewaluacyjne i odtwarzanie agregatów (#87)."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy

import config
from evaluation.evaluator import EvaluationAccumulator
from evaluation.evaluator_dqn import DQNEvaluator
from models import MaskedActor


class TournamentTrialTests(unittest.TestCase):
    def read_trials(self, root, result):
        summary_path, = root.glob(f"*_{result.evaluation_id}_summary.json")
        summary = json.loads(summary_path.read_text())
        lines = (root / summary["tournament_trials_file"]).read_text().splitlines()
        return [json.loads(line) for line in lines]

    def test_action_limit_preserves_unknown_position_and_measured_zero(self):
        with TemporaryDirectory() as tmp, patch.object(config, "EVAL_MAX_ACTIONS_PER_MATCH", 1):
            root = Path(tmp)
            evaluator = DQNEvaluator(num_tournaments=1, report_dir=root)
            result = evaluator.evaluate(suites=("passive",), learner_mode="random")["passive"]
            trial, = self.read_trials(root, result)
            self.assertEqual(trial["stop_reason"], "action_limit")
            self.assertEqual(trial["table_decisions"], 1)
            self.assertEqual(trial["decisions"], 0)  # Pierwszy rusza rywal.
            self.assertIsNone(trial["position"])
            self.assertIsNone(trial["nps"])
            self.assertEqual(trial["chip_delta"], 0.0)
            self.assertIsNone(trial["training_seed"])

    def test_parallel_trials_match_serial_and_rebuild_reports(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            torch.manual_seed(71)
            first_path, second_path = root / "first.pth", root / "second.pth"
            evaluator = DQNEvaluator(
                num_tournaments=4, model_path=first_path, report_dir=root,
                training_run_id="comparison", training_seed=71,
            )
            policy = DiscreteQLearningPolicy(
                model=MaskedActor(), action_space=evaluator.env.action_space("player_0"),
                observation_space=evaluator.env.observation_space("player_0")["observation"],
            )
            # Identyczne wagi w dwóch checkpointach izolują wpływ liczby workerów.
            torch.save(policy.state_dict(), first_path)
            second_path.write_bytes(first_path.read_bytes())
            suites = ("random", "phase1_mix")
            with patch.object(config, "EVAL_NUM_WORKERS", 1):
                serial = evaluator.evaluate(suites=suites, step=1, seed_base=123)
            evaluator.model_path = second_path
            with patch.object(config, "EVAL_NUM_WORKERS", 2):
                parallel = evaluator.evaluate(suites=suites[::-1], step=2, seed_base=123)

            first = self.read_trials(root, serial["random"])
            second = self.read_trials(root, parallel["random"])
            self.assertEqual(len(first), 8)
            self.assertEqual(len(second), 8)

            def by_pairing_key(trials):
                keyed = {
                    (r["panel"], r["tournament_seed"], r["learner_seat"]): r
                    for r in trials
                }
                self.assertEqual(len(keyed), len(trials))
                return keyed

            left, right = by_pairing_key(first), by_pairing_key(second)
            self.assertEqual(left.keys(), right.keys())
            for key, trial in left.items():
                self.assertEqual(trial["training_run_id"], "comparison")
                self.assertEqual(trial["training_seed"], 71)
                self.assertEqual(trial["checkpoint"], str(first_path))
                self.assertEqual(right[key]["checkpoint"], str(second_path))
                per_evaluation = {"evaluation_id", "step", "checkpoint"}
                self.assertEqual(
                    {k: v for k, v in trial.items() if k not in per_evaluation},
                    {k: v for k, v in right[key].items() if k not in per_evaluation},
                )
                self.assertEqual(len(trial["opponents"]), 3)
                self.assertNotIn(trial["learner"], trial["opponents"])

            for panel, expected in serial.items():
                accumulator = EvaluationAccumulator()
                for trial in first:
                    if trial["panel"] == panel:
                        accumulator.record_trial(trial)
                rebuilt = accumulator.finish(
                    stage=expected.stage, step=expected.step, checkpoint=first_path,
                    opponent_suite=panel, seed_base=expected.seed_base,
                    tournaments=4, training_phase=expected.training_phase,
                    learner_mode=expected.learner_mode, inference_mode=expected.inference_mode,
                )
                self.assertEqual(rebuilt, expected)
