"""Warunki walidacji pozostają zgodne przy pełnym wznowieniu rankingu."""

from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import config
from experiment_provenance import config_snapshot
from evaluation.evaluator import resolve_rotation_scheme
from training.base_trainer import BasePokerTrainer, save_training_state


class ValidationResumeTests(unittest.TestCase):
    def setUp(self):
        self.trainer = BasePokerTrainer.__new__(BasePokerTrainer)
        self.trainer.algo_name = "dqn"
        self.trainer.training_phase = 1
        self.trainer.validation_rotation_scheme = resolve_rotation_scheme()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.pth"
            save_training_state(
                torch.nn.Linear(2, 1), 100, path, best_validation_score=0.65,
                training_session={
                    "algorithm": "dqn", "training_phase": 1,
                    "configuration": config_snapshot(),
                },
                validation_inference_mode=config.EVAL_INFERENCE_MODES["dqn"],
                validation_rotation_scheme=self.trainer.validation_rotation_scheme,
            )
            self.payload = torch.load(path, weights_only=True)

    def test_validation_changes_are_rejected(self):
        self.trainer._validate_experiment_config(self.payload)
        changes = {
            "MIXED_ACTION_WEIGHTS": (0.50, 0.35, 0.08, 0.05, 0.02),
            "PHASE1_OPPONENT_WEIGHTS": {"random": 0.25, "passive": 0.50, "mixed": 0.25},
            "STARTING_CHIPS": config.STARTING_CHIPS + 1,
            "EVAL_DETERMINISTIC_ALGORITHMS": not config.EVAL_DETERMINISTIC_ALGORITHMS,
            "EVAL_WORKER_TORCH_THREADS": config.EVAL_WORKER_TORCH_THREADS + 1,
        }
        for key, value in changes.items():
            with self.subTest(setting=key), patch.object(config, key, value):
                with self.assertRaisesRegex(ValueError, key):
                    self.trainer._validate_experiment_config(self.payload)

        reordered = dict(reversed(list(config.PHASE1_OPPONENT_WEIGHTS.items())))
        with patch.object(config, "PHASE1_OPPONENT_WEIGHTS", reordered):
            with self.assertRaisesRegex(ValueError, "PHASE1_OPPONENT_WEIGHTS"):
                self.trainer._validate_experiment_config(self.payload)

    def test_parallelism_and_unrelated_algorithm_settings_can_change(self):
        with patch.multiple(config, EVAL_NUM_WORKERS=config.EVAL_NUM_WORKERS + 1,
                            IQN_SAMPLE_SIZE=config.IQN_SAMPLE_SIZE + 1):
            self.trainer._validate_experiment_config(self.payload)

    def test_legacy_single_session_requires_recorded_matching_settings(self):
        self.payload.pop("validation_settings")
        self.trainer._validate_experiment_config(self.payload)
        with patch.object(config, "MIXED_ACTION_WEIGHTS", (0.50, 0.35, 0.08, 0.05, 0.02)):
            with self.assertRaisesRegex(ValueError, "MIXED_ACTION_WEIGHTS"):
                self.trainer._validate_experiment_config(self.payload)
        self.payload["training_session"]["configuration"].pop("MIXED_ACTION_WEIGHTS")
        with self.assertRaisesRegex(ValueError, "MIXED_ACTION_WEIGHTS"):
            self.trainer._validate_experiment_config(self.payload)

    def test_legacy_multi_session_ranking_has_no_guaranteed_common_protocol(self):
        self.payload.pop("validation_settings")
        self.payload["training_session"]["previous_session_id"] = "earlier-session"
        with self.assertRaisesRegex(ValueError, "ranking z kilku sesji"):
            self.trainer._validate_experiment_config(self.payload)

    def test_schedule_restores_pending_and_completed_thresholds(self):
        self.trainer.starting_step = 110
        self.trainer.evaluation_interval_steps = 50
        for next_step in (100, 150):
            with self.subTest(next_step=next_step):
                self.payload["evaluation_schedule"] = {"interval": 50, "next_step": next_step}
                self.trainer.initialize_evaluation_schedule(self.payload)
                self.assertEqual(self.trainer.next_evaluation_step, next_step)
        self.payload["evaluation_schedule"] = {"interval": 25, "next_step": 125}
        with self.assertRaisesRegex(ValueError, "interwał walidacji"):
            self.trainer.initialize_evaluation_schedule(self.payload)
        self.payload.pop("evaluation_schedule")
        self.trainer.initialize_evaluation_schedule(self.payload)
        self.assertEqual(self.trainer.next_evaluation_step, 100)
        self.trainer.initialize_evaluation_schedule({"weights": True})
        self.assertEqual(self.trainer.next_evaluation_step, 150)

    def test_interruption_after_ranking_update_restores_last_committed_ranking(self):
        trainer = self.trainer
        trainer.next_evaluation_step = 100
        trainer.best_validation_score = 0.65
        with TemporaryDirectory() as directory:
            trainer.checkpoint_dir = Path(directory)
            old_weights = b"previous best"
            previous = {"weights": old_weights, "origin": {"sha256": sha256(old_weights).hexdigest(), "step": 50}}
            trainer._write_best_checkpoint(previous)
            candidate_weights = b"candidate"
            candidate = {"weights": candidate_weights, "origin": {"sha256": sha256(candidate_weights).hexdigest(), "step": 100}}
            algorithm = SimpleNamespace(policy=torch.nn.Linear(2, 1))

            def validation(**kwargs):
                trainer._write_best_checkpoint(candidate)
                trainer.best_validation_score = 0.9
                trainer.next_evaluation_step = 150

            with patch.object(trainer, "run_periodic_evaluation", side_effect=validation), \
                    patch.object(trainer, "save_training_checkpoint", side_effect=[None, KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    trainer.run_checkpointed_validation(algorithm, 100)
            self.assertEqual(trainer.next_evaluation_step, 100)
            self.assertEqual(trainer.best_validation_score, 0.65)
            self.assertEqual(trainer._best_checkpoint, previous)
            self.assertEqual((trainer.checkpoint_dir / "best.pth").read_bytes(), old_weights)
