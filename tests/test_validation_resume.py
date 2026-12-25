"""Warunki walidacji pozostają zgodne przy pełnym wznowieniu rankingu."""

from pathlib import Path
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
