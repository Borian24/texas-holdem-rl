"""Brak historycznego kosztu nie może zostać zapisany jako zero (#88)."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.base_trainer import BasePokerTrainer


class DecisionBudgetTests(unittest.TestCase):
    def make_trainer(self, algo):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        with patch("training.base_trainer.SubprocVectorEnv"), patch(
            "training.base_trainer.ensure_output_directories"
        ):
            return BasePokerTrainer(
                algo_name=algo, training_phase=1, evaluator_class=None,
                num_train_envs=1, num_test_envs=1, max_epochs=1, steps_per_epoch=10,
                env_factory=object, checkpoint_dir=Path(temporary.name),
            )

    def test_legacy_off_policy_checkpoint_retains_unknown_history_after_another_resume(self):
        for algo in ("dqn", "sac", "iqn"):
            with self.subTest(algo=algo):
                trainer = self.make_trainer(algo)
                trainer.restore_decision_budget({"completed_env_steps": 100})
                trainer.record_warmup(SimpleNamespace(n_collected_steps=12))
                first = trainer.decision_budget(110)
                self.assertEqual(first["recorded_warmup_decisions"], 12)
                self.assertIsNone(first["warmup_decisions"])
                self.assertIsNone(first["total_decisions"])

                resumed = self.make_trainer(algo)
                resumed.restore_decision_budget({"decision_budget": first})
                resumed.record_warmup(SimpleNamespace(n_collected_steps=16))
                self.assertEqual(resumed.decision_budget(120), {
                    "training_decisions": 120, "recorded_warmup_decisions": 28,
                    "warmup_decisions": None, "total_decisions": None,
                })

    def test_legacy_ppo_checkpoint_has_no_warmup(self):
        trainer = self.make_trainer("ppo")
        trainer.restore_decision_budget({"completed_env_steps": 100})
        self.assertEqual(trainer.decision_budget(110), {
            "training_decisions": 110, "warmup_decisions": 0,
            "total_decisions": 110, "recorded_warmup_decisions": 0,
        })
