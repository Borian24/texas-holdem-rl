"""Domyślne katalogi checkpointów wspólnego trenera (#77)."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch

import paths
from training.base_trainer import BasePokerTrainer


class CheckpointPathTests(unittest.TestCase):
    def test_periodic_checkpoint_uses_the_algorithm_directory_or_explicit_override(self):
        algorithms = ("dqn", "ppo", "sac", "iqn")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directories = {f"{algo.upper()}_CHECKPOINT_DIR": root / algo for algo in algorithms}
            with patch.multiple(paths, **directories), patch(
                "training.base_trainer.SubprocVectorEnv"
            ):
                cases = [(algo, None, root / algo) for algo in algorithms]
                cases.append(("iqn", root / "custom-run", root / "custom-run"))
                for step, (algo, override, expected_dir) in enumerate(cases, start=1):
                    with self.subTest(algo=algo, override=override):
                        evaluator = Mock()
                        evaluator.return_value.evaluate.return_value = {}
                        trainer = BasePokerTrainer(
                            algo_name=algo, training_phase=1, evaluator_class=evaluator,
                            num_train_envs=1, num_test_envs=1, max_epochs=1,
                            steps_per_epoch=1, env_factory=object,
                            evaluation_interval_steps=1, checkpoint_dir=override,
                        )
                        self.assertEqual(trainer.checkpoint_dir, expected_dir)
                        policy = torch.nn.Linear(2, 1)
                        trainer.run_periodic_evaluation(env_step=step, learner_policy=policy)

                        name = f"step_{step:09d}.pth"
                        checkpoint = expected_dir / name
                        self.assertEqual(list(root.glob(f"*/{name}")), [checkpoint])
                        torch.testing.assert_close(
                            torch.load(checkpoint, weights_only=True), policy.state_dict()
                        )
                        self.assertEqual(
                            evaluator.call_args.kwargs["report_dir"], expected_dir / "evaluations"
                        )
