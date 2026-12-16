import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

import config
from evaluation.evaluator_ppo import PPOEvaluator
from training.base_trainer import BasePokerTrainer


class InitialEvaluationTests(unittest.TestCase):
    @patch.multiple(config, VALIDATION_SUITES=("random",), EVAL_TOURNAMENTS_PER_SUITE=1, EVAL_NUM_WORKERS=1)
    def test_initial_policy_origin_in_reports(self):
        for phase, base, resume, expected in (
            (1, None, None, "baseline_untrained"),
            (2, Path("phase1.pth"), None, "baseline_phase1"),
            (2, Path("phase1.pth"), Path("resume.pth"), "baseline_resumed"),
        ):
            with self.subTest(stage=expected), TemporaryDirectory() as tmp:
                # Pomijamy procesy treningowe. Ewaluator rozgrywa turniej i zapisuje
                # rzeczywiste raporty, a testowa polityka wybiera pierwszy legalny ruch.
                trainer = BasePokerTrainer.__new__(BasePokerTrainer)
                trainer.checkpoint_dir = trainer.evaluation_report_dir = Path(tmp)
                trainer._existing_checkpoints_preserved = False
                trainer.evaluator_class = PPOEvaluator
                trainer.training_phase = phase
                trainer.baseline_model_path = base
                trainer.resume_path = resume
                policy = Mock()
                policy.state_dict.return_value = {}
                policy.side_effect = lambda batch: Mock(act=batch.obs.mask.argmax(axis=1))
                with SummaryWriter(tmp) as writer, patch.object(PPOEvaluator, "load_policy", return_value=policy):
                    trainer.tensorboard_writer = writer
                    trainer.run_initial_evaluation(learner_policy=policy)

                with (Path(tmp) / "evaluations_v4.csv").open() as file:
                    self.assertEqual([row["stage"] for row in csv.DictReader(file)], [expected, "baseline_random"])
                for stage in (expected, "baseline_random"):
                    reports = list(Path(tmp).glob(f"{stage}_step_*.json"))
                    self.assertEqual(len(reports), 2)
                    for path in reports:
                        data = json.loads(path.read_text())
                        self.assertEqual((data if "stage" in data else data["random"])["stage"], stage)
                events = EventAccumulator(tmp).Reload()
                self.assertIn(f"evaluation/{expected}/summary/macro_nps", events.Tags()["scalars"])
