"""Błąd odczytu wag musi przerwać walidację przed zapisem raportów."""

import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

import config
from evaluation.evaluator_ppo import PPOEvaluator
from models import MaskedActor


class EvaluationCheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.valid = self.root / "valid.pth"
        self.incompatible = self.root / "wrong_shape.pth"
        self.corrupt = self.root / "truncated.pth"
        self.missing = self.root / "missing.pth"
        self.corrupt.write_bytes(b"")
        # Używamy struktury wag polityki PPO bez uruchamiania trenera.
        with torch.random.fork_rng(devices=[]):
            for path, actions in ((self.valid, config.ACTION_SPACE), (self.incompatible, config.ACTION_SPACE + 1)):
                actor = MaskedActor(action_shape=actions)
                torch.save({"actor." + k: v for k, v in actor.state_dict().items()}, path)

    def test_ppo_logs_the_attempted_checkpoint_path(self):
        # Obie fazy zapisują best.pth. Sprawdzenie samej nazwy pliku
        # nie wykryłoby pomylenia ścieżki przeciwnika ze ścieżką ucznia.
        learner = self.root / "phase2" / "best.pth"
        opponent = self.root / "phase1" / "best.pth"
        learner.parent.mkdir()
        opponent.parent.mkdir()
        shutil.copyfile(self.valid, learner)
        evaluator = PPOEvaluator(model_path=learner, baseline_model_path=opponent)

        for case, weights in (("missing", None), ("valid", self.valid),
                              ("incompatible", self.incompatible)):
            with self.subTest(case=case):
                if weights is None:
                    opponent.unlink(missing_ok=True)
                else:
                    shutil.copyfile(weights, opponent)
                output = StringIO()
                with redirect_stdout(output):
                    policy = evaluator.load_policy(opponent)

                self.assertEqual(policy is not None, case == "valid")
                self.assertIn(str(opponent), output.getvalue())
                self.assertNotIn(str(learner), output.getvalue())

    def test_failed_load_never_publishes_partial_results(self):
        for workers in (1, 2):
            for model, baseline in (
                (self.missing, None),
                (self.corrupt, None),
                (self.incompatible, None),
                (self.valid, self.missing),
                (self.valid, self.corrupt),
            ):
                failed = baseline or model
                with self.subTest(workers=workers, model=model.name, baseline=baseline):
                    reports = self.root / f"reports_{workers}_{model.stem}_{failed.stem}"
                    evaluator = PPOEvaluator(num_tournaments=1, model_path=model,
                                             baseline_model_path=baseline, report_dir=reports)
                    # W drugim procesie zestaw random może zakończyć się poprawnie,
                    # zanim pierwszy zgłosi problem z wagami przeciwnika.
                    suites = ("random", "baseline" if baseline else "mixed")
                    with patch.object(config, "EVAL_NUM_WORKERS", workers):
                        with self.assertRaises(RuntimeError) as error:
                            evaluator.evaluate(suites=suites, stage="validation")
                    self.assertIn(str(failed), str(error.exception))
                    role = "modelu bazowego" if baseline else "ocenianego modelu"
                    self.assertIn(role, str(error.exception))
                    if failed == self.corrupt:
                        self.assertIsNotNone(error.exception.__cause__)
                    self.assertFalse(list(reports.glob("*.json")))
                    self.assertFalse(list(reports.glob("*.csv")))

    def test_valid_weights_write_results_in_both_modes(self):
        for workers in (1, 2):
            with self.subTest(workers=workers), patch.object(config, "EVAL_NUM_WORKERS", workers):
                reports = self.root / str(workers)
                evaluator = PPOEvaluator(num_tournaments=1, model_path=self.valid,
                                         baseline_model_path=self.valid, report_dir=reports)
                results = evaluator.evaluate(suites=("random", "baseline"), stage="validation")
                self.assertEqual(set(results), {"random", "baseline"})
                self.assertTrue(all(result.tournaments == 1 for result in results.values()))
                self.assertEqual(len(list(reports.glob("*.json"))), 2)
                self.assertTrue((reports / "evaluations_v4.csv").exists())
