"""Raport wskazuje faktycznie ocenione wagi i pozwala powtórzyć test (#90)."""

import json
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy

import config
from evaluation.evaluator_dqn import DQNEvaluator
from evaluation.replay_report import replay_report
from experiment_provenance import evaluation_settings, file_sha256, resolve_weights
from seeding import SEED_SCHEME_VERSION
from models import MaskedActor


class ExperimentProvenanceTests(unittest.TestCase):
    def read_report(self, folder, evaluation_id):
        summary, = folder.glob(f"*_{evaluation_id}_summary.json")
        data = json.loads(summary.read_text())
        rows = (folder / data["tournament_trials_file"]).read_text().splitlines()
        return summary, data, [json.loads(row) for row in rows]

    def test_replay_warns_when_current_checkout_has_local_changes(self):
        previous = {"git_commit": "abc", "git_dirty": False, "python": "3.12",
                    "dependencies": {}, "platform": "example"}
        payload = {
            "algorithm": "dqn", "training_phase": 1, "suites": ["random"],
            "stage": "manual", "step": 0, "learner_mode": "random",
            "provenance": {
                "schema_version": 1, "code": previous,
                "model": None, "baseline": None, "training_run_id": None,
                "training_seed": None, "training_session_id": None,
                "recipe": {
                    "seed_scheme_version": SEED_SCHEME_VERSION,
                    "action_sizing_version": config.ACTION_SIZING_VERSION,
                    "settings": evaluation_settings(), "num_tournaments": 1,
                    "inference_mode": "greedy", "seed_base": 123,
                },
            },
        }
        with TemporaryDirectory() as tmp:
            report = Path(tmp) / "summary.json"
            report.write_text(json.dumps(payload))
            evaluator = Mock()
            for dirty, expected_warning in ((False, False), (True, True), (None, True)):
                with self.subTest(current_git_dirty=dirty), patch(
                    "evaluation.replay_report.runtime_provenance", return_value={**previous, "git_dirty": dirty}
                ), patch.dict("evaluation.replay_report.EVALUATORS", {"dqn": evaluator}), redirect_stderr(StringIO()) as stderr:
                    replay_report(report)
                    self.assertEqual("porównaj kod" in stderr.getvalue(), expected_warning)
            self.assertEqual(evaluator.return_value.evaluate.call_count, 3)

    def test_replay_survives_changed_defaults_and_replaced_best_weights(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            model_path = root / "best.pth"
            reports = root / "reports"
            torch.manual_seed(123)
            evaluator = DQNEvaluator(
                num_tournaments=2, model_path=model_path, baseline_model_path=model_path,
                report_dir=reports, training_run_id="example", training_seed=17,
                training_session_id="session", model_step=125_000,
                rotation_scheme="shared_seed",
            )
            policy = DiscreteQLearningPolicy(
                model=MaskedActor(), action_space=evaluator.env.action_space("player_0"),
                observation_space=evaluator.env.observation_space("player_0")["observation"],
            )
            torch.save(policy.state_dict(), model_path)
            original_digest = file_sha256(model_path)
            with patch.multiple(config, EVAL_NUM_WORKERS=2, EVAL_MAX_ACTIONS_PER_MATCH=3):
                original = evaluator.evaluate(
                    suites=("baseline", "phase1_mix"), seed_base=501, stage="final_best", step=250_000,
                )["baseline"]
            summary_path, summary, before = self.read_report(reports, original.evaluation_id)
            provenance = summary["provenance"]
            self.assertEqual(provenance["model"]["created_step"], 125_000)
            self.assertEqual(provenance["model"]["sha256"], original_digest)
            self.assertEqual(provenance["baseline"]["sha256"], original_digest)
            self.assertEqual(len(list((reports / "weights").glob("*.pth"))), 1)
            self.assertTrue(all(row["table_decisions"] == 3 for row in before))

            model_path.write_bytes(b"overwritten best")
            self.assertNotEqual(file_sha256(model_path), original_digest)
            output = root / "replay"
            with patch.multiple(config, EVAL_MAX_ACTIONS_PER_MATCH=1, EVAL_NUM_WORKERS=1,
                                PHASE1_OPPONENT_WEIGHTS={"passive": 1.0},
                                EVAL_ROTATION_SCHEME="independent"):
                repeated = replay_report(summary_path, output)["baseline"]
            _, repeated_summary, after = self.read_report(output, repeated.evaluation_id)
            self.assertEqual(repeated_summary["rotation_scheme"], "shared_seed")
            self.assertEqual(repeated_summary["provenance"]["model"]["created_step"], 125_000)
            self.assertEqual(repeated_summary["provenance"]["model"]["sha256"], original_digest)
            changing = {"evaluation_id", "checkpoint", "baseline_checkpoint"}
            self.assertEqual(
                [{k: v for k, v in row.items() if k not in changing} for row in before],
                [{k: v for k, v in row.items() if k not in changing} for row in after],
            )

            self.assertEqual(provenance["recipe"]["action_sizing_version"], config.ACTION_SIZING_VERSION)
            legacy_report = reports / "legacy_summary.json"
            provenance["recipe"].pop("action_sizing_version")
            legacy_report.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "wersji wielkości podbić"):
                replay_report(legacy_report, output)

            archived = resolve_weights(summary_path, provenance["model"])
            archived.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                replay_report(summary_path, output)
