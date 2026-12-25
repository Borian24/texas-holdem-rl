"""Testy obliczeń ewaluatora bez uruchamiania długiego treningu."""

import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from dataclasses import replace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import UUID, uuid4
from types import SimpleNamespace

import numpy as np

import config
from evaluation.evaluator import (
    BasePokerEvaluator,
    EvaluationAccumulator,
    summarize_report_evaluation,
)
from evaluation.evaluator_ppo import PPOEvaluator
from observation import schema
from training.base_trainer import BasePokerTrainer


class EvaluationAccumulatorTests(unittest.TestCase):
    def test_check_and_call_are_reported_separately(self) -> None:
        accumulator = EvaluationAccumulator()
        observation = np.zeros(schema.OBSERVATION_SIZE, dtype=np.float32)
        observation[schema.STREET.start + schema.STREET_PREFLOP] = 1.0

        accumulator.record_action(
            observation,
            schema.ACTION_CHECK_CALL,
        )
        observation[schema.TO_CALL_INDEX] = 0.25
        accumulator.record_action(
            observation,
            schema.ACTION_CHECK_CALL,
        )

        self.assertEqual(accumulator.actions["check"], 1)
        self.assertEqual(accumulator.actions["call"], 1)

    def test_bb_per_100_and_poker_statistics_use_completed_hands(self) -> None:
        accumulator = EvaluationAccumulator()
        player_stats = SimpleNamespace(
            observed_hands=10,
            vpip_hands=4,
            pfr_hands=2,
            showdowns=3,
            showdown_wins=2,
        )
        env = SimpleNamespace(
            completed_hands=10,
            hand_wins={"player_0": 6},
            tournament_chips={"player_0": 220, "player_1": 180},
            starting_chips=200,
            finishing_positions={"player_0": 1.0},
            opponent_stats=SimpleNamespace(players={"player_0": player_stats}),
        )
        accumulator.record_tournament(env, "player_0", stop_reason="completed")
        result = accumulator.finish(
            stage="validation",
            step=100_000,
            checkpoint=Path("checkpoint.pth"),
            opponent_suite="phase1_mix",
            seed_base=123,
            tournaments=1,
            training_phase=1, learner_mode="model", inference_mode="greedy",
        )

        expected_bb_per_100 = 100 * 20 / (10 * config.BIG_BLIND)
        self.assertEqual(result.bb_per_100, expected_bb_per_100)
        self.assertEqual(result.vpip, 0.4)
        self.assertEqual(result.pfr, 0.2)
        self.assertAlmostEqual(result.showdown_win_rate, 2 / 3)

    def test_hand_limit_is_not_reported_as_evaluation_failure(self) -> None:
        accumulator = EvaluationAccumulator()
        player_stats = SimpleNamespace(
            observed_hands=100,
            vpip_hands=20,
            pfr_hands=10,
            showdowns=5,
            showdown_wins=2,
        )
        env = SimpleNamespace(
            hand_wins={"player_0": 10},
            tournament_chips={"player_0": 210, "player_1": 190},
            starting_chips=200,
            finishing_positions={},
            opponent_stats=SimpleNamespace(players={"player_0": player_stats}),
        )

        accumulator.record_tournament(env, "player_0", stop_reason="hand_limit")
        result = accumulator.finish(
            stage="validation",
            step=0,
            checkpoint=Path("checkpoint.pth"),
            opponent_suite="passive",
            seed_base=123,
            tournaments=1,
            training_phase=1, learner_mode="model", inference_mode="greedy",
        )

        self.assertEqual(result.hand_limited_matches, 1)
        self.assertEqual(result.action_limited_matches, 0)
        self.assertEqual(result.truncated_tournaments, 0)
        self.assertEqual(result.hands, 100)


class EvaluationOpponentTests(unittest.TestCase):
    def test_phase_one_lineup_is_repeatable_for_the_same_seed(self) -> None:
        first = BasePokerEvaluator._opponents_for_tournament(
            "phase1_mix",
            "player_2",
            np.random.default_rng(42),
        )
        second = BasePokerEvaluator._opponents_for_tournament(
            "phase1_mix",
            "player_2",
            np.random.default_rng(42),
        )

        self.assertEqual(first, second)
        self.assertNotIn("player_2", first)
        self.assertEqual(len(first), 3)

    def test_passive_bot_prefers_check_call(self) -> None:
        action = BasePokerEvaluator._opponent_action(
            "passive",
            np.array([0, 1, 3]),
            np.random.default_rng(1),
        )
        self.assertEqual(action, schema.ACTION_CHECK_CALL)


class ComparableSummaryTests(unittest.TestCase):
    @staticmethod
    def result(score, resolved=200):
        return SimpleNamespace(normalized_placement_score=score, resolved_tournaments=resolved, tournaments=200)

    def test_baseline_does_not_change_common_metrics(self):
        common = {"random": self.result(0.6), "passive": self.result(0.4), "mixed": self.result(0.8)}
        for baseline in (self.result(0.1), self.result(0.9), self.result(None, resolved=0)):
            with self.subTest(baseline=baseline):
                summary = summarize_report_evaluation({**common, "baseline": baseline}, "final_best")
                self.assertAlmostEqual(summary["macro_nps"], 0.6)
                self.assertAlmostEqual(summary["worst_case_nps"], 0.4)
                self.assertAlmostEqual(summary["nps_std"], np.std([0.6, 0.4, 0.8]))
                self.assertEqual(summary["macro_nps_suites"], list(common))
                self.assertTrue(summary["complete"])
                self.assertEqual(summary["total_tournaments"], 600)
                self.assertEqual(summary["baseline_nps"], baseline.normalized_placement_score)
                self.assertEqual(summary["baseline_resolved_tournaments"], baseline.resolved_tournaments)
                self.assertNotIn("selection_macro_nps", summary)

    def test_baseline_only_and_selection_report(self):
        summary = summarize_report_evaluation({"baseline": self.result(0.8)}, "final_last")
        self.assertIsNone(summary["macro_nps"])
        self.assertEqual(summary["macro_nps_suites"], [])
        self.assertEqual(summary["baseline_nps"], 0.8)
        summary = summarize_report_evaluation({"random": self.result(0.4), "baseline": self.result(0.8)}, "validation")
        self.assertEqual(summary["macro_nps"], 0.4)
        self.assertAlmostEqual(summary["selection_macro_nps"], 0.6)
        self.assertEqual(summary["selection_macro_nps_suites"], ["random", "baseline"])
        self.assertTrue(summary["selection_complete"])


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.evaluator = PPOEvaluator(num_tournaments=1, report_dir=self.root)
        workers = patch.object(config, "EVAL_NUM_WORKERS", 1)
        workers.start()
        self.addCleanup(workers.stop)

    def evaluate(self, seed=123, suites=("random",), **kwargs):
        return self.evaluator.evaluate(
            suites=suites, learner_mode="random", seed_base=seed, **kwargs
        )["random"].evaluation_id

    def rows(self):
        with (self.root / "evaluations_v4.csv").open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def test_final_report_and_tensorboard_separate_baseline(self):
        template = self.evaluator.evaluate(suites=("random",), learner_mode="random", save_report=False)["random"]
        results = {
            name: replace(template, stage="final_best", opponent_suite=name, normalized_placement_score=score,
                          tournaments=200, resolved_tournaments=200, tournament_trials=[])
            for name, score in (("random", 0.4), ("passive", 0.6), ("baseline", 0.9))
        }
        self.evaluator._save_report(results, stage="final_best", step=0)
        summary_path, = self.root.glob("*_summary.json")
        summary = json.loads(summary_path.read_text())
        self.assertEqual(summary["suites"], ["random", "passive", "baseline"])
        self.assertEqual(summary["macro_nps_suites"], ["random", "passive"])
        self.assertAlmostEqual(summary["macro_nps"], 0.5)
        self.assertAlmostEqual(summary["baseline_nps"], 0.9)
        self.assertEqual(summary["total_tournaments"], 400)
        self.assertEqual(summary["baseline_total_tournaments"], 200)
        self.assertEqual(len(self.rows()), 3)

        trainer = BasePokerTrainer.__new__(BasePokerTrainer)
        trainer.tensorboard_writer = Mock()
        trainer._log_evaluation_to_tensorboard(results, "final_best", 0)
        scalar = trainer.tensorboard_writer.add_scalar
        scalar.assert_any_call("evaluation/final_best/summary/macro_nps", 0.5, 0)
        scalar.assert_any_call("evaluation/final_best/summary/baseline_nps", 0.9, 0)
        with redirect_stdout(StringIO()) as output:
            self.evaluator._print_results(results, stage="final_best")
        self.assertIn("Macro-NPS (wspólni rywale): 0.5000", output.getvalue())
        self.assertIn("Baseline NPS: 0.9000", output.getvalue())

    def test_invalid_suites_fail_before_loading_playing_or_saving(self):
        for suites, message in (
            ((), "co najmniej jednego"),
            (("random", "passive", "random"), "Powtórzone.*random"),
        ):
            for save in (True, False):
                with (
                    self.subTest(suites=suites, save=save),
                    patch.object(self.evaluator, "load_policy") as load,
                    patch.object(self.evaluator, "_evaluate_suite") as play,
                    patch.object(self.evaluator, "_save_report") as write,
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        self.evaluator.evaluate(suites=suites, save_report=save)
                    load.assert_not_called()
                    play.assert_not_called()
                    write.assert_not_called()
                    self.assertFalse(list(self.root.iterdir()))

    def test_none_uses_default_suites_without_unavailable_baseline(self):
        results = self.evaluator.evaluate(suites=None, learner_mode="random", save_report=False)
        self.assertEqual(tuple(results), ("random", "passive", "mixed", "phase1_mix"))

    def test_empty_report_fails_before_creating_files(self):
        with self.assertRaises(ValueError):
            self.evaluator._save_report({}, stage="manual", step=0)
        self.assertFalse(list(self.root.iterdir()))

    def test_repeated_evaluations_keep_all_reports(self):
        old = self.root / "evaluations_v3.csv"
        old.write_text("legacy")
        ids = [self.evaluate(seed) for seed in (123, 123, 456)]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(old.read_text(), "legacy")
        self.assertEqual([row["evaluation_id"] for row in self.rows()], ids)
        for row in self.rows():
            uid = row["evaluation_id"]
            self.assertEqual(UUID(uid).version, 4)
            self.assertEqual(datetime.fromisoformat(row["started_at_utc"]).utcoffset(), timedelta(0))
            reports = list(self.root.glob(f"*_{uid}*.json"))
            self.assertEqual(len(reports), 2)
            for path in reports:
                data = json.loads(path.read_text())
                result = data if path.name.endswith("_summary.json") else data["random"]
                for key in ("evaluation_id", "started_at_utc"):
                    self.assertEqual(result[key], row[key])

    def test_failed_csv_replacement_restores_json_pair(self):
        uid = self.evaluate()
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        replace = Path.replace

        def fail_on_csv(source, target):
            if target.suffix == ".csv":
                raise PermissionError("CSV zajęty")
            return replace(source, target)

        with patch.object(Path, "replace", fail_on_csv), self.assertRaises(PermissionError):
            self.evaluate(seed=456, evaluation_id=uid, overwrite=True)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})

    def test_overwrite_requires_explicit_existing_id(self):
        uid = self.evaluate(suites=("random", "mixed"))
        other = self.evaluate()
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaises(FileExistsError):
            self.evaluate(evaluation_id=uid)
        with self.assertRaises(ValueError):
            self.evaluate(overwrite=True)
        with self.assertRaises(FileNotFoundError):
            self.evaluate(evaluation_id=str(uuid4()), overwrite=True)
        with self.assertRaises(ValueError):
            self.evaluate(evaluation_id=uid, overwrite=True, step=42)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})

        self.evaluate(seed=456, evaluation_id=uid, overwrite=True)
        self.assertCountEqual([(r["evaluation_id"], r["seed_base"]) for r in self.rows()],
                              [(other, "123"), (uid, "456")])
        details = json.loads(next(self.root.glob(f"*_{uid}.json")).read_text())
        self.assertEqual(list(details), ["random"])
        self.assertEqual(details["random"]["seed_base"], 456)
        summary = json.loads(next(self.root.glob(f"*_{uid}_summary.json")).read_text())
        self.assertEqual(summary["suites"], ["random"])
        for path in self.root.glob(f"*_{other}*.json"):
            self.assertEqual(path.read_bytes(), before[path])


if __name__ == "__main__":
    unittest.main()
