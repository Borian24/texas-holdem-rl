"""Regresje #66 i #75: odrzucone propozycje nie są wykonanymi ruchami."""

import unittest
from collections import Counter
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import config
from environment import IllegalActionError, TexasHoldemTournament
from evaluation.evaluator import EvaluationAccumulator, HAND_CATEGORY_NAMES
from evaluation.evaluator_ppo import PPOEvaluator
from observation import schema


class ActionExecutionTests(unittest.TestCase):
    def test_illegal_action_leaves_table_unchanged(self):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        env.step(schema.ACTION_ALL_IN)
        actor = env.agent_selection
        obs = env.observe(actor)
        masked = int(np.flatnonzero(obs["action_mask"] == 0)[0])
        history = deepcopy(vars(env.action_history))
        stats = deepcopy(vars(env.opponent_stats))
        rewards = env.rewards.copy()
        with patch.object(env.rlcard_env, "step", wraps=env.rlcard_env.step) as engine:
            for action in (masked, -1, config.ACTION_SPACE, None, False, 1.5):
                with self.subTest(action=action), self.assertRaises(IllegalActionError):
                    env.step(action)
                self.assertEqual(env.agent_selection, actor)
                self.assertEqual(vars(env.action_history), history)
                self.assertEqual(vars(env.opponent_stats), stats)
                self.assertEqual(env.rewards, rewards)
                engine.assert_not_called()
            env.step(np.int64(schema.ACTION_CHECK_CALL))
            engine.assert_called_once_with(schema.ACTION_CHECK_CALL)
            self.assertEqual(env.action_history.last_actions[actor], schema.ACTION_CHECK_CALL)

    def test_incorrect_mask_cannot_trigger_rlcard_fallback(self):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        env.step(schema.ACTION_ALL_IN)
        # Po all-inie rywala z równym stackiem można już tylko spasować
        # albo sprawdzić. Symulujemy błędną maskę udostępnioną agentowi.
        mask = env.observe(env.agent_selection)["action_mask"]
        self.assertEqual(mask[schema.ACTION_ALL_IN], 0)
        mask[schema.ACTION_ALL_IN] = 1
        with self.assertRaisesRegex(IllegalActionError, "RLCard"):
            env.step(schema.ACTION_ALL_IN)
        self.assertIsNone(env.action_history.last_actions[env.agent_selection])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.reports = root / "reports"
        self.reports.mkdir()
        # Politykę podmieniamy w teście, ale ewaluator nadal archiwizuje plik wejściowy.
        weights = root / "model.pth"
        weights.write_bytes(b"test policy")
        self.evaluator = PPOEvaluator(
            num_tournaments=1, model_path=weights, report_dir=self.reports,
            baseline_model_path=weights,
        )

    def evaluate(self, action, suite="passive"):
        def policy(batch):
            return SimpleNamespace(act=np.array([action]))

        with patch.object(self.evaluator, "load_policy", return_value=policy):
            return self.evaluator.evaluate(suites=(suite,), stage="validation")[suite]

    def test_illegal_proposal_stops_learner_and_baseline_without_report(self):
        for suite, actor in (("passive", "player_0"), ("baseline", "player_3")):
            with self.subTest(suite=suite), patch.object(EvaluationAccumulator, "record_action") as record:
                with self.assertRaisesRegex(RuntimeError, f"turniej 1.*{actor}.*akcja 5.*maska"):
                    self.evaluate(config.ACTION_SPACE, suite)
                record.assert_not_called()
                self.assertFalse(list(self.reports.iterdir()))

    def test_illegal_all_in_after_opponent_shove_is_not_counted(self):
        with patch.object(self.evaluator, "_opponent_action", return_value=schema.ACTION_ALL_IN), \
                patch.object(EvaluationAccumulator, "record_action") as record:
            with self.assertRaisesRegex(RuntimeError, "turniej 1.*player_0.*akcja 4.*maska"):
                self.evaluate(schema.ACTION_ALL_IN)
            record.assert_not_called()
            self.assertFalse(list(self.reports.iterdir()))

    def test_engine_failure_does_not_count_learner_action(self):
        env = self.evaluator.env
        step = env.step

        def fail_on_learner(action):
            if env.agent_selection != "player_0":
                return step(action)
            with patch.object(env.rlcard_env, "step", side_effect=RuntimeError("awaria RLCard")):
                return step(action)

        with patch.object(env, "step", side_effect=fail_on_learner), \
                patch.object(EvaluationAccumulator, "record_action") as record:
            with self.assertRaisesRegex(RuntimeError, "awaria RLCard"):
                self.evaluate(schema.ACTION_ALL_IN)
            record.assert_not_called()
            self.assertIsNone(env.action_history.last_actions["player_0"])
            self.assertFalse(list(self.reports.iterdir()))

    @patch.object(config, "EVAL_MAX_ACTIONS_PER_MATCH", 2)
    def test_legal_all_in_counted_once(self):
        result = self.evaluate(schema.ACTION_ALL_IN)
        self.assertEqual(result.decisions, 1)
        self.assertEqual(result.actions_by_street["preflop"], {"all_in": 1})
        self.assertEqual(result.action_rates["all_in"], 1.0)

    @patch.object(config, "EVAL_MAX_HANDS_PER_MATCH", 1)
    def test_checks_closing_streets_and_hand_use_previous_observation(self):
        # Przy pasywnych rywalach button zamyka licytację na flopie, turnie
        # i riverze. Porównujemy raport z kartami tuż przed każdym checkiem.
        env = self.evaluator.env
        step = env.step
        categories = Counter()

        def trace(action):
            if env.agent_selection == "player_0" and env.rlcard_env.game.stage.value > 0:
                obs = env.observe("player_0")["observation"]
                categories[HAND_CATEGORY_NAMES[np.argmax(obs[schema.HAND_CATEGORY])]] += 1
            return step(action)

        with patch.object(env, "step", side_effect=trace):
            result = self.evaluate(schema.ACTION_CHECK_CALL)
        self.assertEqual(env.completed_hands, 1)
        self.assertEqual(result.decisions, 4)
        self.assertEqual(result.actions_by_street, {
            "preflop": {"call": 1}, "flop": {"check": 1},
            "turn": {"check": 1}, "river": {"check": 1},
        })
        checks = {k: v["check"] for k, v in result.actions_by_hand_category.items() if "check" in v}
        self.assertEqual(checks, categories)
