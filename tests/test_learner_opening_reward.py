"""Bilans wypłat przed pierwszą decyzją ucznia (#74)."""

import unittest
from unittest.mock import patch

import config
from observation import schema
from training.learner_environment import PokerLearnerEnv


class LearnerOpeningRewardTest(unittest.TestCase):
    def test_opening_payout_is_counted_once_on_the_first_legal_move(self):
        with patch.object(config, "TRAINING_PHASE", 1):
            env = PokerLearnerEnv(learner="player_2", worker_index=2)
        self.addCleanup(env.close)
        poker = env.poker_env

        # Uczeń siedzi na BB. Trzy pasy rozstrzygają rozdanie bez jego ruchu.
        with patch.object(env, "_choose_opponent_action", return_value=schema.ACTION_FOLD):
            env.reset(seed=10)
            # Wróć do tego samego ustawienia buttona, żeby drugi reset
            # wygenerował identyczną wypłatę i ujawnił ewentualne podwojenie.
            env.next_episode_number = 0
            _, reset_info = env.reset(seed=10)
            self.assertEqual(poker.completed_hands, 1)
            self.assertEqual(poker.agent_selection, env.learner)
            self.assertEqual(reset_info["table_actions_this_step"], 5)
            opening_reward = 1 / poker.starting_chips
            self.assertEqual(poker.tournament_chips[env.learner], poker.starting_chips + 1)

            with self.assertRaises(ValueError):
                env.step(-1)

            _, first, terminated, truncated, first_info = env.step(schema.ACTION_CHECK_CALL)
            self.assertFalse(terminated or truncated)
            self.assertEqual(first_info["table_actions_this_step"], 3)
            self.assertAlmostEqual(first, 3 / poker.starting_chips)

            _, second, _, _, second_info = env.step(schema.ACTION_CHECK_CALL)
            episode_gain = poker.tournament_chips[env.learner] - poker.starting_chips
            self.assertAlmostEqual(first + second, episode_gain / poker.starting_chips)
            self.assertEqual(reset_info["opening_reward"], opening_reward)
            self.assertEqual(first_info["opening_reward"], opening_reward)
            self.assertEqual(second_info["opening_reward"], 0.0)


class LearnerDecisionLimitTest(unittest.TestCase):
    def test_fold_only_tournament_is_truncated_and_next_episode_has_a_fresh_limit(self):
        with patch.object(config, "TRAINING_PHASE", 1):
            env = PokerLearnerEnv(max_learner_decisions=4)
        self.addCleanup(env.close)
        with patch.object(env, "_choose_opponent_action", return_value=schema.ACTION_FOLD):
            for seed in (10, 11):
                env.reset(seed=seed)
                for index in range(4):
                    obs, _, terminated, truncated, info = env.step(schema.ACTION_FOLD)
                    self.assertFalse(terminated)
                    self.assertEqual(truncated, index == 3)
                self.assertEqual(info["stop_reason"], "learner_decision_limit")
                self.assertTrue(obs["mask"].any())
                self.assertEqual(env.poker_env.finishing_positions, {})
                with self.assertRaises(RuntimeError):
                    env.step(schema.ACTION_FOLD)

    def test_tianshou_collector_finishes_requested_episodes_at_the_limit(self):
        import torch
        from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
        from tianshou.data import Collector
        from tianshou.env import DummyVectorEnv

        class FoldScores(torch.nn.Module):
            def forward(self, obs, state=None, info=None):
                scores = torch.zeros((len(obs), config.ACTION_SPACE))
                scores[:, schema.ACTION_FOLD] = 1.0
                return scores, state

        with patch.object(config, "TRAINING_PHASE", 1):
            env = PokerLearnerEnv(max_learner_decisions=4)
        vector = DummyVectorEnv([lambda: env])
        self.addCleanup(vector.close)
        policy = DiscreteQLearningPolicy(model=FoldScores(), action_space=env.action_space)
        bot_actions = 0

        def fold(*args):
            nonlocal bot_actions
            bot_actions += 1
            self.assertLess(bot_actions, 40, "Kolektor nie zakończył dwóch epizodów")
            return schema.ACTION_FOLD

        with patch.object(env, "_choose_opponent_action", side_effect=fold):
            stats = Collector(policy, vector).collect(n_episode=2, reset_before_collect=True)
        self.assertEqual(stats.n_collected_episodes, 2)
        self.assertEqual(stats.n_collected_steps, 8)
