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
