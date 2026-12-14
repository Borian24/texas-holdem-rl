"""Regresje odczytu nagród przez PettingZoo AEC (#72)."""

import unittest
from unittest.mock import patch

import config
from environment import IllegalActionError, TexasHoldemTournament
from observation import schema


class AECRewardTests(unittest.TestCase):
    def setUp(self):
        self.env = TexasHoldemTournament(num_players=4, starting_chips=200)
        self.env.reset(seed=10)

    def test_rewards_are_consumed_by_the_respective_players_on_legal_moves(self):
        env = self.env
        for _ in range(3):
            env.step(schema.ACTION_FOLD)
        self.assertEqual(env.completed_hands, 1)
        self.assertEqual(env.agent_selection, "player_0")
        env.step(schema.ACTION_CHECK_CALL)

        self.assertEqual(env.agent_selection, "player_1")
        self.assertEqual(env.last()[1], -1 / 200)
        with self.assertRaises(IllegalActionError):
            env.step(-1)
        self.assertEqual(env.last()[1], -1 / 200)
        env.step(schema.ACTION_CHECK_CALL)

        self.assertEqual(env.agent_selection, "player_2")
        self.assertEqual(env.last()[1], 1 / 200)
        env.step(schema.ACTION_CHECK_CALL)
        self.assertEqual(env.agent_selection, "player_3")
        env.step(schema.ACTION_CHECK_CALL)

        self.assertEqual(env.agent_selection, "player_2")
        self.assertEqual(env.completed_hands, 1)
        self.assertEqual(env.last()[1], 0.0)
        for actor in ("player_2", "player_3", "player_0"):
            self.assertEqual(env.agent_selection, actor)
            env.step(schema.ACTION_CHECK_CALL)
        self.assertEqual(env.agent_selection, "player_1")
        self.assertEqual(env.last()[1], 0.0)

    def test_terminal_players_receive_chip_and_placement_rewards(self):
        env = self.env
        # Stały seed daje wygraną player_3 po all-inie czterech graczy.
        with patch.object(config, "PLACEMENT_REWARD_WEIGHT", 1.5):
            env.step(schema.ACTION_ALL_IN)
            for _ in range(3):
                env.step(schema.ACTION_CHECK_CALL)

        self.assertEqual(env.finishing_positions, {
            "player_0": 3.0, "player_1": 3.0, "player_2": 3.0, "player_3": 1.0,
        })
        received = {}
        for agent in env.agent_iter():
            _, reward, terminated, truncated, _ = env.last()
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            received[agent] = reward
            env.step(None)
        self.assertEqual(set(received), set(env.possible_agents))
        for agent, reward in received.items():
            self.assertAlmostEqual(reward, 4.5 if agent == "player_3" else -1.5)
