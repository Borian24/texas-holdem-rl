"""Rotacja miejsca względem startowego buttona i wznowienie treningu (#85)."""

import unittest
from unittest.mock import patch

import numpy as np

import config
from environment import TexasHoldemTournament
from observation import schema
from training.learner_environment import PokerLearnerEnv


class TrainingButtonRotationTests(unittest.TestCase):
    def make_env(self, worker_index=0):
        with patch.object(config, "TRAINING_PHASE", 1):
            env = PokerLearnerEnv(learner="player_2", initial_seed=123, worker_index=worker_index)
        self.addCleanup(env.close)
        return env

    def trace(self, env):
        poker = env.poker_env
        opening = []
        reset = poker.reset

        def capture_opening(**kwargs):
            reset(**kwargs)
            game = poker.rlcard_env.game
            button = poker.dealer_idx
            learner_obs = poker.observe(env.learner)["observation"]
            relative_button = int(np.argmax(learner_obs[schema.BUTTON_POSITION]))
            self.assertEqual(poker.agent_selection, poker.possible_agents[(button + 3) % 4])
            expected_blinds = [0] * 4
            expected_blinds[(button + 1) % 4] = game.small_blind
            expected_blinds[(button + 2) % 4] = game.big_blind
            self.assertEqual([p.in_chips for p in game.players], expected_blinds)
            expected_relative = expected_blinds[2:] + expected_blinds[:2]
            np.testing.assert_allclose(
                learner_obs[schema.STREET_CONTRIBUTIONS],
                np.array(expected_relative) / (4 * poker.starting_chips),
            )
            opening.append((relative_button, learner_obs.tobytes()))

        with patch.object(poker, "reset", side_effect=capture_opening):
            env.reset()
        self.assertEqual(set(env.opponent_styles), set(poker.possible_agents) - {env.learner})
        return opening[0], env.opponent_styles.copy()

    def test_round_robin_and_resume(self):
        env = self.make_env()
        first_three = [self.trace(env) for _ in range(3)]
        state = env.tournament_seed_state
        continued = [self.trace(env) for _ in range(3)]
        all_traces = first_three + continued
        self.assertEqual([opening[0] for opening, _ in all_traces], [0, 1, 2, 3, 0, 1])

        fresh = self.make_env()
        self.assertEqual([self.trace(fresh) for _ in range(3)], first_three)

        resumed = self.make_env()
        resumed.next_episode_number = state["next_episode_number"]
        self.assertEqual([self.trace(resumed) for _ in range(3)], continued)

    def test_workers_start_on_different_positions(self):
        self.assertEqual(
            [self.trace(self.make_env(i))[0][0] for i in range(4)],
            [0, 1, 2, 3],
        )

    def test_direct_reset_keeps_evaluation_button(self):
        env = TexasHoldemTournament()
        env.reset(seed=123, options={"starting_button": 3})
        self.assertEqual(env.dealer_idx, 3)
        for _ in range(4):
            env.reset(seed=123)
            self.assertEqual(env.dealer_idx, 0)
