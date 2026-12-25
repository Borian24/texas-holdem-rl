"""Przydział stylów botów w turniejach treningowych."""

import unittest
from unittest.mock import patch

import config
from observation import schema
from training.learner_environment import PokerLearnerEnv


class PhaseOpponentTests(unittest.TestCase):
    def make_env(self):
        with patch.object(config, "TRAINING_PHASE", 1):
            env = PokerLearnerEnv(
                opponent_weights={"random": 0.5, "passive": 0.4, "mixed": 0.1},
            )
        self.addCleanup(env.close)
        return env

    def test_styles_stay_fixed_across_hands_in_one_tournament(self):
        env = self.make_env()
        env.reset(seed=13)
        tournament_id = env.poker_env.tournament_id
        assigned = env.opponent_styles.copy()
        self.assertEqual(set(assigned), set(env.poker_env.possible_agents) - {env.learner})
        self.assertGreater(len(set(assigned.values())), 1)
        choose_action = env._choose_opponent_action
        acted_in_hands = set()

        def check_assignment(agent, observation, mask):
            self.assertEqual(env.opponent_styles[agent], assigned[agent])
            acted_in_hands.add(env.poker_env.completed_hands)
            return choose_action(agent, observation, mask)

        with patch.object(env, "_choose_opponent_action", side_effect=check_assignment):
            for _ in range(32):
                _, _, terminated, truncated, _ = env.step(schema.ACTION_CHECK_CALL)
                self.assertEqual(env.poker_env.tournament_id, tournament_id)
                self.assertEqual(env.opponent_styles, assigned)
                if len(acted_in_hands) >= 2 or terminated or truncated:
                    break
        self.assertGreaterEqual(len(acted_in_hands), 2)

    def test_resetting_one_environment_preserves_the_other_assignments(self):
        first = self.make_env()
        second = self.make_env()
        first.reset(seed=10)
        second.reset(seed=12)
        second_id = second.poker_env.tournament_id
        first_styles = first.opponent_styles.copy()
        second_styles = second.opponent_styles.copy()
        self.assertNotEqual(first_styles, second_styles)

        first.reset(seed=14)
        self.assertNotEqual(first.opponent_styles, first_styles)
        self.assertEqual(second.opponent_styles, second_styles)
        second.step(schema.ACTION_CHECK_CALL)
        self.assertEqual(second.poker_env.tournament_id, second_id)
        self.assertEqual(second.opponent_styles, second_styles)


if __name__ == "__main__":
    unittest.main()
