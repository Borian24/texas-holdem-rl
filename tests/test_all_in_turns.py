"""Gracze all-in zachowują udział w puli, ale nie otrzymują ruchów (#82)."""
import unittest
import numpy as np
from rlcard.games.limitholdem import PlayerStatus
from environment import TexasHoldemTournament


class AllInTurnsTests(unittest.TestCase):
    def test_short_all_in_with_two_betting_opponents(self):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        env.opponent_stats.finish_hand(showdown_players=(), winners=())
        env.tournament_chips.update(player_0=300, player_1=300, player_2=150, player_3=50)
        env._start_new_hand()
        game = env.rlcard_env.game
        env.step(4)  # player_3 wnosi krótki all-in.
        env.step(1)  # player_0 sprawdza.
        env.step(1)  # player_1 sprawdza.
        env.step(0)  # player_2 pasuje.
        self.assertEqual(game.players[3].status, PlayerStatus.ALLIN)
        self.assertEqual(env.agent_selection, "player_1")
        for _ in range(6):
            self.assertNotEqual(env.agent_selection, "player_3")
            env.step(1)
        self.assertEqual(env.completed_hands, 1)
        self.assertEqual(game.players[3].status, PlayerStatus.ALLIN)
        self.assertEqual(sum(env.tournament_chips.values()), 800)

    def test_random_tournaments_never_offer_an_all_in_player_a_move(self):
        rng = np.random.default_rng(42)
        for seed in range(100):
            env = TexasHoldemTournament()
            env.reset(seed=seed)
            for _ in range(5000):
                if not env.agents:
                    break
                agent = env.agent_selection
                observation, _, terminated, truncated, _ = env.last()
                if terminated or truncated:
                    env.step(None)
                    continue
                player = env.rlcard_env.game.players[env.active_agents.index(agent)]
                self.assertEqual(player.status, PlayerStatus.ALIVE, (seed, env.completed_hands))
                self.assertGreater(player.remained_chips, 0)
                env.step(int(rng.choice(np.flatnonzero(observation["action_mask"]))))
                self.assertEqual(sum(env.tournament_chips.values()), 800)
            self.assertFalse(env.agents, seed)

    def test_blind_all_in_is_skipped(self):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        env.opponent_stats.finish_hand(showdown_players=(), winners=())
        env.tournament_chips.update(player_0=399, player_1=1, player_2=200, player_3=200)
        env._start_new_hand()
        env.step(1)
        env.step(1)
        self.assertEqual(env.agent_selection, "player_2")
        self.assertEqual(env.rlcard_env.game.players[1].status, PlayerStatus.ALLIN)
