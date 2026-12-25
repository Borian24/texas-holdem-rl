"""Rozliczenie puli głównej, bocznej i niesprawdzonej wpłaty (#84)."""

import unittest
from unittest.mock import patch

from rlcard.games.base import Card

from environment import TexasHoldemTournament
from observation import schema


class SidePotTests(unittest.TestCase):
    def play_hand(self, button_hand, small_blind_hand):
        env = TexasHoldemTournament(num_players=4, starting_chips=200)
        env.reset(seed=10)
        env.opponent_stats.finish_hand()
        env.tournament_chips.update(player_0=300, player_1=247, player_2=202, player_3=51)
        env._start_new_hand()
        game = env.rlcard_env.game

        def cards(codes):
            return [Card(code[0], code[1]) for code in codes.split()]

        game.players[0].hand = cards(button_hand)
        game.players[1].hand = cards(small_blind_hand)
        game.players[2].hand = cards("S9 H9")  # Trójka po wyłożeniu stołu, ale gracz pasuje.
        game.players[3].hand = cards("SA HA")
        board = cards("S2 H3 D7 C9 SJ")

        with patch.object(game.dealer, "deal_card", side_effect=board):
            for actor, action in (
                ("player_3", schema.ACTION_ALL_IN),
                ("player_0", schema.ACTION_ALL_IN),
                ("player_1", schema.ACTION_CHECK_CALL),
                ("player_2", schema.ACTION_FOLD),
            ):
                self.assertEqual(env.agent_selection, actor)
                env.step(action)
        self.assertEqual(env.completed_hands, 1)
        self.assertEqual(sum(env.tournament_chips.values()), 800)
        self.assertGreaterEqual(min(env.tournament_chips.values()), 0)
        return env

    def test_different_winners_and_uncalled_overbet(self):
        env = self.play_hand("SQ HQ", "SK HK")
        self.assertEqual(env.tournament_chips, {
            "player_0": 53, "player_1": 392, "player_2": 200, "player_3": 155,
        })
        stats = env.opponent_stats.players
        self.assertEqual([stats[a].showdown_wins for a in env.possible_agents], [0, 1, 0, 1])
        self.assertEqual([stats[a].showdowns for a in env.possible_agents], [1, 1, 0, 1])

    def test_tied_main_pot_awards_odd_chip_to_first_winner_after_button(self):
        env = self.play_hand("SQ HQ", "DA CA")
        # Pula główna 155 = 78 dla SB i 77 dla player_3. SB bierze też boczną 392.
        self.assertEqual(env.tournament_chips, {
            "player_0": 53, "player_1": 470, "player_2": 200, "player_3": 77,
        })
        stats = env.opponent_stats.players
        self.assertEqual([stats[a].showdown_wins for a in env.possible_agents], [0, 1, 0, 1])
