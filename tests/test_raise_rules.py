"""Minimalne podbicie i ponowne otwarcie licytacji (#83)."""

import unittest

from environment import IllegalActionError, TexasHoldemTournament
from observation import schema


class RaiseRulesTests(unittest.TestCase):
    def assert_mask(self, env, expected):
        self.assertEqual(env.observe(env.agent_selection)["action_mask"].tolist(), expected)

    def pay(self, env, action, amount):
        game = env.rlcard_env.game
        player = game.players[game.game_pointer]
        before = player.in_chips
        env.step(action)
        self.assertEqual(player.in_chips - before, amount)

    def _deal_with_stacks(self, stacks):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        env.opponent_stats.finish_hand(showdown_players=(), winners=())
        env.tournament_chips.update(zip(env.possible_agents, stacks))
        env._start_new_hand()
        return env

    def test_short_big_blind_preserves_nominal_call_and_real_pot(self):
        env = self._deal_with_stacks([200, 200, 1, 399])
        game = env.rlcard_env.game
        self.assertEqual(env.agent_selection, "player_3")
        self.assertAlmostEqual(env.observe("player_3")["observation"][schema.TO_CALL_INDEX], 2 / 800)
        self.assertEqual(game.dealer.pot, 2)
        self.assert_mask(env, [1, 1, 0, 0, 1])
        self.pay(env, schema.ACTION_CHECK_CALL, 2)
        self.assertEqual(game.players[2].in_chips, 1)
        self.assertEqual(game.dealer.pot, 4)
        self.pay(env, schema.ACTION_RAISE_POT, 4)
        self.assertEqual(max(game.round.raised), 4)

    def test_short_big_blind_in_heads_up_does_not_require_unmatched_call(self):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        env.opponent_stats.finish_hand(showdown_players=(), winners=())
        env.tournament_chips.update(player_0=799, player_1=1, player_2=0, player_3=0)
        env.terminations.update(player_2=True, player_3=True)
        env._start_new_hand()
        self.assertGreaterEqual(env.completed_hands, 1)
        self.assertEqual(sum(env.tournament_chips.values()), 800)

    def test_lone_player_facing_an_all_in_can_only_fold_or_call(self):
        env = self._deal_with_stacks([300, 200, 200, 100])
        env.step(schema.ACTION_ALL_IN)
        env.step(schema.ACTION_FOLD)
        env.step(schema.ACTION_FOLD)
        self.assertEqual(env.agent_selection, "player_2")
        self.assert_mask(env, [1, 1, 0, 0, 0])
        with self.assertRaises(IllegalActionError):
            env.step(schema.ACTION_ALL_IN)
        self.pay(env, schema.ACTION_CHECK_CALL, 98)
        self.assertEqual(sum(env.tournament_chips.values()), 800)

    def test_blinds_and_minimum_after_a_full_raise(self):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        self.assert_mask(env, [1, 1, 0, 0, 1])
        with self.assertRaises(IllegalActionError):
            env.step(schema.ACTION_RAISE_POT)
        self.assertEqual(env.agent_selection, "player_3")
        self.pay(env, schema.ACTION_CHECK_CALL, 2)
        self.assert_mask(env, [1, 1, 0, 1, 1])
        self.pay(env, schema.ACTION_RAISE_POT, 5)  # z 2 do 5, minimum rośnie do 3
        self.assert_mask(env, [1, 1, 0, 1, 1])
        self.pay(env, schema.ACTION_RAISE_POT, 10)  # z 5 do 11 (SB już wpłacił 1)
        self.assertEqual(max(env.rlcard_env.game.round.raised), 11)

    def test_short_all_ins_reopen_only_when_the_player_faces_a_full_raise(self):
        for second_all_in in (False, True):
            with self.subTest(second_all_in=second_all_in):
                env = TexasHoldemTournament()
                env.reset(seed=10)
                env.opponent_stats.finish_hand(showdown_players=(), winners=())
                bb_stack = 8 if second_all_in else 200
                env.tournament_chips.update(
                    player_0=594 - bb_stack, player_1=6, player_2=bb_stack, player_3=200
                )
                env._start_new_hand()
                self.pay(env, schema.ACTION_CHECK_CALL, 2)
                self.pay(env, schema.ACTION_RAISE_POT, 5)
                self.assert_mask(env, [1, 1, 0, 0, 1])
                self.pay(env, schema.ACTION_ALL_IN, 5)  # SB do 6, wzrost o 1
                self.assertEqual(env.agent_selection, "player_2")
                if second_all_in:
                    self.assert_mask(env, [1, 1, 0, 0, 1])
                    self.pay(env, schema.ACTION_ALL_IN, 6)  # BB do 8, wzrost o 2
                else:
                    # BB jeszcze nie działał i może podbić nawet po krótkim all-inie.
                    self.assert_mask(env, [1, 1, 1, 1, 1])
                    self.pay(env, schema.ACTION_CHECK_CALL, 4)
                self.pay(env, schema.ACTION_CHECK_CALL, 6 if second_all_in else 4)
                self.assertEqual(env.agent_selection, "player_0")
                if second_all_in:
                    self.assert_mask(env, [1, 1, 1, 1, 1])
                    self.pay(env, schema.ACTION_RAISE_HALF_POT, 13)
                else:
                    self.assert_mask(env, [1, 1, 0, 0, 0])
                    with self.assertRaises(IllegalActionError):
                        env.step(schema.ACTION_ALL_IN)
                    self.pay(env, schema.ACTION_CHECK_CALL, 1)
