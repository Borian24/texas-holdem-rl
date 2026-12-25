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
        self.assert_mask(env, [1, 1, 1, 1, 1])
        self.pay(env, schema.ACTION_CHECK_CALL, 2)
        self.assertEqual(game.players[2].in_chips, 1)
        self.assertEqual(game.dealer.pot, 4)
        self.pay(env, schema.ACTION_RAISE_POT, 6)
        self.assertEqual(max(game.round.raised), 6)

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

    def test_blinds_allow_both_opening_raises(self):
        for action, payment in ((schema.ACTION_RAISE_HALF_POT, 4), (schema.ACTION_RAISE_POT, 5)):
            with self.subTest(action=action):
                env = TexasHoldemTournament()
                env.reset(seed=10)
                game = env.rlcard_env.game
                self.assert_mask(env, [1, 1, 1, 1, 1])
                self.pay(env, action, payment)
                self.assertEqual(max(game.round.raised), payment)
                self.assertEqual(game.dealer.pot, 3 + payment)
                self.assertEqual(game.round.min_raise, payment - 2)

    def test_minimum_after_a_full_raise(self):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        self.pay(env, schema.ACTION_RAISE_POT, 5)
        self.assert_mask(env, [1, 1, 1, 1, 1])
        self.pay(env, schema.ACTION_RAISE_POT, 13)  # call 5 + pula 8
        self.assertEqual(env.rlcard_env.game.round.min_raise, 8)
        self.pay(env, schema.ACTION_RAISE_HALF_POT, 22)  # SB: call 12 + pół puli 10
        self.assertEqual(max(env.rlcard_env.game.round.raised), 23)

    def test_short_stack_masks_unaffordable_raises(self):
        for stack, expected in ((4, [1, 1, 0, 0, 1]), (5, [1, 1, 1, 0, 1]),
                                (6, [1, 1, 1, 1, 1]), (2, [1, 1, 0, 0, 0])):
            with self.subTest(stack=stack):
                env = self._deal_with_stacks([400 - stack, 200, 200, stack])
                self.assert_mask(env, expected)
                if not expected[3]:
                    with self.assertRaises(IllegalActionError):
                        env.step(schema.ACTION_RAISE_POT)

    def test_postflop_raise_uses_pot_and_resets_minimum(self):
        env = TexasHoldemTournament()
        env.reset(seed=10)
        for _ in range(4):
            env.step(schema.ACTION_CHECK_CALL)
        game = env.rlcard_env.game
        self.assertEqual(game.stage.value, schema.STREET_FLOP)
        self.assertEqual(game.round.min_raise, 2)
        self.assertEqual(game.dealer.pot, 8)
        self.pay(env, schema.ACTION_RAISE_HALF_POT, 4)
        self.assertEqual(max(game.round.raised), 4)
        self.assertEqual(game.round.min_raise, 4)

    def test_short_all_ins_reopen_only_when_the_player_faces_a_full_raise(self):
        for second_all_in in (False, True):
            with self.subTest(second_all_in=second_all_in):
                env = TexasHoldemTournament()
                env.reset(seed=10)
                env.opponent_stats.finish_hand(showdown_players=(), winners=())
                bb_stack = 12 if second_all_in else 200
                env.tournament_chips.update(
                    player_0=592 - bb_stack, player_1=8, player_2=bb_stack, player_3=200
                )
                env._start_new_hand()
                self.pay(env, schema.ACTION_CHECK_CALL, 2)
                self.pay(env, schema.ACTION_RAISE_POT, 7)
                self.assert_mask(env, [1, 1, 0, 0, 1])
                self.pay(env, schema.ACTION_ALL_IN, 7)  # SB do 8, wzrost o 1
                self.assertEqual(env.agent_selection, "player_2")
                if second_all_in:
                    self.assert_mask(env, [1, 1, 0, 0, 1])
                    self.pay(env, schema.ACTION_ALL_IN, 10)  # BB do 12, wzrost o 4
                else:
                    # BB jeszcze nie działał i może podbić nawet po krótkim all-inie.
                    self.assert_mask(env, [1, 1, 1, 1, 1])
                    self.pay(env, schema.ACTION_CHECK_CALL, 6)
                self.pay(env, schema.ACTION_CHECK_CALL, 10 if second_all_in else 6)
                self.assertEqual(env.agent_selection, "player_0")
                if second_all_in:
                    self.assert_mask(env, [1, 1, 1, 1, 1])
                    self.pay(env, schema.ACTION_RAISE_HALF_POT, 24)
                else:
                    self.assert_mask(env, [1, 1, 0, 0, 0])
                    with self.assertRaises(IllegalActionError):
                        env.step(schema.ACTION_ALL_IN)
                    self.pay(env, schema.ACTION_CHECK_CALL, 1)
