"""Pozycja buttona, blindy i kolejność gry po przejściu do heads-up (#70)."""

import unittest

import numpy as np

from environment import TexasHoldemTournament
from observation import schema


class HeadsUpTests(unittest.TestCase):
    @staticmethod
    def start_hand(seats, button):
        env = TexasHoldemTournament(num_players=4, starting_chips=200)
        env.reset(seed=10)
        # Zostawiamy oryginalne numery miejsc. RLCard numeruje tylko aktywnych,
        # natomiast obserwacja musi nadal uwzględniać cztery miejsca.
        env.opponent_stats.finish_hand(showdown_players=(), winners=())
        env.agents = [env.possible_agents[i] for i in seats]
        for agent in env.possible_agents:
            env.terminations[agent] = agent not in env.agents
            env.tournament_chips[agent] = 0
        for agent in env.agents:
            env.tournament_chips[agent] = 200
        env.tournament_chips[env.agents[0]] += 800 - 200 * len(seats)
        env.dealer_idx = button
        env._start_new_hand()
        return env

    def assert_actor(self, env, index):
        game = env.rlcard_env.game
        self.assertEqual(env.agent_selection, env.active_agents[index])
        self.assertEqual(game.game_pointer, index)
        self.assertEqual(game.round.game_pointer, index)

    def test_heads_up_both_buttons_through_showdown(self):
        for button in (0, 1):
            with self.subTest(button=button):
                env = self.start_hand((1, 3), button)
                game = env.rlcard_env.game
                bb = 1 - button
                self.assertEqual(game.dealer_id, button)
                self.assertEqual(env.dealer_idx, button)
                self.assertEqual(game.round.raised[button], 1)
                self.assertEqual(game.round.raised[bb], 2)
                for i, blind in ((button, 1), (bb, 2)):
                    player = game.players[i]
                    seat = env.active_agents[i]
                    self.assertEqual(player.in_chips, blind)
                    self.assertEqual(player.remained_chips, env.tournament_chips[seat] - blind)
                    obs = env.observe(seat)["observation"]
                    self.assertEqual(np.argmax(obs[schema.BUTTON_POSITION]), 0 if i == button else 2)
                    self.assertAlmostEqual(obs[schema.POT_INDEX], 3 / 800)
                    self.assertAlmostEqual(obs[schema.TO_CALL_INDEX], (2 - blind) / 800)
                    self.assertAlmostEqual(obs[schema.PLAYER_STACKS.start], player.remained_chips / 800)
                    for block in (schema.STREET_CONTRIBUTIONS, schema.HAND_CONTRIBUTIONS):
                        self.assertAlmostEqual(obs[block.start], blind / 800)

                # Call i check przed flopem, następnie same checki do showdownu.
                for street in range(4):
                    for actor in ((button, bb) if street == 0 else (bb, button)):
                        self.assertEqual(game.stage.value, street)
                        self.assert_actor(env, actor)
                        env.step(schema.ACTION_CHECK_CALL)

                self.assertEqual(env.completed_hands, 1)
                self.assertEqual(sum(env.tournament_chips.values()), 800)
                self.assertEqual(game.dealer_id, bb)
                self.assert_actor(env, bb)
                self.assertEqual(game.players[bb].in_chips, 1)
                self.assertEqual(game.players[button].in_chips, 2)

    def test_multiway_blinds_and_first_actor_unchanged(self):
        for seats in ((0, 2, 3), (0, 1, 2, 3)):
            count = len(seats)
            for button in range(count):
                with self.subTest(seats=seats, button=button):
                    env = self.start_hand(seats, button)
                    game = env.rlcard_env.game
                    expected = [0] * count
                    expected[(button + 1) % count] = 1
                    expected[(button + 2) % count] = 2
                    self.assertEqual([p.in_chips for p in game.players], expected)
                    self.assertEqual(game.round.raised, expected)
                    self.assert_actor(env, (button + 3) % count)
                    for _ in seats:
                        env.step(schema.ACTION_CHECK_CALL)
                    self.assertEqual(game.stage.value, schema.STREET_FLOP)
                    self.assert_actor(env, (button + 1) % count)

    def test_button_after_eliminations(self):
        fold, call = schema.ACTION_FOLD, schema.ACTION_CHECK_CALL
        # Przy stałym rozdaniu pierwszy gracz wchodzi all-in. Pozostali
        # odpowiadają w kolejności ruchu, a RLCard rozlicza prawdziwy showdown.
        cases = (
            # Odpada gracz przed buttonem albo sam button.
            (4, 2, (fold, fold, call), (0, 2, 3), 3),
            (4, 1, (call, fold, fold), (0, 2, 3), 2),
            # W heads-up poprzedni BB przechodzi na button/SB.
            (3, 2, (call, fold), (0, 1), 1),
            (4, 2, (fold, call, call), (0, 2), 0),
            # Jeśli BB też odpadł, obowiązuje zwykła kolejność miejsc.
            (4, 1, (call, fold, call), (0, 2), 2),
        )
        for count, button, replies, survivors, next_button in cases:
            with self.subTest(count=count, button=button, replies=replies):
                env = self.start_hand(range(count), button)
                for action in (schema.ACTION_ALL_IN, *replies):
                    env.step(action)
                self.assertEqual(env.completed_hands, 1)
                self.assertEqual(env.active_agents, [f"player_{i}" for i in survivors])
                # PettingZoo najpierw usuwa wyeliminowanych z kolejki.
                while env.terminations[env.agent_selection]:
                    env.step(None)
                index = survivors.index(next_button)
                self.assertEqual(env.dealer_idx, index)
                self.assertEqual(env.rlcard_env.game.dealer_id, index)
                sb = index if len(survivors) == 2 else (index + 1) % len(survivors)
                bb = (sb + 1) % len(survivors)
                self.assertEqual(env.rlcard_env.game.players[sb].in_chips, 1)
                self.assertEqual(env.rlcard_env.game.players[bb].in_chips, 2)
                self.assert_actor(env, (bb + 1) % len(survivors))
