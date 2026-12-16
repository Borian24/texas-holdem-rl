import random
import uuid

import numpy as np
import rlcard
from gymnasium.spaces import Box, Dict, Discrete, MultiBinary
from pettingzoo import AECEnv
from rlcard.games.limitholdem import PlayerStatus
from rlcard.games.limitholdem.utils import compare_hands
from rlcard.games.nolimitholdem.game import Stage

import config
from placement import placement_reward
from observation import schema
from observation.actions import ActionHistory
from observation.opponent_stats import OpponentStatsTracker
from observation.state import (
    PlayerSnapshot,
    calculate_to_call,
    encode_base_observation,
)
from seeding import derive_seed

RAISE_ACTIONS = (schema.ACTION_RAISE_HALF_POT, schema.ACTION_RAISE_POT, schema.ACTION_ALL_IN)

action_mapping = {
    0: "fold",
    1: "check_call",
    2: "raise_half_pot",
    3: "raise_pot",
    4: "all_in"
}


class IllegalActionError(ValueError):
    """Próba wykonania ruchu spoza aktualnej maski legalnych akcji."""


def validate_action(action, mask: np.ndarray, actor: str) -> int:
    # Sprawdzamy typ przed indeksowaniem. NumPy interpretuje ujemny indeks
    # jako liczenie od końca, a bool jako maskę zamiast numeru akcji.
    if (not isinstance(action, (int, np.integer)) or isinstance(action, bool)
            or not 0 <= action < len(mask) or not mask[action]):
        raise IllegalActionError(f"{actor}: niedozwolona akcja {action}, maska {mask.tolist()}")
    return int(action)


class TexasHoldemTournament(AECEnv):
    def __init__(self, num_players=config.NUM_PLAYERS, starting_chips=config.STARTING_CHIPS, debug=False):
        super().__init__()
        self.num_players = num_players
        self.starting_chips = starting_chips
        self.debug = debug
        # Identyfikator instancji odróżnia równoległe środowiska. Polityki
        # przeciwników łączą go z numerem resetu, aby zachować wylosowany styl
        # przez cały jeden turniej, bez mieszania ośmiu procesów treningowych.
        self._environment_id = uuid.uuid4().hex
        self._tournament_number = 0
        
        self.possible_agents = [f"player_{i}" for i in range(num_players)]
        self.agents = self.possible_agents[:]

        self.observation_size = config.OBSERVATION_SIZE # Wielkość wekotra obserwacji
        self.action_spaces = {
            agent: Discrete(config.ACTION_SPACE)
            for agent in self.possible_agents
        }
        self.observation_spaces = {
            agent: Dict(
                {
                    "observation": Box(
                        low=0.0,
                        high=1.0,
                        shape=(self.observation_size,),
                        dtype=np.float32,
                    ),
                    "action_mask": MultiBinary(config.ACTION_SPACE),
                }
            )
            for agent in self.possible_agents
        }
        # PettingZoo pobiera obserwację przez `last()`, a następnie `step()`
        # ponownie sprawdza maskę tej samej decyzji. Cache zapobiega dwukrotnemu
        # liczeniu układu, drawów, historii i statystyk bez zmiany zwracanych
        # danych. Jest czyszczony po każdej zmianie stanu gry.
        self._observation_cache = {}
        # RLCard jest relatywnie drogi w konstrukcji. Przechowujemy jedną
        # instancję dla aktualnej liczby graczy i resetujemy ją między rękami.
        # Nowa instancja jest potrzebna dopiero po czyimś odpadnięciu.
        self.rlcard_env = None
        self._rlcard_player_count = None

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        starting_button = (options or {}).get("starting_button", 0)
        if type(starting_button) is not int or not 0 <= starting_button < self.num_players:
            raise ValueError(f"Niepoprawne miejsce startowe buttona: {starting_button!r}")

        # Seed jest opcjonalny: trening pozostaje losowy, natomiast ewaluacja
        # może odtwarzać te same rozdania dla kolejnych checkpointów.
        self._tournament_seed = seed
        self._hand_number = 0
        self._tournament_number += 1
        self.tournament_id = f"{self._environment_id}:{self._tournament_number}"
        self.agents = self.possible_agents[:]
        # Turniejowe żetony przechowujemy pod nazwami agentów, co ułatwi odczyt po bankructwach
        self.tournament_chips = {agent: self.starting_chips for agent in self.possible_agents}
        # Statystyki przeciwników obowiązują przez cały turniej, dlatego zerujemy
        # je przy resecie turnieju, a nie przy każdym nowym rozdaniu.
        self.opponent_stats = OpponentStatsTracker(self.possible_agents)
        self.dealer_idx = starting_button
        self.completed_hands = 0
        self.hand_wins = {agent: 0 for agent in self.possible_agents}
        self.finishing_positions = {}
        self._observation_cache.clear()
        
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.infos = {
            agent: {"tournament_id": self.tournament_id}
            for agent in self.agents
        }
        
        self._skip_agent_selection = None
        self._start_new_hand()
        self._deads_step_first()
        self._accumulate_rewards()

    def _advance_button(self):
        """Wyznacz pozycję buttona w kolejnym rozdaniu, gdy zostało co najmniej dwóch graczy."""
        # Po eliminacji indeksy RLCard przesuwają się. Najpierw wybieramy
        # gracza według starej kolejności, a dopiero potem ustalamy nowy indeks.
        seats = self.active_agents
        remaining = [a for a in seats if not self.terminations[a]]
        start = self.dealer_idx + 1
        clockwise = seats[start:] + seats[:start]
        button = next(a for a in clockwise if a in remaining)

        # Przy wejściu do heads-up button płaci mały blind. Poprzedni BB
        # dostaje więc button, jeśli przetrwał, żeby nie płacił BB dwa razy.
        if len(seats) > 2 and len(remaining) == 2:
            previous_bb = seats[(self.dealer_idx + 2) % len(seats)]
            if previous_bb in remaining:
                button = previous_bb

        self.dealer_idx = remaining.index(button)

    def _start_new_hand(self):
        self._observation_cache.clear()
        # Aktywni agenci to tacy, którzy są w środowisku i nie mają flagi terminations
        self.active_agents = [a for a in self.agents if not self.terminations.get(a, False)]
        num_active = len(self.active_agents)
        
        if num_active <= 1:
            return

        self._prepare_rlcard_env(num_active)
        self._hand_number += 1
        _, rlcard_player_id = self.rlcard_env.reset()

        if num_active == 2:
            # RLCard 1.2.0 ustawia SB za buttonem także w heads-up. Tutaj
            # button wpłaca SB i zaczyna preflop. Nie przesuwamy dealer_id,
            # bo silnik poprawnie zaczyna kolejne ulice od rywala buttona.
            game = self.rlcard_env.game
            button = self.dealer_idx
            game.players[button].in_chips = game.small_blind
            game.players[1 - button].in_chips = game.big_blind

            # PettingZoo, gra i runda RLCard muszą wskazywać tego samego gracza.
            # Poniższa wspólna pętla przeliczy stacki i round.raised na podstawie
            # poprawionych blindów, uwzględniając dostępne żetony każdego gracza.
            rlcard_player_id = button
            game.game_pointer = button
            game.round.game_pointer = button

        if self.debug:
            print("\nNEW HAND")
        
        # Odejmujemy wpłacone w resecie blindy od turniejowego salda aktywnych graczy
        for i, player in enumerate(self.rlcard_env.game.players):
            agent_name = self.active_agents[i]
            actual_chips = self.tournament_chips[agent_name]
            
            # Weryfikacja, czy gracz ma wystarczająco żetonów na blinda
            if actual_chips <= player.in_chips:
                player.in_chips = actual_chips
                player.remained_chips = 0
                player.status = PlayerStatus.ALLIN
            else:
                player.remained_chips = actual_chips - player.in_chips
                
            # Aktualizacja tablicy stawek w rundzie (w przypadku obciętego blinda)
            self.rlcard_env.game.round.raised[i] = player.in_chips
            if self.debug:
                print(f"{agent_name} żetony: {player.remained_chips}, na kupce: {player.in_chips}")

        # Krótki BB ustala nominalne minimum preflop. W puli i stackach
        # nadal księgujemy wyłącznie żetony faktycznie wniesione.
        game = self.rlcard_env.game
        bb = (self.dealer_idx + (1 if num_active == 2 else 2)) % num_active
        self._short_big_blind = bb if game.players[bb].in_chips < game.big_blind else None
        if self._short_big_blind is not None:
            game.round.raised[bb] = game.big_blind
        game.dealer.pot = sum(player.in_chips for player in game.players)

        # RLCard przechowuje żądaną wysokość calla, nawet gdy krótki stack nie
        # był w stanie wpłacić całej kwoty. Własna baza ulicy pozwala wyliczać
        # rzeczywiście pobrane żetony z player.in_chips.
        self.tracked_street = self.rlcard_env.game.stage.value
        self._reset_raise_rights()
        self.street_start_contributions = [0.0] * num_active

        # Historia akcji dotyczy wyłącznie bieżącego rozdania. Używa stałych
        # nazw wszystkich czterech miejsc, również gdy ktoś już zbankrutował.
        self.action_history = ActionHistory(self.possible_agents)
        self.opponent_stats.start_hand(self.active_agents)

        # Wskazujemy pierwszego gracza w nowym rozdaniu używając nazwy zmapowanej z RLCard
        self.agent_selection = self.active_agents[rlcard_player_id]
        self._select_actionable_player()
        if self.rlcard_env.is_over():
            self._finish_hand()

    def _select_actionable_player(self):
        """Pomiń all-iny bez wykonywania za nie fikcyjnego checka lub folda."""
        game = self.rlcard_env.game
        alive = [i for i, player in enumerate(game.players) if player.status == PlayerStatus.ALIVE]
        # All-in z blinda również musi być uwzględniony przez licznik rundy.
        game.round.not_playing_num = len(game.players) - len(alive)
        if game.is_over():
            return
        # Bez rywala do dalszej licytacji wystarczy pokryć faktyczny blind.
        if len(alive) == 1 and game.stage == Stage.PREFLOP and self._short_big_blind is not None:
            game.round.raised = [player.in_chips for player in game.players]
        if not alive or (
            len(alive) == 1
            and game.round.raised[alive[0]] >= max(game.round.raised)
        ):
            # Nikt nie może już licytować. Dokończenie boardu prowadzi
            # bezpośrednio do zwykłego rozliczenia RLCard, razem z pulami bocznymi.
            while len(game.public_cards) < 5:
                game.public_cards.append(game.dealer.deal_card())
            game.stage = Stage.RIVER
            game.round_counter = 4
            return
        for offset in range(len(game.players)):
            index = (game.game_pointer + offset) % len(game.players)
            if index in alive:
                game.game_pointer = index
                game.round.game_pointer = index
                self.agent_selection = self.active_agents[index]
                return

    def _prepare_rlcard_env(self, num_active: int) -> None:
        """Przygotuj silnik rozdania bez konstruowania go przy każdej ręce.

        `game.configure()` bezpiecznie zmienia button przed `reset()`, ponieważ
        ten reset odtwarza graczy, talię i rundę licytacji. Liczba graczy jest
        częścią kształtu środowiska RLCard, więc po eliminacji tworzymy nową
        instancję. Dla jawnego seedu nowa pula graczy dostaje seed zależny od
        numeru ręki, dzięki czemu cały turniej pozostaje odtwarzalny.
        """
        needs_new_environment = (
            self.rlcard_env is None
            or self._rlcard_player_count != num_active
        )
        game_config = {
            "game_num_players": num_active,
            "chips_for_each": self.starting_chips,
            "dealer_id": self.dealer_idx,
        }

        hand_seed = None
        if self._tournament_seed is not None:
            hand_seed = derive_seed("hand", self._tournament_seed, self._hand_number)

        if needs_new_environment:
            self.rlcard_env = rlcard.make("no-limit-holdem", config={**game_config, "seed": hand_seed})
            self._rlcard_player_count = num_active
            return

        self.rlcard_env.game.configure(game_config)
        if hand_seed is not None:
            self.rlcard_env.seed(hand_seed)

    def _reset_raise_rights(self):
        """Na każdej ulicy minimalne otwarcie wynosi jeden duży blind."""
        game = self.rlcard_env.game
        self._min_raise = game.big_blind
        self._bet_at_last_action = {}

    def _raise_action_allowed(self, action):
        game = self.rlcard_env.game
        player_id = game.game_pointer
        if not any(
            index != player_id and player.status == PlayerStatus.ALIVE
            for index, player in enumerate(game.players)
        ):
            return False
        current_bet = max(game.round.raised)
        last_bet = self._bet_at_last_action.get(player_id)
        if last_bet is not None and current_bet - last_bet < self._min_raise:
            return False

        if action == schema.ACTION_ALL_IN:
            # RLCard sprawdza osobno, czy all-in jest dostępny. Krótki all-in
            # może podnieść stawkę o mniej niż pełne przebicie.
            return True

        # RLCard pobiera pół puli lub pulę jako całą wpłatę, łącznie
        # z kwotą do sprawdzenia. Minimum dotyczy samego wzrostu stawki.
        payment = game.dealer.pot
        if action == schema.ACTION_RAISE_HALF_POT:
            payment = int(payment / 2)
        return game.round.raised[player_id] + payment - current_bet >= self._min_raise

    def _street_contributions(self):
        """Zwróć faktyczne, a nie żądane przez RLCard, wpłaty na ulicy."""
        current_street = self.rlcard_env.game.stage.value
        players = self.rlcard_env.game.players

        if current_street != self.tracked_street:
            self.tracked_street = current_street
            self.street_start_contributions = [
                float(player.in_chips) for player in players
            ]

        return [
            float(player.in_chips) - self.street_start_contributions[index]
            for index, player in enumerate(players)
        ]

    def _street_bet(self, contributions):
        game = self.rlcard_env.game
        highest = max(contributions)
        if game.stage == Stage.PREFLOP and self._short_big_blind is not None:
            highest = max(highest, game.round.raised[self._short_big_blind])
        return highest

    def observe(self, agent):
        cached = self._observation_cache.get(agent)
        if cached is not None:
            return cached

        # Jeśli agent zbankrutował (został wykluczony ze start_new_hand), zwracamy pustą maskę
        if self.terminations.get(agent, False) or agent not in self.active_agents:
            result = {
                "observation": np.zeros(self.observation_size, dtype=np.float32),
                "action_mask": np.zeros(config.ACTION_SPACE, dtype=np.int8)
            }
            self._observation_cache[agent] = result
            return result

        # RLCard numeruje wyłącznie graczy obecnych w aktualnym rozdaniu.
        # Zamieniamy ten indeks z powrotem na stałe nazwy player_0...player_3.
        rlcard_idx = self.active_agents.index(agent)
        state = self.rlcard_env.get_state(rlcard_idx)
        raw_obs = state["raw_obs"]
        
        action_mask = np.zeros(config.ACTION_SPACE, dtype=np.int8)
        for action_id in state['legal_actions']:
            if action_id not in RAISE_ACTIONS or self._raise_action_allowed(action_id):
                action_mask[action_id] = 1

        # Zaczynamy od czterech stałych miejsc. Zbankrutowani gracze pozostają
        # widoczni jako nieaktywni, dzięki czemu znaczenie indeksów się nie zmienia.
        player_states = {
            player_name: PlayerSnapshot(
                stack=0,
                street_contribution=0,
                hand_contribution=0,
                active=False,
            )
            for player_name in self.possible_agents
        }

        street_contributions = self._street_contributions()
        for index, player_name in enumerate(self.active_agents):
            player = self.rlcard_env.game.players[index]
            player_states[player_name] = PlayerSnapshot(
                stack=float(player.remained_chips),
                street_contribution=street_contributions[index],
                hand_contribution=float(player.in_chips),
                active=True,
                folded=player.status == PlayerStatus.FOLDED,
                all_in=player.status == PlayerStatus.ALLIN,
            )

        own_player = self.rlcard_env.game.players[rlcard_idx]
        to_call = calculate_to_call(
            highest_street_contribution=self._street_bet(street_contributions),
            own_street_contribution=street_contributions[rlcard_idx],
            own_stack=own_player.remained_chips,
        )

        observation = encode_base_observation(
            observer=agent,
            seats=self.possible_agents,
            player_states=player_states,
            button=self.active_agents[self.dealer_idx],
            street=raw_obs["stage"].value,
            pot=float(raw_obs["pot"]),
            to_call=to_call,
            chip_scale=self.starting_chips * self.num_players,
            own_cards=raw_obs["hand"],
            board_cards=raw_obs["public_cards"],
            action_history=self.action_history,
            opponent_stats=self.opponent_stats,
        )
            
        result = {
            "observation": observation,
            "action_mask": action_mask
        }
        self._observation_cache[agent] = result
        return result

    def _settle_pots(self):
        """Zwróć zmianę stacków i identyfikatory zwycięzców rzeczywistych pul."""
        game = self.rlcard_env.game
        contributions = [int(player.in_chips) for player in game.players]
        live = {
            i for i, player in enumerate(game.players)
            if player.status in (PlayerStatus.ALIVE, PlayerStatus.ALLIN)
        }
        payouts = [0] * len(contributions)
        if len(live) == 1:
            winner, = live
            payouts[winner] = sum(contributions)
            return [paid - bet for paid, bet in zip(payouts, contributions)], ()

        # Każdy próg wkładu tworzy warstwę. Wpłaty spasowanych zasilają
        # pulę, a o jej wygraną grają tylko uczestnicy z pokrytym progiem.
        pots = {}
        previous = 0
        for level in sorted(set(contributions) - {0}):
            contributors = [i for i, amount in enumerate(contributions) if amount >= level]
            amount = (level - previous) * len(contributors)
            previous = level
            if len(contributors) == 1:
                payouts[contributors[0]] += amount  # Zwrot bez zaliczania wygranej.
                continue
            eligible = tuple(i for i in contributors if i in live)
            # Sama wpłata spasowanego gracza nie dzieli puli na osobne remisy.
            pots[eligible] = pots.get(eligible, 0) + amount

        hands = {
            i: [card.get_index() for card in game.players[i].hand + game.public_cards]
            for i in live
        }
        winners = set()
        for eligible, amount in pots.items():
            if len(eligible) == 1:
                tied = list(eligible)
            else:
                flags = compare_hands([hands[i] for i in eligible])
                tied = [i for i, won in zip(eligible, flags) if won]
            # Przy remisie resztę rozdajemy od pierwszego zwycięzcy za buttonem.
            first = (game.dealer_id + 1) % len(contributions)
            tied.sort(key=lambda i: (i - first) % len(contributions))
            share, odd_chips = divmod(amount, len(tied))
            for position, i in enumerate(tied):
                payouts[i] += share + (position < odd_chips)
            winners.update(tied)

        return (
            [paid - bet for paid, bet in zip(payouts, contributions)],
            tuple(sorted(winners)),
        )

    def _get_showdown_result(self, pot_winners):
        """Zwróć uczestników showdownu i zwycięzców co najmniej jednej puli."""
        game = self.rlcard_env.game
        contenders = tuple(
            self.active_agents[i]
            for i, player in enumerate(game.players)
            if player.status in (PlayerStatus.ALIVE, PlayerStatus.ALLIN)
        )
        if len(contenders) < 2 or len(game.public_cards) != 5:
            return (), ()
        return contenders, tuple(self.active_agents[i] for i in pot_winners)

    def _assign_finishing_position(self, agent: str, position: float) -> None:
        """Zapisuje ostateczne miejsce gracza i przyznaje opcjonalną nagrodę."""
        if agent in self.finishing_positions:
            raise RuntimeError(f"Gracz {agent} ma już przypisane miejsce końcowe.")

        self.finishing_positions[agent] = position

        if config.REWARD_MODE == "chip_placement":
            self.rewards[agent] += placement_reward(position, self.num_players, config.PLACEMENT_REWARD_WEIGHT)

    def step(self, action):
        if self.terminations.get(self.agent_selection, False) or self.truncations.get(self.agent_selection, False):
            if self.debug:
                print(f'{self.agent_selection} is dead and will be removed')
            self._observation_cache.clear()
            self._was_dead_step(action)
            return

        # Odrzuć propozycję przed zmianą nagród, historii i stanu silnika.
        # Cichy fold zafałszowałby zarówno raport, jak i doświadczenie ucznia.
        mask = self.observe(self.agent_selection)["action_mask"]
        action = validate_action(action, mask, f"Turniej {self.tournament_id}, {self.agent_selection}")

        # RLCard ma własną podmianę nielegalnego ruchu. Sprawdź również
        # stan silnika, gdyby zwrócona wcześniej maska została zmodyfikowana.
        legal = self.rlcard_env.game.get_legal_actions()
        if self.rlcard_env.actions(action) not in legal:
            raise IllegalActionError(
                f"Turniej {self.tournament_id}, {self.agent_selection}: akcja {action}, "
                f"maska {mask.tolist()}, dozwolone przez RLCard: {[a.value for a in legal]}"
            )

        if action in RAISE_ACTIONS and not self._raise_action_allowed(action):
            raise IllegalActionError(
                f"Turniej {self.tournament_id}, {self.agent_selection}: akcja {action}, "
                "podbicie niedozwolone w bieżącym stanie licytacji."
            )

        # Od tego miejsca akcja zmienia publiczny stan. Żadna obserwacja
        # obliczona przed ruchem nie może zostać użyta przy następnej decyzji.
        self._observation_cache.clear()

        # last() zwraca nagrodę od poprzedniego ruchu tego gracza.
        # Zerujemy jego saldo dopiero po przyjęciu legalnej akcji.
        self._cumulative_rewards[self.agent_selection] = 0.0
        self._clear_rewards()
        if self.debug:
            print(f"{self.agent_selection} wykona akcje: {action_mapping[action]}")

        # Tłumaczymy wybór agenta AEC na ruch na planszy RLCard
        rlcard_idx = self.active_agents.index(self.agent_selection)

        # Kontekst zapisujemy przed wykonaniem ruchu. Po rlcard_env.step()
        # biblioteka może już przejść na następną ulicę i wyzerować wkłady.
        player = self.rlcard_env.game.players[rlcard_idx]
        street = self.rlcard_env.game.stage.value
        street_contributions = self._street_contributions()
        highest_contribution = self._street_bet(street_contributions)
        to_call = calculate_to_call(
            highest_street_contribution=highest_contribution,
            own_street_contribution=street_contributions[rlcard_idx],
            own_stack=player.remained_chips,
        )
        all_in_increases_bet = (
            action == 4
            and street_contributions[rlcard_idx] + player.remained_chips
            > highest_contribution
        )

        # Blind nie jest raisem. Fold-to-raise otrzymuje okazję dopiero wtedy,
        # gdy na tej ulicy zapisano prawdziwą agresywną akcję.
        facing_raise = (
            to_call > 0
            and self.action_history.raise_counts[street] > 0
        )
        # Statystyki opisują tylko przyjęte ruchy. Kontekst powyżej pochodzi
        # sprzed kroku, nawet jeśli RLCard właśnie zamknął ulicę lub rozdanie.
        before_payment = player.in_chips
        self.rlcard_env.step(action)
        if self.rlcard_env.game.stage.value != street:
            self._reset_raise_rights()
        else:
            contribution = street_contributions[rlcard_idx] + (player.in_chips - before_payment)
            raise_size = contribution - highest_contribution
            if raise_size >= self._min_raise:
                self._min_raise = raise_size
            # Krótkie all-iny nie zmieniają minimum. Różnicę między bieżącą
            # stawką i stawką po ostatnim ruchu liczymy osobno dla każdego gracza.
            self._bet_at_last_action[rlcard_idx] = max(highest_contribution, contribution)
        self.action_history.record(
            self.agent_selection,
            action,
            street,
            to_call=to_call,
            all_in_increases_bet=all_in_increases_bet,
        )
        self.opponent_stats.record_action(
            self.agent_selection,
            action,
            street,
            to_call=to_call,
            facing_raise=facing_raise,
            all_in_increases_bet=all_in_increases_bet,
        )

        # Wybór kolejnego ruchu dotyczy tylko graczy mających żetony.
        # Statystyki powyżej odnoszą się jeszcze do wykonawcy bieżącej akcji.
        self._select_actionable_player()
        if self.rlcard_env.is_over():
            self._finish_hand()
            # Rozdania rozliczone od razu po blindach mogą się zagnieżdżać.
            # Kolejkę eliminacji ustaw raz, po znalezieniu następnego ruchu.
            self._deads_step_first()

        self._accumulate_rewards()

    def _finish_hand(self):
        """Rozlicz rozdanie, także zakończone samymi obowiązkowymi blindami."""
        # Zatwierdzamy statystyki dopiero po zakończeniu rozdania. Dzięki
        # temu niedokończone VPIP/PFR nie trafiają do bieżącej obserwacji.
        payoffs, pot_winners = self._settle_pots()
        showdown_players, winners = self._get_showdown_result(pot_winners)
        self.opponent_stats.finish_hand(
            showdown_players=showdown_players,
            winners=winners,
        )

        self.completed_hands += 1
        for index, payoff in enumerate(payoffs):
            if payoff > 0:
                self.hand_wins[self.active_agents[index]] += 1
        if self.debug:
            print(f"Wynik rozdania (dla aktywnych): {payoffs}")

        # nagrody po każdym rozdaniu
        for i, payoff in enumerate(payoffs):
            agent_name = self.active_agents[i]
            self.tournament_chips[agent_name] += payoff
            self.rewards[agent_name] += float(payoff) / self.starting_chips # znormalizowana nagroda

        # Weryfikacja bankructw po rozliczeniu żetonów
        active_before = len(self.active_agents)
        active_count = 0
        newly_eliminated = []
        for agent in self.active_agents:
            if self.tournament_chips[agent] <= 0:
                self.terminations[agent] = True
                newly_eliminated.append(agent)
            else:
                active_count += 1

        if newly_eliminated:
            # Gracze wyeliminowani jednocześnie otrzymują średnią zajmowanych miejsc.
            tied_position = (active_count + 1 + active_before) / 2

            for agent in newly_eliminated:
                self._assign_finishing_position(agent, tied_position)

        if active_count <= 1:
            winner = max(self.tournament_chips, key=self.tournament_chips.get)
            self._assign_finishing_position(winner, 1.0)

            for agent in self.agents:
                self.terminations[agent] = True

        else:
            self._advance_button()
            self._start_new_hand()


# === SKRYPT TESTOWY ===
# if __name__ == "__main__":
#     debug = False
#     env = TexasHoldemTournament(num_players=4, starting_chips=200, debug=debug)
#     env.reset()

#     if debug:
#         print("=== START TURNIEJU ===")

#     for agent in env.agent_iter():
#         if debug:
#             print(f"Tura {agent}")
#         observation, reward, termination, truncation, info = env.last()

#         if termination or truncation:
#             action = None
#         else:
#             action_mask = observation["action_mask"]
#             legal_actions = [i for i, valid in enumerate(action_mask) if valid == 1]
#             action = random.choice(legal_actions)

#         env.step(action)

#     if debug:
#         print("\n=== KONIEC TURNIEJU ===")
#         print("Końcowe salda graczy:")
#         for agent, chips in env.tournament_chips.items():
#             print(f"{agent}: {chips} żetonów")
