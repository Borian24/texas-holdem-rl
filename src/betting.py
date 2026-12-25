"""Dwie dyskretne wielkości podbić dla rundy no-limit RLCard."""

from rlcard.games.limitholdem import PlayerStatus
from rlcard.games.nolimitholdem.round import Action, NolimitholdemRound


class PokerBettingRound(NolimitholdemRound):
    """Rozszerza rundę RLCard o legalne podbicia liczone ponad call."""

    def start_new_round(self, game_pointer, raised=None):
        super().start_new_round(game_pointer, raised)
        self.min_raise = self.init_raise_amount

    def raise_payment(self, action):
        """Łączna wpłata: call + co najmniej minimalny wzrost stawki."""
        to_call = max(self.raised) - self.raised[self.game_pointer]
        # Pula sprzed akcji, z blindami i wpłatami poprzednich ulic.
        increment = int(self.dealer.pot)
        if action == Action.RAISE_HALF_POT:
            increment //= 2
        return to_call + max(self.min_raise, increment)

    def get_nolimit_legal_actions(self, players):
        player = players[self.game_pointer]
        to_call = max(self.raised) - self.raised[self.game_pointer]
        legal = [Action.FOLD, Action.CHECK_CALL]
        # Jeżeli wpłata wyczerpuje stack, ten ruch ma już własny identyfikator
        # ALL_IN. Krótki stack może wykonać all-in poniżej pełnego minimum.
        for action in (Action.RAISE_HALF_POT, Action.RAISE_POT):
            if self.raise_payment(action) < player.remained_chips:
                legal.append(action)
        if to_call < player.remained_chips:
            legal.append(Action.ALL_IN)
        return legal

    def proceed_round(self, players, action):
        if action not in (Action.RAISE_HALF_POT, Action.RAISE_POT):
            return super().proceed_round(players, action)

        # RLCard standardowo pobiera pulę lub pół puli wraz z callem.
        # Własna wpłata wykorzystuje tę samą funkcję co maska, dzięki czemu
        # kwota legalna dla modelu jest dokładnie kwotą pobraną z jego stacka.
        player = players[self.game_pointer]
        payment = self.raise_payment(action)
        if payment >= player.remained_chips:
            raise ValueError("Podbicie wymaga użycia akcji all-in.")
        self.raised[self.game_pointer] += payment
        player.bet(chips=payment)
        self.not_raise_num = 1

        # Gracz zachowuje żetony. Licznik graczy all-in się nie zmienia.
        # Pomijanie graczy all-in i zamykanie ulic nadal obsługuje środowisko.
        self.game_pointer = (self.game_pointer + 1) % self.num_players
        while players[self.game_pointer].status == PlayerStatus.FOLDED:
            self.game_pointer = (self.game_pointer + 1) % self.num_players
        return self.game_pointer
