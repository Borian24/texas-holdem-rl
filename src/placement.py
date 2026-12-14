"""Punktacja za końcowe miejsce w turnieju."""

import math


def normalized_placement_score(position: float, num_players: int) -> float:
    """Znormalizowany wynik za miejsce w przedziale [0, 1]."""
    if num_players < 2:
        raise ValueError("Turniej wymaga co najmniej dwóch graczy.")

    if not math.isfinite(position) or not 1 <= position <= num_players:
        raise ValueError(f"Nieprawidłowe miejsce {position} dla {num_players} graczy.")

    return (num_players - position) / (num_players - 1)


def placement_reward(position: float, num_players: int, weight: float) -> float:
    """Symetryczna nagroda za końcowe miejsce w przedziale [-weight, weight]."""
    score = normalized_placement_score(position, num_players)
    return weight * (2.0 * score - 1.0)