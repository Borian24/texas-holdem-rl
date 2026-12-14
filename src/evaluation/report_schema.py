"""Wspólne reguły eksportu metryk, w tym brakujących pomiarów."""

ACTION_RATES = ("fold", "check", "call", "raise_half", "raise_pot", "all_in")
NESTED_FIELDS = {"action_rates", "actions_by_street", "actions_by_hand_category"}


def evaluation_row(metrics: dict, *, detailed: bool = False) -> dict:
    """Zachowaj None jako brak pomiaru, a jawne zera jako wyniki lub liczniki."""
    row = {key: value for key, value in metrics.items() if key not in NESTED_FIELDS}
    rates = metrics.get("action_rates") or {}
    for action in ACTION_RATES:
        row[f"{action}_rate"] = rates.get(action)
    if detailed:
        # Eksport historyczny zachowuje dotychczasowe nazwy dodatkowych kolumn.
        for action, rate in rates.items():
            row[f"action_rate_{action}"] = rate
        for field, prefix in (
            ("actions_by_street", "street"),
            ("actions_by_hand_category", "hand"),
        ):
            for group, actions in (metrics.get(field) or {}).items():
                for action, count in (actions or {}).items():
                    row[f"{prefix}_{group}_{action}"] = count
    # Brak klucza licznika w starszym raporcie nie potwierdza braku zdarzeń.
    # Dlatego tylko jawne 0 jest eksportowane jako zero.
    return row
