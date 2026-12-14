"""Wspólna obsługa checkpointów polityk i pełnych stanów treningowych."""

from collections.abc import Mapping
from pathlib import Path

import torch

import config


def extract_policy_state(checkpoint: Mapping) -> dict:
    """Wyodrębnia stan polityki z obu obsługiwanych formatów checkpointu."""

    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint musi zawierać słownik wag lub pełny stan treningowy.")

    if "algorithm_state" not in checkpoint:
        return dict(checkpoint)

    if checkpoint.get("observation_size", config.OBSERVATION_SIZE) != config.OBSERVATION_SIZE:
        raise ValueError("Checkpoint ma niezgodny rozmiar obserwacji.")

    if checkpoint.get("action_space", config.ACTION_SPACE) != config.ACTION_SPACE:
        raise ValueError("Checkpoint ma niezgodny rozmiar przestrzeni akcji.")

    algorithm_state = checkpoint["algorithm_state"]

    if not isinstance(algorithm_state, Mapping):
        raise ValueError("Niepoprawny format algorithm_state.")

    policy_state = {
        key.removeprefix("policy."): value
        for key, value in algorithm_state.items()
        if key.startswith("policy.")
    }

    if not policy_state:
        raise ValueError("Pełny checkpoint nie zawiera wag polityki z prefiksem 'policy.'.")

    return policy_state


def load_policy_state(path: str | Path, device: str | torch.device = "cpu") -> dict:
    """Wczytuje checkpoint z dysku i zwraca stan polityki."""

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy_state = extract_policy_state(checkpoint)

    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in policy_state.items()}