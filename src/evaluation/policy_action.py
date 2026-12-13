import numpy as np
import torch
from tianshou.data import Batch
import config

SUPPORTED_INFERENCE_MODES = {
    "ppo": {"deterministic", "stochastic"},
    "sac": {"deterministic", "stochastic"},
    "dqn": {"greedy"},
    "iqn": {"greedy"},
}


def resolve_inference_mode(algorithm: str, inference_mode: str | None = None) -> str:
    """Ustala i sprawdza tryb wyboru akcji dla danego algorytmu."""

    if algorithm not in SUPPORTED_INFERENCE_MODES:
        raise ValueError(f"Nieobsługiwany algorytm: {algorithm}")

    if inference_mode is None:
        inference_mode = config.EVAL_INFERENCE_MODES[algorithm]

    supported = SUPPORTED_INFERENCE_MODES[algorithm]

    if inference_mode not in supported:
        raise ValueError(f"Algorytm {algorithm} nie obsługuje trybu {inference_mode}. Dostępne: {sorted(supported)}")

    return inference_mode

def select_policy_action(policy, observation: np.ndarray, mask: np.ndarray) -> int:
    mask = np.asarray(mask, dtype=bool)
    batch = Batch(obs=Batch(obs=observation[None, :], mask=mask[None, :]), info={})

    with torch.inference_mode():
        action = int(policy(batch).act[0].item())

    if not 0 <= action < len(mask) or not mask[action]:
        raise RuntimeError(f"{type(policy).__name__} wybrała akcję {action} przy masce {mask.tolist()}.")

    return action