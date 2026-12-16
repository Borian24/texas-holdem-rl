"""Tryby wyboru akcji zamrożonych przeciwników w self-play."""

import math

import torch

import config


HISTORICAL_MODES = {
    "dqn": {"greedy"},
    "iqn": {"greedy", "stochastic"},
    "ppo": {"deterministic", "stochastic"},
    "sac": {"deterministic", "stochastic"},
}


def historical_inference_settings(algorithm: str, *, saved=None, legacy=False) -> dict:
    if saved is not None:
        if saved["algorithm"] != algorithm:
            raise ValueError("Checkpoint zawiera ustawienia innego algorytmu rywali.")
        mode = saved["mode"]
        temperature = saved["temperature"]
        samples = saved["iqn_sample_size"]
    else:
        mode = config.HISTORICAL_INFERENCE_MODES[algorithm]
        if legacy:
            mode = "greedy" if algorithm == "dqn" else "stochastic"
        temperature = config.HISTORICAL_SAMPLING_TEMPERATURES.get(algorithm, 1.0)
        if legacy:
            temperature = 0.01 if algorithm == "iqn" else 1.0
        temperature = temperature if mode == "stochastic" else None
        samples = config.IQN_SAMPLE_SIZE if algorithm == "iqn" else None

    if mode not in HISTORICAL_MODES[algorithm]:
        raise ValueError(f"Niedozwolony tryb historycznych rywali {algorithm}: {mode!r}")
    if mode == "stochastic":
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperatura losowania musi być dodatnia i skończona.")
    elif temperature is not None:
        raise ValueError("Temperatura jest parametrem losowania akcji.")
    if algorithm == "iqn":
        if type(samples) is not int or samples < 1:
            raise ValueError("Liczba próbek kwantyli IQN musi być dodatnią liczbą całkowitą.")
    elif samples is not None:
        raise ValueError("Liczba próbek kwantyli dotyczy tylko IQN.")

    return {
        "algorithm": algorithm,
        "mode": mode,
        "temperature": temperature,
        "iqn_sample_size": samples,
    }


def select_historical_action(scores, mask, settings, generator: torch.Generator) -> int:
    """Wybierz akcję ze skończonych wyników sieci dla legalnych ruchów."""
    legal = torch.as_tensor(mask, dtype=torch.bool).nonzero(as_tuple=True)[0]
    if not legal.numel():
        raise ValueError("Historyczny rywal nie ma legalnych akcji.")
    legal_scores = scores[legal]
    if not torch.isfinite(legal_scores).all():
        raise ValueError("Historyczny rywal zwrócił niefinitywną ocenę legalnego ruchu.")
    if settings["mode"] == "stochastic":
        # Odejmij maksimum przed dzieleniem, także dla bardzo małej temperatury.
        centered = legal_scores.to(torch.float64) - legal_scores.max()
        probs = (centered / settings["temperature"]).softmax(dim=0)
        index = torch.multinomial(probs, 1, generator=generator).item()
    else:
        index = legal_scores.argmax().item()
    return int(legal[index].item())
