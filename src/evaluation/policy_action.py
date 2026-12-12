import numpy as np
import torch
from tianshou.data import Batch


def select_policy_action(policy, observation: np.ndarray, mask: np.ndarray) -> int:
    mask = np.asarray(mask, dtype=bool)
    batch = Batch(obs=Batch(obs=observation[None, :], mask=mask[None, :]), info={})

    with torch.inference_mode():
        action = int(policy(batch).act[0].item())

    if not 0 <= action < len(mask) or not mask[action]:
        raise RuntimeError(f"{type(policy).__name__} wybrała akcję {action} przy masce {mask.tolist()}.")

    return action