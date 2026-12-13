import torch
from evaluation.evaluator import BasePokerEvaluator
from models import MaskedActor
from tianshou.algorithm.modelfree.discrete_sac import DiscreteSACPolicy
from paths import SAC_CHECKPOINT_DIR
import config
from pathlib import Path
from checkpoints import load_policy_state

class SACEvaluator(BasePokerEvaluator):
    algorithm_name = "sac"

    def load_policy(self, path: Path | None = None):
        if path is None:
            path = self.model_path

        actor = MaskedActor(state_shape=config.OBSERVATION_SIZE, action_shape=config.ACTION_SPACE).to(self.device)

        policy = DiscreteSACPolicy(
            actor=actor,
            action_space=self.env.action_space("player_0"),
            observation_space=self.env.observation_space("player_0"),
            deterministic_eval=(config.TRAINING_PHASE == 1), # Podczas ewaluacji wybieramy też z rozkładu bo inaczej by nie blefował (w pierwszej fazie niech tego nie robi)
        )
        
        try:
            policy_state = load_policy_state(path, self.device)
            policy.load_state_dict(policy_state, strict=True)
            policy.eval()

            print(f"Załadowano model {self.algorithm_name.upper()}: {path}")
            return policy

        except FileNotFoundError:
            print(f"BŁĄD: Nie znaleziono pliku {path}.")
            return None

        except (RuntimeError, ValueError) as error:
            print(f"BŁĄD: Nie udało się załadować modelu {self.algorithm_name.upper()} z {path}: {error}")
            return None

if __name__ == "__main__":
    sac_eval = SACEvaluator(
        num_tournaments=config.FINAL_EVAL_TOURNAMENTS_PER_SUITE,
        model_path=SAC_CHECKPOINT_DIR / "best.pth",
    )
    sac_eval.evaluate()