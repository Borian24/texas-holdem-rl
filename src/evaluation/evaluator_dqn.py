import torch
from evaluation.evaluator import BasePokerEvaluator
from models import MaskedActor
from paths import DQN_CHECKPOINT_DIR
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
import config
from pathlib import Path
from checkpoints import load_policy_state

class DQNEvaluator(BasePokerEvaluator):
    algorithm_name = "dqn"

    def load_policy(self, path: Path | None = None):
        if path is None:
            path = self.model_path

        net = MaskedActor(state_shape=config.OBSERVATION_SIZE, action_shape=config.ACTION_SPACE).to(self.device)

        policy = DiscreteQLearningPolicy(
            model=net,
            action_space=self.env.action_space("player_0"),
            observation_space=self.env.observation_space("player_0")["observation"],
            eps_inference=0.0,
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
    dqn_eval = DQNEvaluator(
        num_tournaments=config.FINAL_EVAL_TOURNAMENTS_PER_SUITE,
        model_path=DQN_CHECKPOINT_DIR / "best.pth",
    )
    dqn_eval.evaluate()
