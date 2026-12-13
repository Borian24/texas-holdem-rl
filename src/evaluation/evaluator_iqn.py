import torch
from evaluation.evaluator import BasePokerEvaluator
from models import PokerFeatureExtractor
from paths import IQN_CHECKPOINT_DIR
from tianshou.algorithm.modelfree.iqn import IQNPolicy
from tianshou.utils.net.discrete import ImplicitQuantileNetwork
import config
from pathlib import Path
from checkpoints import load_policy_state

class IQNEvaluator(BasePokerEvaluator):
    algorithm_name = "iqn"

    def load_policy(self, path: Path | None = None):
        if path is None:
            path = self.model_path

        feature_net = PokerFeatureExtractor(state_shape=config.OBSERVATION_SIZE).to(self.device)
        net = ImplicitQuantileNetwork(
            preprocess_net=feature_net,
            action_shape=config.ACTION_SPACE,
            num_cosines=config.IQN_NUM_COSINES,
        ).to(self.device)

        policy = IQNPolicy(
            model=net,
            action_space=self.env.action_space("player_0"),
            sample_size=config.IQN_SAMPLE_SIZE,
            online_sample_size=config.IQN_ONLINE_SAMPLE_SIZE,
            target_sample_size=config.IQN_TARGET_SAMPLE_SIZE,
            eps_training=0.0,
            eps_inference=0.0 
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
    iqn_eval = IQNEvaluator(
        num_tournaments=config.FINAL_EVAL_TOURNAMENTS_PER_SUITE,
        model_path=IQN_CHECKPOINT_DIR / "best.pth",
    )
    iqn_eval.evaluate()