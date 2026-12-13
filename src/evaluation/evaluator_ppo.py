import torch
from evaluation.evaluator import BasePokerEvaluator
from models import MaskedActor, Critic
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from paths import PPO_CHECKPOINT_DIR
from tianshou.algorithm.optim import AdamOptimizerFactory
from torch.distributions import Categorical
from tianshou.algorithm.modelfree.ppo import PPO
import config
from pathlib import Path
from checkpoints import load_policy_state

class PPOEvaluator(BasePokerEvaluator):
    algorithm_name = "ppo"

    def load_policy(self, path: Path | None = None):
        if path is None:
            path = self.model_path

        actor = MaskedActor(state_shape=config.OBSERVATION_SIZE, action_shape=config.ACTION_SPACE).to(self.device)

        def dist_fn(logits):
            return Categorical(logits=logits)

        policy = ProbabilisticActorPolicy(
            actor=actor,
            dist_fn=dist_fn,
            action_space=self.env.action_space("player_0"),
            observation_space=self.env.observation_space("player_0"),
            action_scaling=False,
            # Podczas ewaluacji wybieramy próbkę z
            # rozkładu PPO, BO INACZEJ NIE BLEFUJE. SZKODA, ŻE DOPIERO PO 20 GODZINACH TRENINGU TO ZNALAZLEM. GG
            # tylko w pierwszej fazie nie musi blefować
            deterministic_eval=(config.TRAINING_PHASE == 1),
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
    ppo_eval = PPOEvaluator(
        num_tournaments=config.FINAL_EVAL_TOURNAMENTS_PER_SUITE,
        model_path=PPO_CHECKPOINT_DIR / "phase2_selfplay_seed_11001" / "final.pth",
    )
    ppo_eval.evaluate()
