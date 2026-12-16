import argparse
import os
import re
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from pathlib import Path

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torch.distributions import Categorical
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.trainer import OnPolicyTrainer, OnPolicyTrainerParams
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils import TensorboardLogger

import config
from training.learner_environment import make_learner_env
from evaluation.evaluator_ppo import PPOEvaluator
from models import MaskedActor, Critic
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from paths import PPO_CHECKPOINT_DIR, tensorboard_run_dir
from seeding import derive_seed

from training.base_trainer import (
    BasePokerTrainer,
    single_training_process,
    configure_cpu_runtime,
    ensure_finite_model,
)

RUN_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")

def extract_actor_weights(policy_state_dict: dict) -> dict:
    """Wyciąga same wagi Actora z polityki PPO i przenosi je na CPU dla workerów.
    
        Polityka PPO zawiera wagi sieci Actora 
        i Critica. Przeciwnicy w środowisku
        potrzebują tylko Actora.
        Wagi w polityce PPO mają prefiks 'actor.' 
        (np. 'actor.decision_head.0.weight').
        Funkcja usuwa 'actor.', aby 
        `load_state_dict` zadziałało poprawnie.
    """
    return {
        k.replace("actor.", ""): v.cpu() 
        for k, v in policy_state_dict.items() 
        if k.startswith("actor.")
    }

class PPOPokerTrainer(BasePokerTrainer):
    def __init__(
        self,
        *args,
        resume_path: Path | None = None,
        start_step: int | None = None,
        run_name: str = "ppo",
        base_model_path: Path | None = None,
        **kwargs,
    ):
        super().__init__(*args, baseline_model_path=base_model_path, **kwargs)
        self.resume_path = resume_path
        self.requested_start_step = start_step
        self.starting_step = 0
        self.run_name = run_name
        self.base_model_path = base_model_path

    def setup_and_train(self):
        transfer_step = None
        # Konfiguracja Ucznia
        actor_learner = MaskedActor(state_shape=self.observation_size, action_shape=config.ACTION_SPACE).to(self.device)
        critic_learner = Critic(state_shape=self.observation_size).to(self.device)

        def dist_fn(logits):
            return Categorical(logits=logits)

        policy_learner = ProbabilisticActorPolicy(
            actor=actor_learner,
            dist_fn=dist_fn,
            action_space=self.env.action_space,
            observation_space=self.env.observation_space,
            action_scaling=False,
            deterministic_eval=(config.EVAL_INFERENCE_MODES["ppo"] == "deterministic"),
        )

        ppo_learner = PPO(
            policy=policy_learner,
            critic=critic_learner,
            optim=AdamOptimizerFactory(lr=config.PPO_LEARNING_RATE),
            gamma=config.PPO_GAMMA,
            gae_lambda=config.PPO_GAE_LAMBDA,
            vf_coef=config.PPO_VF_COEF,
            ent_coef=config.PPO_ENT_COEF,
            eps_clip=config.PPO_EPS_CLIP,
            advantage_normalization=True
        )

        # --- Ładowanie modelu bazowego dla Fazy 2 ---
        if self.training_phase == 2:
            if not self.base_model_path and not self.resume_path:
                raise ValueError("Faza 2 wymaga podania --base-model (np. step_008110080.pth z Fazy 1).")
            
            if self.base_model_path and not self.resume_path:
                print(f"Ładowanie modelu bazowego z {self.base_model_path}...")
                base_state = torch.load(self.base_model_path, map_location=self.device, weights_only=True)
                transfer_step = base_state.get("completed_env_steps")

                if "algorithm_state" in base_state:
                    algo_state = base_state["algorithm_state"].copy()
                    algo_state["_optimizers"] = ppo_learner.state_dict()["_optimizers"]
                    ppo_learner.load_state_dict(algo_state, strict=True)
                else:
                    ppo_learner.policy.load_state_dict(base_state, strict=True)



                # TODO: TYLKO DO WERYFIKACJI
                if "algorithm_state" in base_state:
                    expected = {k: v for k, v in base_state["algorithm_state"].items() if k != "_optimizers"}
                    actual = {k: v for k, v in ppo_learner.state_dict().items() if k != "_optimizers"}
                else:
                    expected = base_state
                    actual = ppo_learner.policy.state_dict()

                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                print("Wagi ucznia są identyczne z wagami modelu bazowego.")



                # Rozsyłamy wagi do środowisk (Latest Self i pierwszy Historical Self)
                actor_weights = extract_actor_weights(policy_learner.state_dict())
                self.train_envs.set_env_attr("new_historical_model_weights", actor_weights)
                self.test_envs.set_env_attr("new_historical_model_weights", actor_weights)
                print("Rozesłano model bazowy do przeciwników w środowiskach.")

        resume_payload = None
        if self.resume_path is not None:
            resume_payload = torch.load(
                self.resume_path,
                map_location=self.device,
                weights_only=True,
            )
            if "algorithm_state" not in resume_payload:
                if self.requested_start_step is None:
                    raise ValueError(
                        "Przy wznowieniu ze starego pliku wag podaj --start-step."
                    )
                policy_learner.load_state_dict(resume_payload)

        if resume_payload is not None:
            if "algorithm_state" in resume_payload:
                self._validate_experiment_config(resume_payload)
                if resume_payload.get("step_unit") != "learner_decisions":
                    raise ValueError(
                        "Ten stan treningu pochodzi ze starego kolektora "
                        "wieloagentowego. Rozpocznij poprawiony trening od zera."
                    )
                if resume_payload["observation_size"] != config.OBSERVATION_SIZE:
                    raise ValueError("Checkpoint ma niezgodny rozmiar obserwacji.")
                if resume_payload["action_space"] != config.ACTION_SPACE:
                    raise ValueError("Checkpoint ma niezgodny rozmiar akcji.")
                
                ppo_learner.load_state_dict(resume_payload["algorithm_state"])
                self.starting_step = int(resume_payload["completed_env_steps"])
            else:
                self.starting_step = int(self.requested_start_step)

            interval = self.evaluation_interval_steps
            self.next_evaluation_step = (
                self.starting_step // interval + 1
            ) * interval
            print(
                f"Wznowiono PPO od kroku {self.starting_step:,} z "
                f"'{self.resume_path}'."
            )

        if self.training_phase not in [1, 2]:
            raise NotImplementedError(f"Nieobsługiwana faza PPO: {self.training_phase}")

        if self.training_phase == 2 and resume_payload is not None:
            if "algorithm_state" in resume_payload:
                self.restore_historical_pools(resume_payload)
            else:
                weights = extract_actor_weights(ppo_learner.policy.state_dict())
                self.train_envs.set_env_attr("new_historical_model_weights", weights)
                self.test_envs.set_env_attr("new_historical_model_weights", weights)
                print("Wznowienie z samych wag PPO: utworzono nową pulę z jednym modelem ucznia.")

        if resume_payload is not None and "algorithm_state" in resume_payload:
            self.restore_tournament_seed_states(resume_payload)
            self.restore_best_checkpoint(resume_payload)

        self.prepare_phase2_baseline(policy_learner, resume_payload)

        self.restore_decision_budget(resume_payload)
        self.record_training_session(resume_payload, transfer_step=transfer_step)

        # Kolektory
        buffer = VectorReplayBuffer(config.PPO_BUFFER_SIZE, len(self.train_envs))
        train_collector = Collector(
            ppo_learner,
            self.train_envs,
            buffer,
            exploration_noise=True,
        )

        test_collector = Collector(
            ppo_learner,
            self.test_envs,
            exploration_noise=False,
        )

        tensorboard_dir = tensorboard_run_dir("ppo", self.run_name)
        writer = SummaryWriter(log_dir=tensorboard_dir)
        self.tensorboard_writer = writer
        logger = TensorboardLogger(
            writer,
            training_interval=1,
            update_interval=1,
        )

        historical_interval = config.PPO_FULL_STATE_INTERVAL_DECISIONS
        next_historical_step = (self.starting_step // historical_interval + 1) * historical_interval

        checkpoint_interval = config.PPO_FULL_STATE_INTERVAL_DECISIONS
        next_checkpoint_step = (self.starting_step // checkpoint_interval + 1) * checkpoint_interval

        def train_fn(epoch, env_step):
            nonlocal next_historical_step, next_checkpoint_step
            global_step = self.starting_step + env_step
            writer.add_scalar(
                "training/replay_buffer_size",
                len(buffer),
                global_step=global_step,
            )

            ensure_finite_model(actor_learner, global_step)
            ensure_finite_model(critic_learner, global_step)

            evaluation_due = global_step >= self.next_evaluation_step

            # --- Aktualizacja przeciwników w Fazie 2 ---
            if self.training_phase == 2:
                if global_step >= next_historical_step:
                    actor_weights = extract_actor_weights(ppo_learner.policy.state_dict())
                    self.train_envs.set_env_attr("new_historical_model_weights", actor_weights)
                    self.test_envs.set_env_attr("new_historical_model_weights", actor_weights)
                    next_historical_step = (global_step // historical_interval + 1) * historical_interval

            if evaluation_due:
                self.save_training_checkpoint(
                    ppo_learner,
                    global_step,
                    self.checkpoint_dir / "training_state_latest.pth",
                    best_validation_score=self.best_validation_score,
                )

            self.run_periodic_evaluation(
                env_step=global_step,
                learner_policy=ppo_learner.policy,
            )

            if evaluation_due:
                self.save_training_checkpoint(
                    ppo_learner,
                    global_step,
                    self.checkpoint_dir / "training_state_latest.pth",
                    best_validation_score=self.best_validation_score,
                )

            if global_step >= next_checkpoint_step:
                path = self.checkpoint_dir / f"training_state_step_{global_step:09d}.pth"
                self.save_training_checkpoint(ppo_learner, global_step, path, best_validation_score=self.best_validation_score)
                next_checkpoint_step = (global_step // checkpoint_interval + 1) * checkpoint_interval

        def test_fn(epoch, env_step):
            pass

        # Trener
        trainer_params = OnPolicyTrainerParams(
            max_epochs=self.max_epochs,
            epoch_num_steps=self.steps_per_epoch,
            collection_step_num_env_steps=self.steps_per_epoch,
            update_step_num_repetitions=config.PPO_REPEAT_PER_COLLECT,
            batch_size=config.PPO_BATCH_SIZE,
            training_collector=train_collector,
            test_collector=test_collector,
            test_step_num_episodes=config.EVAL_SMOKE_TOURNAMENTS,
            training_fn=train_fn,
            test_fn=test_fn,
            logger=logger,
            show_progress=False,
        )

        if self.starting_step == 0 and not (resume_payload and "algorithm_state" in resume_payload):
            self.run_initial_evaluation(learner_policy=ppo_learner.policy)
        else:
            self._preserve_existing_checkpoints()
        
        print("Rozpoczęcie treningu PPO...")
        runtime_trainer = OnPolicyTrainer(
            algorithm=ppo_learner,
            params=trainer_params,
        )
        
        try:
            result = runtime_trainer.run()
        except KeyboardInterrupt:
            interrupted_step = self.starting_step + runtime_trainer._env_step
            ensure_finite_model(actor_learner, interrupted_step)
            interrupted_path = self.checkpoint_dir / "interrupted.pth"
            torch.save(ppo_learner.policy.state_dict(), interrupted_path)
            torch.save(
                ppo_learner.policy.state_dict(),
                self.checkpoint_dir / "latest.pth",
            )
            self.save_training_checkpoint(
                ppo_learner,
                interrupted_step,
                self.checkpoint_dir / "training_state_latest.pth",
                best_validation_score=self.best_validation_score,
            )
            writer.flush()
            writer.close()
            print(
                "\n[STOP] Trening zatrzymany bezpiecznie po "
                f"{interrupted_step:,} decyzjach PPO."
            )
            print(f"[ZAPIS] Stan do wznowienia: {self.checkpoint_dir / 'training_state_latest.pth'}")
            return
        
        print(f"\n=== Trening Zakończony ===\nNajlepsza nagroda: {result.best_reward}")
        final_step = self.starting_step + result.train_step
        ensure_finite_model(actor_learner, final_step)
        self.run_periodic_evaluation(
            env_step=final_step,
            learner_policy=ppo_learner.policy,
        )
        self.run_final_evaluation(
            learner_policy=ppo_learner.policy,
            env_step=final_step,
        )
        self.save_training_checkpoint(
            ppo_learner,
            final_step,
            self.checkpoint_dir / "training_state_final.pth",
            best_validation_score=self.best_validation_score,
        )
        writer.flush()
        writer.close()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trening pierwszej fazy PPO")
    parser.add_argument(
        "--resume",
        type=Path,
        help="Stan treningu albo starszy plik wag .pth, od którego kontynuować.",
    )
    parser.add_argument(
        "--run-name",
        help=(
            "Nazwa izolowanego katalogu checkpointów i TensorBoard. "
            "Domyślnie tworzona z daty i czasu."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=11_001,
        help="Seed inicjalizacji sieci, eksploracji i środowisk.",
    )
    parser.add_argument(
        "--start-step",
        type=int,
        help=(
            "Liczba wykonanych decyzji ucznia; wymagana tylko dla pliku "
            "zawierającego same wagi."
        ),
    )
    parser.add_argument(
        "--actions",
        "--decisions",
        dest="actions",
        type=int,
        default=config.PPO_MAX_EPOCHS * config.PPO_STEPS_PER_EPOCH,
        help="Liczba nowych decyzji PPO (domyślnie ~250 000).",
    )
    parser.add_argument(
        "--evaluation-interval",
        type=int,
        default=config.PPO_EVAL_INTERVAL_DECISIONS,
        help="Odstęp pomiędzy pełnymi walidacjami, liczony w decyzjach PPO.",
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        help="Baza fazy 1. Wymagana przy starcie fazy 2 i wznowieniu bez zapisanego SHA-256."
    )


    args = parser.parse_args()
    if args.actions <= 0 or args.actions % config.PPO_STEPS_PER_EPOCH != 0:
        parser.error(
            f"--decisions musi być dodatnią wielokrotnością "
            f"{config.PPO_STEPS_PER_EPOCH:,}."
        )
    if args.start_step is not None and args.resume is None:
        parser.error("--start-step ma sens tylko razem z --resume.")
    if args.evaluation_interval <= 0:
        parser.error("--evaluation-interval musi być dodatni.")
    if args.run_name is None:
        args.run_name = datetime.now().strftime("baseline_%Y%m%d_%H%M%S")
    if not RUN_NAME_PATTERN.fullmatch(args.run_name):
        parser.error(
            "--run-name może zawierać tylko litery, cyfry, '-' i '_' "
            "(maksymalnie 64 znaki)."
        )
    return args

if __name__ == "__main__":
    args = parse_args()
    if config.TRAINING_PHASE not in [1, 2]:
        raise ValueError("Ten skrypt fazy rozgrzewkowej wymaga TRAINING_PHASE = 1 lub 2")
    
    configure_cpu_runtime()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    checkpoint_dir = PPO_CHECKPOINT_DIR / args.run_name
    
    train_env_factories = [
        partial(make_learner_env, derive_seed("worker", args.seed, config.TRAINING_PHASE, "train", worker_index), algo_name="ppo", worker_index=worker_index)
        for worker_index in range(config.PPO_NUM_TRAIN_ENVS)
    ]
    test_env_factories = [
        partial(
            make_learner_env,
            derive_seed("worker", args.seed, config.TRAINING_PHASE, "collector_test", worker_index),
            algo_name="ppo",
            worker_index=worker_index,
            max_learner_decisions=config.EVAL_SMOKE_MAX_LEARNER_DECISIONS,
        )
        for worker_index in range(config.PPO_NUM_TEST_ENVS)
    ]
    
    print(
        f"Konfiguracja Fazy {config.TRAINING_PHASE} PPO: "
        f"run '{args.run_name}', seed {args.seed}, "
        f"{args.actions:,} decyzji PPO, "
        f"ewaluacja co {args.evaluation_interval:,}, "
        f"{config.PPO_NUM_TRAIN_ENVS} środowisk, "
        f"{config.TORCH_NUM_THREADS} wątek PyTorch."
    )
    
    with single_training_process(checkpoint_dir):
        trainer = PPOPokerTrainer(
            algo_name="ppo",
            training_phase=config.TRAINING_PHASE,
            evaluator_class=PPOEvaluator,
            num_train_envs=config.PPO_NUM_TRAIN_ENVS,
            num_test_envs=config.PPO_NUM_TEST_ENVS,
            max_epochs=args.actions // config.PPO_STEPS_PER_EPOCH,
            steps_per_epoch=config.PPO_STEPS_PER_EPOCH,
            env_factory=make_learner_env,
            evaluation_interval_steps=args.evaluation_interval,
            checkpoint_dir=checkpoint_dir,
            train_env_factories=train_env_factories,
            test_env_factories=test_env_factories,
            resume_path=args.resume,
            start_step=args.start_step,
            run_name=args.run_name,
            base_model_path=args.base_model
        )
        trainer.run_seed = args.seed
        trainer.setup_and_train()