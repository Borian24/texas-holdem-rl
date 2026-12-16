import argparse
import re
from datetime import datetime
from functools import partial
from pathlib import Path
import math

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.algorithm.modelfree.dqn import DQN, DiscreteQLearningPolicy
from tianshou.trainer import OffPolicyTrainer, OffPolicyTrainerParams
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils import TensorboardLogger
from tianshou.utils.torch_utils import policy_within_training_step

import config
from checkpoints import extract_policy_state
from training.learner_environment import make_learner_env
from evaluation.evaluator_dqn import DQNEvaluator
from models import MaskedActor
from paths import dqn_run_dir, tensorboard_run_dir
from seeding import derive_seed


from training.base_trainer import (
    BasePokerTrainer,
    single_training_process,
    configure_cpu_runtime,
    ensure_finite_model,
)


RUN_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def phase_one_epsilon(env_step: int, tau: int | None = None) -> float:
    """Wykładniczo zmniejsz eksplorację według liczby decyzji ucznia."""
    tau = tau or config.DQN_PHASE1_EPS_TAU
    if tau <= 0:
        raise ValueError("Stała czasowa tau musi być dodatnia")
    
    # Wzór: eps_min + (eps_max - eps_min) * exp(-t / tau)
    decay = math.exp(-max(env_step, 0) / tau)
    return config.DQN_PHASE1_EPS_MIN + (config.DQN_EPS_MAX - config.DQN_PHASE1_EPS_MIN) * decay

class DQNPokerTrainer(BasePokerTrainer):
    def __init__(
        self,
        *args,
        resume_path: Path | None = None,
        start_step: int | None = None,
        run_name: str = "dqn",
        epsilon_tau: int = config.DQN_PHASE1_EPS_TAU,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.resume_path = resume_path
        self.requested_start_step = start_step
        self.starting_step = 0
        self.run_name = run_name
        self.epsilon_tau = epsilon_tau

    def _publish_historical_model(self, model: torch.nn.Module) -> None:
        # Workerzy potrzebują tylko sieci Q. Kopia na CPU pozostaje stała,
        # nawet gdy optymalizator dalej aktualizuje sieć ucznia.
        weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        self.train_envs.set_env_attr("new_historical_model_weights", weights)
        self.test_envs.set_env_attr("new_historical_model_weights", weights)

    def setup_and_train(self):
        if self.training_phase not in (1, 2):
            raise ValueError(f"Nieobsługiwana faza DQN: {self.training_phase}")
        if self.training_phase == 2 and self.resume_path is None and self.baseline_model_path is None:
            raise ValueError("Nowa faza 2 DQN wymaga --base-model z fazy 1.")

        transfer_step = None
        # Konfiguracja Ucznia
        net_learner = MaskedActor(state_shape=self.observation_size, action_shape=config.ACTION_SPACE).to(self.device)

        policy_learner = DiscreteQLearningPolicy(
            model=net_learner,
            action_space=self.env.action_space,
            observation_space=self.env.observation_space,
            eps_training=config.DQN_EPS_MAX,
            eps_inference=0.0
        )

        # Checkpoint zawierający pełny stan może bezpiecznie wznowić tylko nowy
        # trening jednoagentowy. Stary stan algorytmu powstał z przejść między
        # różnymi graczami, więc nie wolno kontynuować go pod nowym licznikiem.
        # Same wagi nadal można jawnie wczytać przez --resume i --start-step,
        # choć do czystego eksperymentu zalecany jest start od zera.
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

        if self.training_phase == 2 and resume_payload is None:
            # DQN tworzy sieć docelową z polityki przekazanej do konstruktora.
            # Wczytaj bazę wcześniej, żeby obie sieci zaczęły od wag z fazy 1.
            base_state = torch.load(self.baseline_model_path, map_location=self.device, weights_only=True)
            transfer_step = base_state.get("completed_env_steps")
            policy_learner.load_state_dict(extract_policy_state(base_state), strict=True)

        dqn_learner = DQN(
            policy=policy_learner,
            optim=AdamOptimizerFactory(lr=config.DQN_LEARNING_RATE),
            gamma=config.DQN_GAMMA,
            n_step_return_horizon=3,
            target_update_freq=config.DQN_TARGET_NET_UPDATE,
            huber_loss_delta=config.DQN_HUBER_LOSS_DELTA,
        )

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
                dqn_learner.load_state_dict(resume_payload["algorithm_state"])
                dqn_learner._iter = resume_payload["algorithm_iteration"]
                self.starting_step = int(resume_payload["completed_env_steps"])
                saved_tau = int(resume_payload.get("epsilon_tau", config.DQN_PHASE1_EPS_TAU))
                if saved_tau != self.epsilon_tau:
                    raise ValueError(f"Checkpoint korzystał z innego tau: {saved_tau:,}, obecnie {self.epsilon_tau:,}.")
            else:
                self.starting_step = int(self.requested_start_step)

            # Następna ewaluacja przypada na pierwszy pełny próg po kroku, z
            # którego kontynuujemy; nie powtarzamy raportu dla starego modelu.
            interval = self.evaluation_interval_steps
            self.next_evaluation_step = (
                self.starting_step // interval + 1
            ) * interval
            print(
                f"Wznowiono DQN od kroku {self.starting_step:,} z "
                f"'{self.resume_path}'."
            )

        full_resume = resume_payload is not None and "algorithm_state" in resume_payload
        self.prepare_phase2_baseline(policy_learner, resume_payload)
        if self.training_phase == 2:
            # Kolektor resetuje środowiska już przy rozgrzewce. Każdy worker
            # musi mieć przeciwników, zanim rozpocznie pierwszy turniej.
            if full_resume:
                self.restore_historical_pools(resume_payload)
            else:
                self._publish_historical_model(net_learner)
                if resume_payload is not None:
                    print("Wznowienie z samych wag DQN: nowa pula z jedną kopią ucznia.")

        if full_resume:
            self.restore_tournament_seed_states(resume_payload)
            self.restore_best_checkpoint(resume_payload)

        self.restore_decision_budget(resume_payload)
        self.record_training_session(resume_payload, transfer_step=transfer_step)

        # Kolektory
        buffer = VectorReplayBuffer(config.DQN_BUFFER_SIZE, len(self.train_envs))
        train_collector = Collector(
            dqn_learner,
            self.train_envs, 
            buffer, 
            exploration_noise=True,
        )

        test_collector = Collector(
            dqn_learner,
            self.test_envs, 
            exploration_noise=False,
        )

        print("Zapełnianie bufora pierwszymi legalnymi decyzjami ucznia...")
        # Replay buffer nie jest częścią checkpointu, aby pojedynczy zapis nie
        # ważył setek MB. Świeży warm-up po wznowieniu zapewnia różnorodne dane
        # przed pierwszą kolejną aktualizacją sieci.
        # ``random=True`` w Collectorze losuje z całej przestrzeni Discrete i
        # ignoruje maskę pokera. Zamiast tego ustawiamy epsilon=1: polityka DQN
        # losuje wtedy w 100%, ale wyłącznie spośród legalnych ruchów.
        dqn_learner.policy.set_eps_training(1.0)
        with policy_within_training_step(dqn_learner.policy):
            warmup_stats = train_collector.collect(
                n_step=config.DQN_BUFFER_WARMUP, random=False, reset_before_collect=True,
            )
        self.record_warmup(warmup_stats)

        # Każdy nazwany eksperyment ma osobny katalog zdarzeń. TensorBoard
        # zapisuje loss i statystyki Tianshou, a poniżej dokładamy epsilon,
        # rozmiar bufora oraz pokerowe wyniki walidacji.
        tensorboard_dir = tensorboard_run_dir("dqn", self.run_name)
        writer = SummaryWriter(log_dir=tensorboard_dir)
        self.tensorboard_writer = writer
        logger = TensorboardLogger(
            writer,
            training_interval=1_000,
            update_interval=1_000,
        )

        historical_interval = config.DQN_FULL_STATE_INTERVAL_DECISIONS
        next_historical_step = (self.starting_step // historical_interval + 1) * historical_interval

        checkpoint_interval = config.DQN_FULL_STATE_INTERVAL_DECISIONS
        next_checkpoint_step = (self.starting_step // checkpoint_interval + 1) * checkpoint_interval

        def refresh_historical_pool(global_step: int) -> None:
            nonlocal next_historical_step
            if self.training_phase == 2 and global_step >= next_historical_step:
                self._publish_historical_model(net_learner)
                next_historical_step = (global_step // historical_interval + 1) * historical_interval

        # Funkcje trenujące z logiką DQN
        def train_fn(epoch, env_step):
            nonlocal next_checkpoint_step
            global_step = self.starting_step + env_step
            eps = phase_one_epsilon(global_step, self.epsilon_tau)
            dqn_learner.policy.set_eps_training(eps)

            writer.add_scalar("training/epsilon", eps, global_step=global_step)
            writer.add_scalar(
                "training/replay_buffer_size",
                len(buffer),
                global_step=global_step,
            )

            # Callback jest wykonywany na granicy epok. Kontrola po poprzedniej
            # serii aktualizacji zatrzyma proces, zanim NaN uszkodzi kolejne
            # checkpointy albo cały replay buffer.
            ensure_finite_model(net_learner, global_step)
            refresh_historical_pool(global_step)

            # Stan do wznowienia zapisujemy przed czasochłonną ewaluacją. Jeśli
            # komputer zostanie wyłączony w jej trakcie, nie tracimy ostatnich
            # pełnego interwału decyzji treningowych.
            evaluation_due = global_step >= self.next_evaluation_step
            if evaluation_due:
                self.save_training_checkpoint(
                    dqn_learner,
                    global_step,
                    self.checkpoint_dir / "training_state_latest.pth",
                    best_validation_score=self.best_validation_score,
                    epsilon_tau=self.epsilon_tau,
                    epsilon=eps,
                )

            self.run_periodic_evaluation(
                env_step=global_step,
                learner_policy=dqn_learner.policy,
            )

            # Po udanej ewaluacji zapisujemy stan ponownie, aby zawierał także
            # nowy najlepszy wynik. Pierwszy zapis powyżej pozostaje awaryjną
            # kopią na wypadek przerwania samej ewaluacji.
            if evaluation_due:
                self.save_training_checkpoint(
                    dqn_learner,
                    global_step,
                    self.checkpoint_dir / "training_state_latest.pth",
                    best_validation_score=self.best_validation_score,
                    epsilon_tau=self.epsilon_tau,
                    epsilon=eps,
                )

            # Pełny, nienadpisywany stan co 10 epok pozwala wybrać konkretny
            # punkt startowy kolejnej fazy. Zapis następuje po ewaluacji, więc
            # zawiera również aktualny najlepszy wynik walidacyjny.
            if global_step >= next_checkpoint_step:
                path = self.checkpoint_dir / f"training_state_step_{global_step:09d}.pth"
                self.save_training_checkpoint(dqn_learner,global_step,
                    path,
                    best_validation_score=self.best_validation_score,
                    epsilon_tau=self.epsilon_tau,
                    epsilon=eps,
                )
                next_checkpoint_step = (global_step // checkpoint_interval + 1) * checkpoint_interval

        def test_fn(epoch, env_step):
            dqn_learner.policy.set_eps_inference(0.0)

        # Trener
        trainer_params = OffPolicyTrainerParams(
            max_epochs=self.max_epochs,
            epoch_num_steps=self.steps_per_epoch,
            collection_step_num_env_steps=config.DQN_COLLECTION_STEPS,
            training_collector=train_collector,
            test_collector=test_collector,
            test_step_num_episodes=config.EVAL_SMOKE_TOURNAMENTS,
            batch_size=config.DQN_BATCH_SIZE,
            # Tianshou mnoży tę wartość przez liczbę właśnie zebranych
            # przejść. Dla kolekcji 1000 decyzji ratio 0.25 daje około 250
            # aktualizacji, każdą na losowym batchu z replay buffera.
            update_step_num_gradient_steps_per_sample=config.DQN_UPDATE_RATIO,
            training_fn=train_fn,
            test_fn=test_fn,
            logger=logger,
            # Pasek postępu dla każdej serii aktualizacji tworzyłby podczas
            # wielogodzinnego runu ogromny log znaków sterujących terminala.
            # Metryki nadal trafiają do TensorBoard, a podsumowania epok są
            # nadal wypisywane w terminalu.
            show_progress=False,
        )

        # Pomiar przed treningiem daje uczciwy punkt odniesienia dla wszystkich
        # późniejszych checkpointów tej samej, losowo zainicjalizowanej sieci.
        if self.starting_step == 0 and not (resume_payload and "algorithm_state" in resume_payload):
            self.run_initial_evaluation(learner_policy=dqn_learner.policy)
        else:
            # Pliki pod stałymi nazwami (`final.pth`, `best.pth`) zostaną pod
            # koniec nadpisane. Najpierw zachowujemy komplet poprzedniego runu
            # w archiwum, tak samo jak przy rozpoczęciu nowego treningu.
            self._preserve_existing_checkpoints()
        print("Rozpoczęcie treningu DQN...")
        runtime_trainer = OffPolicyTrainer(
            algorithm=dqn_learner,
            params=trainer_params,
        )
        try:
            result = runtime_trainer.run()
        except KeyboardInterrupt:
            interrupted_step = self.starting_step + runtime_trainer._env_step
            ensure_finite_model(net_learner, interrupted_step)
            interrupted_path = self.checkpoint_dir / "interrupted.pth"
            torch.save(dqn_learner.policy.state_dict(), interrupted_path)
            torch.save(
                dqn_learner.policy.state_dict(),
                self.checkpoint_dir / "latest.pth",
            )
            
            eps = phase_one_epsilon(interrupted_step, self.epsilon_tau)
                
            self.save_training_checkpoint(
                dqn_learner,
                interrupted_step,
                self.checkpoint_dir / "training_state_latest.pth",
                best_validation_score=self.best_validation_score,
                epsilon_tau=self.epsilon_tau,
                epsilon=eps,
            )
            writer.flush()
            writer.close()
            print(
                "\n[STOP] Trening zatrzymany bezpiecznie po "
                f"{interrupted_step:,} decyzjach DQN."
            )
            print(f"[ZAPIS] Stan do wznowienia: {self.checkpoint_dir / 'training_state_latest.pth'}")
            return
        print(f"\n=== Trening Zakończony ===\nNajlepsza nagroda: {result.best_reward}")
        # Callback treningowy działa przed kolekcją, dlatego ostatni próg
        # planowanej liczby decyzji obsługujemy jawnie po zwróceniu statystyk.
        # Zapewnia to checkpoint i walidację również na końcu fazy.
        final_step = self.starting_step + result.train_step
        ensure_finite_model(net_learner, final_step)
        refresh_historical_pool(final_step)
        self.run_periodic_evaluation(
            env_step=final_step,
            learner_policy=dqn_learner.policy,
        )
        self.run_final_evaluation(
            learner_policy=dqn_learner.policy,
            env_step=final_step,
        )
        
        eps = phase_one_epsilon(final_step, self.epsilon_tau)
            
        self.save_training_checkpoint(
            dqn_learner,
            final_step,
            self.checkpoint_dir / "training_state_final.pth",
            best_validation_score=self.best_validation_score,
            epsilon_tau=self.epsilon_tau,
            epsilon=eps,
        )
        writer.flush()
        writer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trening DQN w fazie wybranej w config.TRAINING_PHASE")
    parser.add_argument(
        "--resume",
        type=Path,
        help="Stan treningu albo starszy plik wag .pth, od którego kontynuować.",
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        help="Checkpoint DQN z fazy 1, używany jako baza self-play i stały rywal.",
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
        default=config.DQN_MAX_EPOCHS * config.DQN_STEPS_PER_EPOCH,
        help="Liczba nowych decyzji DQN (domyślnie %(default)s).",
    )
    parser.add_argument(
        "--epsilon-tau",
        type=int,
        default=config.DQN_PHASE1_EPS_TAU,
        help=(
            "Stała czasowa tau dla wykładniczego zaniku epsilona "
            "(domyślnie %(default)s)."
        ),
    )
    parser.add_argument(
        "--evaluation-interval",
        type=int,
        default=config.DQN_EVAL_INTERVAL_DECISIONS,
        help="Odstęp pomiędzy pełnymi walidacjami, liczony w decyzjach DQN.",
    )
    args = parser.parse_args()
    if config.TRAINING_PHASE == 2 and args.resume is None and args.base_model is None:
        parser.error("Nowa faza 2 DQN wymaga --base-model z fazy 1.")
    if config.TRAINING_PHASE == 1 and args.base_model is not None:
        parser.error("--base-model jest przeznaczony dla fazy 2 DQN.")
    if args.actions <= 0 or args.actions % config.DQN_STEPS_PER_EPOCH != 0:
        parser.error(
            f"--decisions musi być dodatnią wielokrotnością "
            f"{config.DQN_STEPS_PER_EPOCH:,}."
        )
    if args.start_step is not None and args.resume is None:
        parser.error("--start-step ma sens tylko razem z --resume.")
    if args.epsilon_tau <= 0:
        parser.error("--epsilon-tau musi być dodatnie.")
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
    configure_cpu_runtime()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    checkpoint_dir = dqn_run_dir(args.run_name)
    train_env_factories = [
        partial(make_learner_env, derive_seed("worker", args.seed, config.TRAINING_PHASE, "train", worker_index), algo_name="dqn", worker_index=worker_index)
        for worker_index in range(config.DQN_NUM_TRAIN_ENVS)
    ]
    test_env_factories = [
        partial(
            make_learner_env,
            derive_seed("worker", args.seed, config.TRAINING_PHASE, "collector_test", worker_index),
            algo_name="dqn",
            worker_index=worker_index,
            max_learner_decisions=config.EVAL_SMOKE_MAX_LEARNER_DECISIONS,
        )
        for worker_index in range(config.DQN_NUM_TEST_ENVS)
    ]
    print(
        f"Konfiguracja fazy {config.TRAINING_PHASE}: "
        f"run '{args.run_name}', seed {args.seed}, "
        f"{args.actions:,} decyzji DQN, "
        f"warm-up {config.DQN_BUFFER_WARMUP:,}, "
        f"epsilon tau {args.epsilon_tau:,}, "
        f"ewaluacja co {args.evaluation_interval:,}, "
        f"update ratio {config.DQN_UPDATE_RATIO}, "
        f"{config.DQN_NUM_TRAIN_ENVS} środowisk, "
        f"{config.TORCH_NUM_THREADS} wątek PyTorch."
    )
    with single_training_process(checkpoint_dir):
        trainer = DQNPokerTrainer(
            algo_name="dqn",
            training_phase=config.TRAINING_PHASE,
            evaluator_class=DQNEvaluator,
            num_train_envs=config.DQN_NUM_TRAIN_ENVS,
            num_test_envs=config.DQN_NUM_TEST_ENVS,
            max_epochs=args.actions // config.DQN_STEPS_PER_EPOCH,
            steps_per_epoch=config.DQN_STEPS_PER_EPOCH,
            env_factory=make_learner_env,
            evaluation_interval_steps=args.evaluation_interval,
            checkpoint_dir=checkpoint_dir,
            train_env_factories=train_env_factories,
            test_env_factories=test_env_factories,
            resume_path=args.resume,
            baseline_model_path=args.base_model,
            start_step=args.start_step,
            run_name=args.run_name,
            epsilon_tau=args.epsilon_tau,
        )
        trainer.run_seed = args.seed
        trainer.setup_and_train()
