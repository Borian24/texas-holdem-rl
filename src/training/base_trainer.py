"""Wspólna infrastruktura treningu oraz harmonogram rzetelnej ewaluacji."""
from __future__ import annotations
import os
import json
import math
from uuid import uuid4
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from tempfile import TemporaryDirectory
from contextlib import contextmanager
from pathlib import Path

import shutil
from datetime import datetime

import torch
from tianshou.env import PettingZooEnv, SubprocVectorEnv

import config
from checkpoints import load_policy_state
from experiment_provenance import (
    atomic_write, config_snapshot, evaluation_settings, file_sha256, runtime_provenance, write_json,
)
from evaluation.evaluator import (
    INDEPENDENT_ROTATIONS, resolve_rotation_scheme, summarize_evaluation, summarize_report_evaluation,
)
from environment import TexasHoldemTournament
from paths import algorithm_checkpoint_dir, ensure_output_directories
from seeding import SEED_SCHEME_VERSION
from training.historical_weight_store import (
    HISTORICAL_POOL_FORMAT,
    HISTORICAL_WEIGHTS_DIR,
    checkpoint_asset,
    load_historical_pools,
    store_historical_pools,
)

def configure_cpu_runtime() -> None:
    """Zapobiega przeciążeniu procesora przy wielu środowiskach."""
    torch.set_num_threads(config.TORCH_NUM_THREADS)
    torch.set_num_interop_threads(config.TORCH_NUM_INTEROP_THREADS)

def ensure_finite_model(model: torch.nn.Module, env_step: int) -> None:
    """Przerwij trening od razu, gdy wagi zawierają NaN albo nieskończoność."""
    invalid_parameters = [
        name
        for name, parameter in model.named_parameters()
        if not torch.isfinite(parameter).all()
    ]
    if invalid_parameters:
        names = ", ".join(invalid_parameters)
        raise FloatingPointError(
            f"Niestabilny model po {env_step:,} decyzjach ucznia; "
            f"niepoprawne parametry: {names}"
        )

@contextmanager
def single_training_process(checkpoint_dir: Path):
    """Nie pozwól przypadkowo uruchomić dwóch treningów w tym samym katalogu."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    lock_path = checkpoint_dir / "training.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        try:
            if os.name == "nt":
                import msvcrt
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError) as error:
            raise RuntimeError(
                "Inny trening już działa w tym katalogu. Nie uruchamiaj drugiego procesu."
            ) from error
        
        lock_file.seek(0)
        lock_file.truncate()
        lock_file.write(f"pid={os.getpid()}\n")
        lock_file.flush()
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file, fcntl.LOCK_UN)

def save_training_state(
    algorithm,
    env_step: int,
    path: Path,
    *,
    best_validation_score: float,
    **kwargs
) -> None:
    """Zapisz stan algorytmu potrzebny do bezpiecznej kontynuacji treningu."""
    payload = {
        "format_version": 4,
        "seed_scheme_version": SEED_SCHEME_VERSION,
        "step_unit": "learner_decisions",
        "algorithm_state": algorithm.state_dict(),
        "completed_env_steps": env_step,
        "best_validation_score": best_validation_score,
        "selection_metric": config.CHECKPOINT_SELECTION_METRIC,
        "action_sizing_version": config.ACTION_SIZING_VERSION,
        "validation_suites": list(config.VALIDATION_SUITES),
        "validation_settings": evaluation_settings(),
        "validation_seed": config.EVAL_VALIDATION_SEED,
        "validation_tournaments": config.EVAL_TOURNAMENTS_PER_SUITE,
        "require_complete_validation": config.REQUIRE_COMPLETE_VALIDATION,
        "eval_max_hands": config.EVAL_MAX_HANDS_PER_MATCH,
        "eval_max_actions": config.EVAL_MAX_ACTIONS_PER_MATCH,
        "reward_mode": config.REWARD_MODE,
        "placement_reward_weight": config.PLACEMENT_REWARD_WEIGHT,
        "observation_size": config.OBSERVATION_SIZE,
        "action_space": config.ACTION_SPACE,
    }
    
    # Zapisz iterację algorytmu, jeśli jest dostępna (np. w OffPolicyAlgorithm)
    if hasattr(algorithm, "_iter"):
        payload["algorithm_iteration"] = algorithm._iter
        
    # Dodaj wszelkie specyficzne dla algorytmu parametry (np. epsilon)
    payload.update(kwargs)
    
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def make_poker_env():
    return PettingZooEnv(
        TexasHoldemTournament(
            num_players=config.NUM_PLAYERS,
            starting_chips=config.STARTING_CHIPS,
        )
    )


class BasePokerTrainer:
    resume_path: Path | None = None

    def __init__(
        self,
        algo_name,
        training_phase,
        evaluator_class,
        num_train_envs,
        num_test_envs,
        max_epochs,
        steps_per_epoch,
        env_factory=make_poker_env,
        evaluation_interval_steps=config.EVAL_INTERVAL_STEPS,
        checkpoint_dir=None,
        train_env_factories=None,
        test_env_factories=None,
        baseline_model_path=None,
    ):
        self.algo_name = algo_name
        self.training_phase = training_phase
        self.evaluator_class = evaluator_class
        self.baseline_model_path = baseline_model_path
        self._original_baseline_path = baseline_model_path
        self.max_epochs = max_epochs
        self.steps_per_epoch = steps_per_epoch
        self.total_steps = max_epochs * steps_per_epoch
        self.observation_size = config.OBSERVATION_SIZE

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.checkpoint_dir = (
            checkpoint_dir if checkpoint_dir is not None else algorithm_checkpoint_dir(algo_name)
        )
        self.evaluation_report_dir = self.checkpoint_dir / "evaluations"
        # PPO nadal korzysta z wieloagentowego środowiska PettingZoo. DQN może
        # przekazać jednoagentową fabrykę i własny interwał liczony w decyzjach
        # ucznia, bez duplikowania wspólnej obsługi checkpointów i ewaluacji.
        self.evaluation_interval_steps = evaluation_interval_steps
        self.next_evaluation_step = evaluation_interval_steps
        self.validation_rotation_scheme = resolve_rotation_scheme()
        self.best_validation_score = float("-inf")
        self._best_checkpoint = None
        self._existing_checkpoints_preserved = False
        ensure_output_directories()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.evaluation_report_dir.mkdir(parents=True, exist_ok=True)
        # Trener DQN może podłączyć writer po utworzeniu nazwanego runu.
        # Klasa bazowa pozostaje niezależna od TensorBoard i PPO działa bez zmian.
        self.tensorboard_writer = None
        self._recorded_warmup_decisions = 0
        self._warmup_history_known = True
        self._last_logged_budget_step = None

        print(f"Inicjalizacja środowisk dla {self.algo_name.upper()}...")
        self.env = env_factory()
        train_factories = train_env_factories or [
            env_factory for _ in range(num_train_envs)
        ]
        test_factories = test_env_factories or [
            env_factory for _ in range(num_test_envs)
        ]
        if len(train_factories) != num_train_envs:
            raise ValueError("Liczba fabryk treningowych nie zgadza się z konfiguracją")
        if len(test_factories) != num_test_envs:
            raise ValueError("Liczba fabryk testowych nie zgadza się z konfiguracją")
        self.train_envs = SubprocVectorEnv(train_factories)
        self.test_envs = SubprocVectorEnv(test_factories)


    def prepare_phase2_baseline(self, policy, resume_payload: dict | None) -> None:
        """Zachowaj stałego rywala niezależnie od zmieniającej się puli self-play."""
        if self.training_phase != 2:
            return

        target = self.checkpoint_dir / "baseline.pth"
        expected = resume_payload.get("baseline_sha256") if resume_payload is not None else None
        if resume_payload is not None and expected is None and self.baseline_model_path is None:
            raise ValueError(
                "Wznowienie bez zapisanego SHA-256 wymaga --base-model z fazy 1. "
                "Wagi wznawianego ucznia nie są modelem bazowym."
            )

        if expected is not None and self.baseline_model_path is None:
            # Nowy run może mieć inny katalog niż checkpoint wskazany przez --resume.
            source = checkpoint_asset(Path(self.resume_path), "baseline.pth")
            if not source.is_file():
                raise FileNotFoundError(f"Brak bazy {source}. Przywróć plik lub podaj --base-model.")
            data = source.read_bytes()
        else:
            # Przy starcie trener już wczytał bazę do ucznia. Przy wznowieniu
            # weryfikujemy ręcznie wskazaną bazę na kopii, aby nie cofnąć ucznia.
            reference = policy
            if resume_payload is not None:
                reference = deepcopy(policy).cpu()
                reference.load_state_dict(load_policy_state(self.baseline_model_path), strict=True)
                if expected is None:
                    print("[UWAGA] Brak wcześniejszego SHA-256. Przyjmuję bazę z --base-model.")
            # Stały porządek i zapis przez bufor uniezależniają plik od nazwy
            # źródła, urządzenia oraz obecności krytyka i optymalizatora.
            weights = {k: v.detach().cpu().contiguous().clone()
                       for k, v in sorted(reference.state_dict().items())}
            buffer = BytesIO()
            torch.save(weights, buffer)
            data = buffer.getvalue()

        digest = sha256(data).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"Niezgodny SHA-256 bazy: oczekiwano {expected}, otrzymano {digest}.")
        if target.exists():
            if sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Inna baza w {target}. Wybierz osobny katalog przez --run-name.")
        else:
            # Nie publikuj częściowego pliku, gdy zapis zostanie przerwany.
            with TemporaryDirectory(dir=self.checkpoint_dir) as tmp:
                temporary = Path(tmp) / target.name
                temporary.write_bytes(data)
                temporary.replace(target)

        self.baseline_model_path = target
        self.baseline_sha256 = digest
        print(f"[BAZA] {self.algo_name.upper()} {target} SHA-256={digest}")

    def verify_phase2_baseline(self) -> None:
        """Wykryj podmianę rywala również w trakcie długiego treningu."""
        if self.training_phase == 2:
            path = self.baseline_model_path
            if path is None or not path.is_file():
                raise FileNotFoundError(f"Brak bazy fazy 2: {path}")
            if sha256(path.read_bytes()).hexdigest() != self.baseline_sha256:
                raise ValueError(f"Niezgodny SHA-256 modelu bazowego: {path}")

    def restore_decision_budget(self, resume_payload: dict | None) -> None:
        """Odtwórz koszt zapisanej części tej fazy przed kolejną rozgrzewką."""
        if resume_payload is None or self.algo_name == "ppo":
            return

        budget = resume_payload.get("decision_budget")
        if budget is None:
            # Stary stan (lub same wagi) nie mówi, ile razy zapełniano bufor.
            # Nie przyjmujemy kosztu zero ani obecnej wartości konfiguracyjnej.
            self._warmup_history_known = False
            return

        recorded = budget["recorded_warmup_decisions"]
        warmup = budget["warmup_decisions"]
        if type(recorded) is not int or recorded < 0:
            raise ValueError(f"Niepoprawny zapisany licznik rozgrzewki: {recorded!r}.")
        if warmup is not None and (type(warmup) is not int or warmup != recorded):
            raise ValueError("Niespójne liczniki rozgrzewki w checkpoincie.")
        self._recorded_warmup_decisions = recorded
        self._warmup_history_known = warmup is not None

    def record_warmup(self, collect_stats) -> None:
        """Policz rzeczywiste kroki kolektora ucznia, także przy nadwyżce workerów."""
        decisions = int(collect_stats.n_collected_steps)
        self._recorded_warmup_decisions += decisions
        if hasattr(self, "training_session"):
            self.training_session["session_warmup_decisions"] = decisions
            self._write_training_session()

    def decision_budget(self, env_step: int) -> dict:
        warmup = self._recorded_warmup_decisions if self._warmup_history_known else None
        return {
            "training_decisions": int(env_step),
            "warmup_decisions": warmup,
            "total_decisions": int(env_step) + warmup if warmup is not None else None,
            "recorded_warmup_decisions": self._recorded_warmup_decisions,
        }

    def _training_source(self, resume_payload, transfer_step) -> tuple[str, dict | None]:
        if resume_payload is not None:
            full = "algorithm_state" in resume_payload
            mode = "full_resume" if full else "weights_resume"
            path = Path(self.resume_path)
            step = self.starting_step
            step_origin = "checkpoint" if full else "start_step_argument"
        elif self.training_phase == 2 and self._original_baseline_path is not None:
            mode = "phase_transfer"
            path = Path(self._original_baseline_path)
            step = transfer_step
            step_origin = "checkpoint" if step is not None else None
        else:
            return "fresh", None

        digest = file_sha256(path)
        # best.pth może zostać nadpisany. Uznaj krok z metadanych tylko
        # wtedy, gdy opis dotyczy dokładnie tego pliku wag.
        if step is None and path.name == "best.pth":
            origin_path = path.with_name("best_origin.json")
            if origin_path.is_file():
                origin = json.loads(origin_path.read_text())
                if origin.get("sha256") == digest:
                    step = origin.get("step")
                    step_origin = "checkpoint_metadata" if step is not None else None
        return mode, {
            "path": str(path),
            "sha256": digest,
            "step": step,
            "step_origin": step_origin,
        }

    def _write_training_session(self) -> None:
        path = self.checkpoint_dir / "training_sessions" / f"{self.training_session_id}.json"
        write_json(path, self.training_session)

    def record_training_session(self, resume_payload: dict | None, *, transfer_step=None) -> None:
        """Utrwal ustawienia tej sesji po przyjęciu argumentów i wznowienia."""
        previous = (resume_payload or {}).get("training_session") or {}
        self.training_run_id = previous.get("run_id") or str(uuid4())
        self.training_session_id = str(uuid4())
        mode, source = self._training_source(resume_payload, transfer_step)
        session = {
            "schema_version": 2,
            "launch_mode": mode,
            "source_checkpoint": source,
            # None oznacza rozgrzewkę, której kolektor jeszcze nie zakończył.
            "session_warmup_decisions": 0 if self.algo_name == "ppo" else None,
            "run_id": self.training_run_id,
            "session_id": self.training_session_id,
            "previous_session_id": previous.get("session_id"),
            "run_name": self.run_name,
            "algorithm": self.algo_name,
            "training_phase": self.training_phase,
            "run_seed": getattr(self, "run_seed", None),
            "effective_training": {
                "starting_step": self.starting_step,
                "epochs": self.max_epochs,
                "steps_per_epoch": self.steps_per_epoch,
                "new_decisions": self.total_steps,
                "evaluation_interval_steps": self.evaluation_interval_steps,
                "validation_rotation_scheme": self.validation_rotation_scheme,
                "epsilon_tau": getattr(self, "epsilon_tau", None),
                "device": self.device,
                "torch_threads": torch.get_num_threads(),
                "train_workers": self.train_envs.get_env_attr("tournament_seed_state"),
                "test_workers": self.test_envs.get_env_attr("tournament_seed_state"),
            },
            "resume_source": str(self.resume_path) if self.resume_path is not None else None,
            "baseline_sha256": getattr(self, "baseline_sha256", None),
            "configuration": config_snapshot(),
            "code": runtime_provenance(),
        }
        if self.training_phase == 2:
            session["historical_inference"] = self.train_envs.get_env_attr("historical_inference_metadata")
        self.training_session = session
        self._write_training_session()

    def save_training_checkpoint(self, algorithm, env_step, path, **kwargs):
        budget = self.decision_budget(env_step)
        kwargs["decision_budget"] = budget
        kwargs["best_checkpoint"] = self._best_checkpoint
        kwargs["training_session"] = getattr(self, "training_session", None)
        kwargs["tournament_seed_states"] = {
            "train": self.train_envs.get_env_attr("tournament_seed_state"),
            "test": self.test_envs.get_env_attr("tournament_seed_state"),
        }

        kwargs["validation_inference_mode"] = config.EVAL_INFERENCE_MODES[self.algo_name]
        kwargs["validation_rotation_scheme"] = self.validation_rotation_scheme
        kwargs["evaluation_schedule"] = {
            "interval": self.evaluation_interval_steps,
            "next_step": self.next_evaluation_step,
        }
        kwargs["run_seed"] = self.run_seed

        if self.training_phase == 2:
            kwargs["historical_schedule"] = {
                "interval": self.historical_interval_steps,
                "next_step": self.next_historical_step,
            }
            kwargs["baseline_sha256"] = self.baseline_sha256
            kwargs["historical_inference"] = {
                "train": self.train_envs.get_env_attr("historical_inference_metadata"),
                "test": self.test_envs.get_env_attr("historical_inference_metadata"),
            }
            snapshots = {
                "train": self.train_envs.get_env_attr("historical_pool_state"),
                "test": self.test_envs.get_env_attr("historical_pool_state"),
            }
            kwargs["historical_pool_format"] = HISTORICAL_POOL_FORMAT
            kwargs["historical_pools"] = store_historical_pools(
                Path(path).parent / HISTORICAL_WEIGHTS_DIR, snapshots
            )

        save_training_state(algorithm, env_step, path, **kwargs)
        if self.tensorboard_writer is not None and env_step != self._last_logged_budget_step:
            for name, value in budget.items():
                if value is not None:
                    self.tensorboard_writer.add_scalar(
                        f"training/budget/{name}", value, global_step=env_step
                    )
            self._last_logged_budget_step = env_step


    def restore_tournament_seed_states(self, payload):
        if payload.get("seed_scheme_version") != SEED_SCHEME_VERSION:
            raise ValueError("Checkpoint używa innego schematu ziaren. Nie można odtworzyć jego sekwencji turniejów.")

        saved = payload.get("tournament_seed_states")
        if saved is None:
            raise ValueError("Checkpoint nie zawiera liczników turniejów workerów. Nie można odtworzyć kolejnych ziaren.")

        groups = (("train", self.train_envs), ("test", self.test_envs))
        for name, envs in groups:
            current = envs.get_env_attr("tournament_seed_state")
            if name not in saved or len(saved[name]) != len(current):
                raise ValueError(f"Liczba workerów w grupie '{name}' różni się od zapisanej w checkpoincie.")

            for worker_id, (old, new) in enumerate(zip(saved[name], current)):
                if old["initial_seed"] != new["initial_seed"]:
                    raise ValueError(f"Inne ziarno początkowe dla {name}[{worker_id}]. Sprawdź --seed i kolejność workerów.")
                number = old["next_episode_number"]
                if type(number) is not int or number < 0:
                    raise ValueError(f"Niepoprawny licznik turniejów dla {name}[{worker_id}]: {number!r}.")

        for name, envs in groups:
            for worker_id, state in enumerate(saved[name]):
                envs.set_env_attr("next_episode_number", state["next_episode_number"], id=worker_id)

    def initialize_historical_schedule(self, interval: int, resume_payload: dict | None) -> None:
        """Ustal pierwszy próg aktualizacji puli po starcie lub wznowieniu."""
        if self.training_phase != 2:
            return
        if type(interval) is not int or interval <= 0:
            raise ValueError("Interwał aktualizacji puli historycznej musi być dodatnią liczbą całkowitą.")
        next_step = (self.starting_step // interval + 1) * interval
        if resume_payload is not None and "historical_schedule" in resume_payload:
            saved = resume_payload["historical_schedule"]
            expected = {"interval": interval, "next_step": next_step}
            if saved != expected:
                raise ValueError("Niezgodny harmonogram aktualizacji puli historycznej w checkpoincie.")
        self.historical_interval_steps = interval
        self.next_historical_step = next_step

    def refresh_historical_pool(self, global_step: int, model: torch.nn.Module) -> None:
        """Dodaj aktualną sieć po osiągnięciu progu, również przy końcu treningu."""
        if self.training_phase != 2 or global_step < self.next_historical_step:
            return

        # Gdy jedna kolekcja przekroczy kilka progów, dysponujemy tylko bieżącą
        # wersją sieci. Publikujemy ją raz, po czym przechodzimy do kolejnego progu.
        weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        update = (global_step, weights)
        self.train_envs.set_env_attr("historical_model_update", update)
        self.test_envs.set_env_attr("historical_model_update", update)
        interval = self.historical_interval_steps
        self.next_historical_step = (global_step // interval + 1) * interval

    def restore_historical_pools(self, payload):
        pools = payload.get("historical_pools")
        if pools is None:
            raise ValueError(
                "Ten checkpoint nie zawiera historycznej puli przeciwników. "
                "Nie można odtworzyć fazy 2 przez --resume. "
                "Aby rozpocząć nowy przebieg z tymi wagami, użyj --base-model."
            )

        groups = (("train", self.train_envs), ("test", self.test_envs))
        for name, envs in groups:
            if name not in pools or len(pools[name]) != len(envs):
                raise ValueError(f"Liczba workerów w grupie '{name}' różni się od zapisanej w checkpoincie.")

        pool_format = payload.get("historical_pool_format")
        if pool_format is not None:
            if pool_format != HISTORICAL_POOL_FORMAT:
                raise ValueError(f"Nieobsługiwany format zapisu puli: {pool_format!r}.")
            source = checkpoint_asset(Path(self.resume_path), HISTORICAL_WEIGHTS_DIR)
            pools = load_historical_pools(source, pools)

        for name, envs in groups:
            for worker_id, state in enumerate(pools[name]):
                envs.set_env_attr("historical_pool_state", state, id=worker_id)


    @property
    def phase_name(self) -> str:
        """Jednolita nazwa działa zarówno dla fazy `1`, jak i późniejszych nazw."""
        return str(self.training_phase).lower()

    def _validate_experiment_config(self, payload: dict) -> None:
        """Sprawdza zgodność konfiguracji przy pełnym wznowieniu treningu."""

        session = payload.get("training_session") or {}
        for key, value in (("algorithm", self.algo_name), ("training_phase", self.training_phase)):
            if key in session and session[key] != value:
                raise ValueError(f"Niezgodna konfiguracja eksperymentu: {key}.")

        expected = {
            "action_sizing_version": config.ACTION_SIZING_VERSION,
            "selection_metric": config.CHECKPOINT_SELECTION_METRIC,
            "validation_suites": list(config.VALIDATION_SUITES),
            "validation_seed": config.EVAL_VALIDATION_SEED,
            "validation_tournaments": config.EVAL_TOURNAMENTS_PER_SUITE,
            "validation_inference_mode": config.EVAL_INFERENCE_MODES[self.algo_name],
            "require_complete_validation": config.REQUIRE_COMPLETE_VALIDATION,
            "eval_max_hands": config.EVAL_MAX_HANDS_PER_MATCH,
            "eval_max_actions": config.EVAL_MAX_ACTIONS_PER_MATCH,
            "reward_mode": config.REWARD_MODE,
            "placement_reward_weight": config.PLACEMENT_REWARD_WEIGHT,
        }

        for key, value in expected.items():
            if key not in payload or payload[key] != value:
                raise ValueError(
                    f"Niezgodna konfiguracja eksperymentu: {key}. "
                    f"Checkpoint: {payload.get(key)!r}, aktualna: {value!r}."
                )

        # Korzystamy z tej samej listy ustawień co przepis ewaluacji. Dzięki
        # temu zachowanie botów, środowisko i inferencja są sprawdzane razem.
        if "validation_settings" in payload:
            saved_settings = payload["validation_settings"]
        else:
            # Starszy stan pojedynczej sesji zapisał pełną konfigurację, więc
            # możemy sprawdzić ją bez zgadywania. Po wcześniejszych wznowieniach
            # stary ranking mógł już mieszać wyniki z różnych konfiguracji.
            if session.get("previous_session_id") is not None and math.isfinite(
                float(payload.get("best_validation_score", float("-inf")))
            ):
                raise ValueError(
                    "Starszy checkpoint zawiera ranking z kilku sesji bez gwarancji zgodności walidacji. "
                    "Rozpocznij nowy eksperyment z samych wag."
                )
            saved_settings = session.get("configuration")
        if not isinstance(saved_settings, dict):
            raise ValueError("Checkpoint nie zawiera konfiguracji warunków walidacji.")

        for key, value in evaluation_settings().items():
            # Liczba procesów zmienia wyłącznie równoległość. Parametry IQN
            # dotyczą tylko tego algorytmu, więc nie blokują np. wznowienia PPO.
            if key == "EVAL_NUM_WORKERS" or (key.startswith("IQN_") and self.algo_name != "iqn"):
                continue
            saved = saved_settings.get(key)
            if key == "PHASE1_OPPONENT_WEIGHTS" and isinstance(saved, dict):
                # RNG losuje rywali z uporządkowanej listy kluczy. Zmiana ich
                # kolejności zmienia przypisania rywali nawet przy tych samych wagach.
                saved, value = list(saved.items()), list(value.items())
            if key == "MIXED_ACTION_WEIGHTS" and isinstance(saved, (list, tuple)):
                saved, value = tuple(saved), tuple(value)
            if key not in saved_settings or saved != value:
                raise ValueError(
                    f"Niezgodna konfiguracja walidacji: {key}. "
                    f"Checkpoint: {saved!r}, aktualna: {value!r}. "
                    "Rozpocznij nowy eksperyment z samych wag."
                )

        # Stary ranking był liczony na osobnych seedach dla kolejnych
        # miejsc. Pełne wznowienie zachowuje ten panel porównawczy.
        rotation = payload.get("validation_rotation_scheme", INDEPENDENT_ROTATIONS)
        if rotation is None:
            raise ValueError("Nieznany zapisany schemat rotacji: None")
        rotation = resolve_rotation_scheme(rotation)
        if rotation != self.validation_rotation_scheme:
            print(
                f"[WZNOWIENIE] Zachowano schemat ewaluacji {rotation!r} z checkpointu "
                f"(ustawienie bieżące: {self.validation_rotation_scheme!r})."
            )
        self.validation_rotation_scheme = rotation

    def _write_best_checkpoint(self, snapshot: dict) -> None:
        atomic_write(self.checkpoint_dir / "best.pth", snapshot["weights"])
        write_json(self.checkpoint_dir / "best_origin.json", snapshot["origin"])
        self._best_checkpoint = snapshot

    def restore_best_checkpoint(self, payload: dict) -> None:
        """Odtwórz najlepsze wagi wraz z rekordem zapisanym w pełnym stanie."""
        score = float(payload.get("best_validation_score", float("-inf")))
        snapshot = payload.get("best_checkpoint")
        if "best_checkpoint" not in payload and math.isfinite(score):
            # Starsze stany trzymały wagi jedynie w katalogu źródłowym.
            path = checkpoint_asset(Path(self.resume_path), "best.pth")
            origin_path = path.with_name("best_origin.json")
            if path.is_file() and origin_path.is_file():
                origin = json.loads(origin_path.read_text(encoding="utf-8"))
                step = origin.get("step")
                run_id = (payload.get("training_session") or {}).get("run_id")
                session_id = origin.get("training_session_id")
                same_run = not run_id
                if run_id and isinstance(session_id, str) and Path(session_id).name == session_id:
                    session_path = checkpoint_asset(Path(self.resume_path), "training_sessions") / f"{session_id}.json"
                    if session_path.is_file():
                        session = json.loads(session_path.read_text(encoding="utf-8"))
                        same_run = session.get("run_id") == run_id
                if same_run and type(step) is int and 0 <= step <= payload["completed_env_steps"]:
                    snapshot = {"weights": path.read_bytes(), "origin": origin}

        if snapshot is None:
            if math.isfinite(score):
                print("[UWAGA] Brak zapisanych najlepszych wag. Ranking walidacyjny zaczyna się od nowa.")
            self.best_validation_score = float("-inf")
            self._best_checkpoint = None
            return

        if not math.isfinite(score) or sha256(snapshot["weights"]).hexdigest() != snapshot["origin"]["sha256"]:
            raise ValueError("Niezgodny wynik lub SHA-256 najlepszych wag w stanie treningu.")

        self._preserve_existing_checkpoints()
        self._write_best_checkpoint(snapshot)
        self.best_validation_score = score

    def _update_best_checkpoint(self, results, checkpoint_path: Path) -> None:
        """Wybiera najlepszy checkpoint według walidacyjnego Macro-NPS."""

        if not results:
            print("[UWAGA] Brak wyników walidacji. Pomijam wybór checkpointu.")
            return

        summary = summarize_evaluation(results, config.VALIDATION_SUITES)

        if summary.macro_nps is None:
            print("[UWAGA] Nie można obliczyć Macro-NPS.")
            return

        if config.REQUIRE_COMPLETE_VALIDATION and not summary.complete:
            print("[UWAGA] Niekompletna walidacja. Checkpoint nie uczestniczy w rankingu.")
            return

        score = summary.macro_nps

        if score > self.best_validation_score:
            weights = checkpoint_path.read_bytes()
            result = next(iter(results.values()))
            self._write_best_checkpoint({
                "weights": weights,
                "origin": {
                    "step": result.step,
                    "sha256": sha256(weights).hexdigest(),
                    "training_session_id": getattr(self, "training_session_id", None),
                },
            })

            self.best_validation_score = score
            print(f"[ZAPIS] Nowy najlepszy model. Macro-NPS = {score:.6f}")

    def initialize_evaluation_schedule(self, resume_payload: dict | None) -> None:
        """Przywróć również próg, którego walidacja jeszcze się nie zakończyła."""
        interval = self.evaluation_interval_steps
        if type(interval) is not int or interval <= 0:
            raise ValueError("Interwał walidacji musi być dodatnią liczbą całkowitą.")
        future_step = (self.starting_step // interval + 1) * interval
        self.next_evaluation_step = future_step
        if resume_payload is None or "algorithm_state" not in resume_payload:
            return

        if "evaluation_schedule" not in resume_payload:
            # Starszy stan nie rozróżnia checkpointu sprzed i po walidacji.
            # Bezpieczniej ocenić zapisane wagi ponownie niż pominąć kandydata.
            if self.starting_step >= interval:
                self.next_evaluation_step = future_step - interval
                print("[WZNOWIENIE] Starszy checkpoint: powtórzymy walidację zapisanych wag.")
            return

        saved = resume_payload["evaluation_schedule"]
        if not isinstance(saved, dict) or saved.get("interval") != interval:
            raise ValueError("Niezgodny interwał walidacji w checkpoincie.")
        next_step = saved.get("next_step")
        if type(next_step) is not int or not 0 < next_step <= future_step or next_step % interval:
            raise ValueError("Niepoprawny następny próg walidacji w checkpoincie.")
        self.next_evaluation_step = next_step

    def run_checkpointed_validation(self, algorithm, env_step: int, **checkpoint_kwargs) -> None:
        """Zapisz stan przed oceną, a po niej zapisuj ranking i kolejny próg razem."""
        if env_step < self.next_evaluation_step:
            return
        path = self.checkpoint_dir / "training_state_latest.pth"
        previous_step = self.next_evaluation_step
        previous_score = self.best_validation_score
        previous_best = self._best_checkpoint
        self.save_training_checkpoint(algorithm, env_step, path,
                                      best_validation_score=previous_score, **checkpoint_kwargs)
        try:
            self.run_periodic_evaluation(env_step=env_step, learner_policy=algorithm.policy)
            self.save_training_checkpoint(algorithm, env_step, path,
                                          best_validation_score=self.best_validation_score, **checkpoint_kwargs)
        except BaseException:
            # Ctrl+C może nadejść po aktualizacji best.pth, ale przed zapisem
            # kolejnego progu. Przywracamy poprzedni ranking, aby zapis awaryjny
            # zawierał spójną informację o zaległej walidacji.
            self.next_evaluation_step = previous_step
            self.best_validation_score = previous_score
            self._best_checkpoint = previous_best
            if previous_best is not None:
                self._write_best_checkpoint(previous_best)
            else:
                (self.checkpoint_dir / "best.pth").unlink(missing_ok=True)
                (self.checkpoint_dir / "best_origin.json").unlink(missing_ok=True)
            raise

    def run_periodic_evaluation(
        self,
        *,
        env_step: int,
        learner_policy,
        opponent_policy=None,
    ) -> None:
        """Po skonfigurowanym interwale oceń model na stałych rozdaniach."""
        if env_step < self.next_evaluation_step:
            return

        if "baseline" in config.VALIDATION_SUITES:
            self.verify_phase2_baseline()
        checkpoint_path = self.checkpoint_dir / f"step_{env_step:09d}.pth"
        torch.save(learner_policy.state_dict(), checkpoint_path)
        shutil.copy2(checkpoint_path, self.checkpoint_dir / "latest.pth")

        evaluator = self.evaluator_class(
            num_tournaments=config.EVAL_TOURNAMENTS_PER_SUITE,
            model_path=checkpoint_path,
            baseline_model_path=self.baseline_model_path,
            training_phase=self.training_phase,
            report_dir=self.evaluation_report_dir,
            training_run_id=getattr(self, "training_run_id", None),
            rotation_scheme=getattr(self, "validation_rotation_scheme", None),
            training_seed=getattr(self, "run_seed", None),
            training_session_id=getattr(self, "training_session_id", None),
            model_step=env_step,
            expected_baseline_sha256=getattr(self, "baseline_sha256", None),
        )

        results = evaluator.evaluate(
            suites=config.VALIDATION_SUITES,
            stage="validation",
            step=env_step,
            seed_base=config.EVAL_VALIDATION_SEED,
        )

        self._update_best_checkpoint(results, checkpoint_path)
        self._log_evaluation_to_tensorboard(results, "validation", env_step)

        # Mechanizm jest gotowy na późniejsze fazy self-play. Faza liczbowa nie
        # wywołuje już błędu `.lower()`, który wcześniej zatrzymywał trening.
        if self.phase_name in {"self", "advanced"} and opponent_policy is not None:
            opponent_policy.load_state_dict(
                torch.load(
                    checkpoint_path,
                    map_location=self.device,
                    weights_only=True,
                )
            )

        # Jeżeli callback został wywołany po przekroczeniu progu, przechodzimy
        # do pierwszego przyszłego punktu zamiast powtarzać tę samą ewaluację.
        while self.next_evaluation_step <= env_step:
            self.next_evaluation_step += self.evaluation_interval_steps

    def run_initial_evaluation(self, *, learner_policy) -> None:
        """Zapisz punkt odniesienia przed wykonaniem pierwszej aktualizacji sieci."""
        # Krok 0 dotyczy bieżącej fazy. Przy wznowieniu ścieżka bazy może
        # nadal wskazywać przeciwnika, ale wagi ucznia pochodzą ze wznowienia.
        if self.resume_path is not None:
            stage = "baseline_resumed"
        elif self.training_phase == 2 and self.baseline_model_path is not None:
            stage = "baseline_phase1"
        else:
            stage = "baseline_untrained"

        self._preserve_existing_checkpoints()
        (self.checkpoint_dir / "best.pth").unlink(missing_ok=True)
        self.best_validation_score = float("-inf")
        self._best_checkpoint = None
        checkpoint_path = self.checkpoint_dir / "step_000000000.pth"
        torch.save(learner_policy.state_dict(), checkpoint_path)
        evaluator = self.evaluator_class(
            num_tournaments=config.EVAL_TOURNAMENTS_PER_SUITE,
            model_path=checkpoint_path,
            baseline_model_path=self.baseline_model_path,
            training_phase=self.training_phase,
            report_dir=self.evaluation_report_dir,
            training_run_id=getattr(self, "training_run_id", None),
            rotation_scheme=getattr(self, "validation_rotation_scheme", None),
            training_seed=getattr(self, "run_seed", None),
            training_session_id=getattr(self, "training_session_id", None),
            model_step=0,
            expected_baseline_sha256=getattr(self, "baseline_sha256", None),
        )
        results = evaluator.evaluate(
            suites=config.VALIDATION_SUITES,
            stage=stage,
            step=0,
            seed_base=config.EVAL_VALIDATION_SEED,
        )
        # Losowy uczeń jest stałym punktem odniesienia niezależnym od
        # inicjalizacji sieci. Liczymy go raz, na identycznych rozdaniach.
        evaluator.evaluate(
            suites=config.VALIDATION_SUITES,
            stage="baseline_random",
            step=0,
            seed_base=config.EVAL_VALIDATION_SEED,
            learner_mode="random",
        )
        self._log_evaluation_to_tensorboard(results, stage, 0)
        self._update_best_checkpoint(results, checkpoint_path)
        shutil.copy2(checkpoint_path, self.checkpoint_dir / "latest.pth")
        

    def _preserve_existing_checkpoints(self) -> None:
        """Skopiuj modele z wcześniejszego treningu przed użyciem stałych nazw.

        `best.pth`, `latest.pth` i checkpointy krokowe są wygodne dla skryptów,
        ale kolejny trening używa tych samych nazw. Jednorazowa kopia do
        katalogu `archive` chroni poprzednie wagi bez wpływu na nowy przebieg.
        """
        if self._existing_checkpoints_preserved:
            return

        # Stała baza pozostaje w katalogu i nie jest nadpisywana przez trening.
        existing = sorted(p for p in self.checkpoint_dir.glob("*.pth") if p.name != "baseline.pth")
        if existing:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            archive_dir = self.checkpoint_dir / "archive" / timestamp
            archive_dir.mkdir(parents=True, exist_ok=False)
            for checkpoint in existing:
                shutil.copy2(checkpoint, archive_dir / checkpoint.name)
            origin = self.checkpoint_dir / "best_origin.json"
            if (archive_dir / "best.pth").is_file() and origin.is_file():
                shutil.copy2(origin, archive_dir / origin.name)
            print(
                f"[ARCHIWUM] Zachowano {len(existing)} poprzednich checkpointów "
                f"w '{archive_dir}'."
            )

        self._existing_checkpoints_preserved = True

    def run_final_evaluation(self, *, learner_policy, env_step: int) -> None:
        """Zapisz ostatni model i wykonaj duży test na nieużywanych seedach."""
        self.verify_phase2_baseline()
        final_path = self.checkpoint_dir / "final.pth"
        torch.save(learner_policy.state_dict(), final_path)
        shutil.copy2(final_path, self.checkpoint_dir / "latest.pth")
        evaluator = self.evaluator_class(
            num_tournaments=config.FINAL_EVAL_TOURNAMENTS_PER_SUITE,
            model_path=final_path,
            baseline_model_path=self.baseline_model_path,
            training_phase=self.training_phase,
            report_dir=self.evaluation_report_dir,
            training_run_id=getattr(self, "training_run_id", None),
            rotation_scheme=getattr(self, "validation_rotation_scheme", None),
            training_seed=getattr(self, "run_seed", None),
            training_session_id=getattr(self, "training_session_id", None),
            model_step=env_step,
            expected_baseline_sha256=getattr(self, "baseline_sha256", None),
        )

        final_suites = config.FINAL_EVAL_SUITES

        if self.training_phase == 2 and "baseline" not in final_suites:
            final_suites = (*final_suites, "baseline")

        final_results = evaluator.evaluate(
            suites=final_suites,
            stage="final_last",
            step=env_step,
            seed_base=config.EVAL_FINAL_SEED,
        )
        self._log_evaluation_to_tensorboard(final_results, "final_last", env_step)

        # Najlepszy checkpoint walidacyjny może pochodzić ze środka treningu.
        # Oceniamy go na tych samych, nowych seedach co model końcowy, aby ich
        # porównanie nie zależało od szczęścia w rozdaniach.
        best_path = self.checkpoint_dir / "best.pth"
        if self._best_checkpoint is not None:
            origin = self._best_checkpoint["origin"]
            if not best_path.is_file() or file_sha256(best_path) != origin["sha256"]:
                self._write_best_checkpoint(self._best_checkpoint)
            best_evaluator = self.evaluator_class(
                num_tournaments=config.FINAL_EVAL_TOURNAMENTS_PER_SUITE,
                model_path=best_path,
                baseline_model_path=self.baseline_model_path,
                training_phase=self.training_phase,
                report_dir=self.evaluation_report_dir,
                training_run_id=getattr(self, "training_run_id", None),
                rotation_scheme=getattr(self, "validation_rotation_scheme", None),
                training_seed=getattr(self, "run_seed", None),
                training_session_id=getattr(self, "training_session_id", None),
                model_step=origin.get("step"),
                expected_baseline_sha256=getattr(self, "baseline_sha256", None),
                model_origin_sha256=origin.get("sha256"),
                model_session_id=origin.get("training_session_id"),
            )
            best_results = best_evaluator.evaluate(
                suites=final_suites,
                stage="final_best",
                step=env_step,
                seed_base=config.EVAL_FINAL_SEED,
            )
            self._log_evaluation_to_tensorboard(best_results, "final_best", env_step)

    def _log_evaluation_to_tensorboard(self, results, stage: str, step: int) -> None:
        """Zapisuje wyłącznie metryki posiadające wartość liczbową."""
        if self.tensorboard_writer is None:
            return

        for suite, result in results.items():
            prefix = f"evaluation/{stage}/{suite}"

            metrics = {
                "normalized_placement_score": result.normalized_placement_score,
                "bb_per_100": result.bb_per_100,
                "mean_chip_delta_per_hand": result.mean_chip_delta_per_hand,
                "vpip": result.vpip,
                "pfr": result.pfr,
                "tournament_win_rate": result.tournament_win_rate,
                "average_finish": result.average_finish,
                "outcome_resolution_rate": result.outcome_resolution_rate,
                "showdown_rate": result.showdown_rate,
                "showdown_win_rate": result.showdown_win_rate,
            }

            for name, value in metrics.items():
                if value is not None:
                    self.tensorboard_writer.add_scalar(f"{prefix}/{name}", value, step)

        if results:
            summary = summarize_report_evaluation(results, stage)
            prefix = f"evaluation/{stage}/summary"
            summary_metrics = {
                "macro_nps": summary["macro_nps"],
                "worst_case_nps": summary["worst_case_nps"],
                "nps_std": summary["nps_std"],
                "complete": int(summary["complete"]) if summary["macro_nps_suites"] else None,
                "baseline_nps": summary["baseline_nps"],
                "baseline_complete": (int(summary["baseline_complete"])
                                      if summary["baseline_complete"] is not None else None),
                "selection_macro_nps": summary.get("selection_macro_nps"),
                "selection_complete": (int(summary["selection_complete"])
                                       if summary.get("selection_complete") is not None else None),
            }

            for name, value in summary_metrics.items():
                if value is not None:
                    self.tensorboard_writer.add_scalar(f"{prefix}/{name}", value, step)

        self.tensorboard_writer.flush()

    def setup_and_train(self):
        """Metoda abstrakcyjna implementowana przez trener DQN albo PPO."""
        raise NotImplementedError
