"""Powtarzalna ewaluacja polityk pokerowych i zapis wyników na dysku.

Ewaluator celowo nie korzysta z kolektora treningowego. Dzięki temu dokładnie
kontroluje przeciwników, seedy, pozycję ucznia oraz sposób liczenia statystyk.
"""

from __future__ import annotations

import csv
import json
import math
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tianshou.data import Batch

import config
from placement import normalized_placement_score
from environment import TexasHoldemTournament
from observation import schema
from paths import evaluation_dir
from evaluation.policy_action import resolve_inference_mode, select_policy_action
from seeding import SEED_SCHEME_VERSION, derive_seed


ACTION_NAMES = ("fold", "check_call", "raise_half", "raise_pot", "all_in")
STREET_NAMES = ("preflop", "flop", "turn", "river")
HAND_CATEGORY_NAMES = (
    "high_card",
    "pair",
    "two_pair",
    "three_of_a_kind",
    "straight",
    "flush",
    "full_house",
    "four_of_a_kind",
    "straight_flush",
)

# Każdy zestaw odpowiada na inne pytanie. Osobne wyniki pokazują, czy model
# naprawdę się rozwija, czy nauczył się wykorzystywać tylko jeden typ bota.
EVALUATION_SUITES = ("random", "passive", "mixed", "phase1_mix", "baseline")

MIXED_ACTION_WEIGHTS = np.asarray(config.MIXED_ACTION_WEIGHTS)
PHASE1_OPPONENTS = tuple(config.PHASE1_OPPONENT_WEIGHTS)
PHASE1_WEIGHTS = np.array(tuple(config.PHASE1_OPPONENT_WEIGHTS.values()))

@contextmanager
def evaluation_torch_context():
    """Izoluje losowość i ustawienia obliczeń Torch na czas ewaluacji."""
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_threads = torch.get_num_threads()

    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(config.EVAL_WORKER_TORCH_THREADS)
            torch.use_deterministic_algorithms(config.EVAL_DETERMINISTIC_ALGORITHMS)
            yield
        finally:
            torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)
            torch.set_num_threads(previous_threads)


@evaluation_torch_context()
def _evaluate_suite_in_worker(
    evaluator_class,
    num_tournaments: int,
    model_path: Path,
    baseline_model_path: Path | None,
    training_phase: int | str,
    report_dir: Path,
    suite: str,
    stage: str,
    step: int,
    seed_base: int,
    learner_mode: str,
    inference_mode: str,
) -> tuple[str, "EvaluationResult"]:
    """Policz jeden niezależny zestaw w osobnym procesie CPU.

    Proces tworzy własne środowisko i sam wczytuje politykę. Dzięki temu nie
    współdzielimy mutowalnego stanu turnieju, a seedy pozostają identyczne jak
    w wersji sekwencyjnej.
    """
    evaluator = evaluator_class(
        num_tournaments=num_tournaments,
        model_path=model_path,
        baseline_model_path=baseline_model_path,
        training_phase=training_phase,
        report_dir=report_dir,
        inference_mode=inference_mode,
    )
    policy = evaluator.load_policy() if learner_mode == "model" else None
    baseline_policy = evaluator.load_policy(baseline_model_path) if suite == "baseline" else None

    if learner_mode == "model" and policy is None:
        raise RuntimeError(f"Nie udało się wczytać ocenianego modelu: {model_path}")

    if suite == "baseline" and baseline_policy is None:
        raise RuntimeError(f"Nie udało się wczytać modelu bazowego: {baseline_model_path}")
    result = evaluator._evaluate_suite(
        policy,
        baseline_policy=baseline_policy,
        suite=suite,
        stage=stage,
        step=step,
        seed_base=seed_base,
        learner_mode=learner_mode,
    )
    return suite, result


def _evaluate_suite_worker_unpack(arguments) -> tuple[str, "EvaluationResult"]:
    """Adapter wymagany przez `ProcessPoolExecutor.map` dla wielu argumentów."""
    return _evaluate_suite_in_worker(*arguments)


@dataclass
class EvaluationResult:
    """Podsumowanie jednego checkpointu przeciwko jednemu zestawowi botów."""

    stage: str
    step: int
    checkpoint: str
    opponent_suite: str
    seed_base: int
    training_phase: int | str
    learner_mode: str
    inference_mode: str
    baseline_inference_mode: str | None
    tournaments: int
    completed_tournaments: int
    learner_eliminated_stops: int
    resolved_tournaments: int
    unresolved_tournaments: int
    tournament_losses: int
    tournament_completion_rate: float | None
    outcome_resolution_rate: float | None
    hand_limited_matches: int
    action_limited_matches: int
    truncated_tournaments: int
    hands: int
    decisions: int
    tournament_wins: int
    hand_wins: int
    observed_hands: int
    vpip_hands: int
    pfr_hands: int
    showdowns: int
    showdown_wins: int
    illegal_actions: int
    total_chip_delta: float
    mean_chip_delta_per_tournament: float | None
    mean_chip_delta_per_hand: float | None
    bb_per_100: float | None
    tournament_win_rate: float | None
    tournament_win_rate_lower_bound: float | None
    tournament_win_rate_upper_bound: float | None
    average_finish: float | None
    normalized_placement_score: float | None
    hand_win_rate: float | None
    chip_delta_ci95: float | None
    vpip: float | None
    pfr: float | None
    showdown_rate: float | None
    showdown_win_rate: float | None
    illegal_action_rate: float | None
    seed_scheme_version: int = SEED_SCHEME_VERSION
    reward_mode: str = config.REWARD_MODE
    placement_reward_weight: float = config.PLACEMENT_REWARD_WEIGHT
    evaluation_device: str = config.EVAL_DEVICE
    deterministic_algorithms: bool = config.EVAL_DETERMINISTIC_ALGORITHMS
    torch_threads: int = config.EVAL_WORKER_TORCH_THREADS
    torch_version: str = str(torch.__version__)
    action_rates: dict[str, float | None] = field(default_factory=dict)
    actions_by_street: dict[str, dict[str, int]] = field(default_factory=dict)
    actions_by_hand_category: dict[str, dict[str, int]] = field(default_factory=dict)

    def csv_row(self) -> dict[str, Any]:
        """Spłaszcz najważniejsze metryki do formatu wygodnego dla arkusza."""
        row = {
            key: value
            for key, value in asdict(self).items()
            if key not in {"action_rates", "actions_by_street", "actions_by_hand_category"}
        }
        for action_name in ("fold", "check", "call", "raise_half", "raise_pot", "all_in"):
            row[f"{action_name}_rate"] = self.action_rates.get(action_name)
        return row

@dataclass(frozen=True)
class EvaluationSummary:
    macro_nps: float | None
    worst_case_nps: float | None
    nps_std: float | None
    complete: bool
    resolved_tournaments: int
    total_tournaments: int


def summarize_evaluation(results: dict[str, EvaluationResult], suites: tuple[str, ...]) -> EvaluationSummary:
    """Agreguje wyniki zestawów przeciwników z jednakowymi wagami."""

    if not suites or len(set(suites)) != len(suites):
        raise ValueError("Lista zestawów ewaluacyjnych musi być niepusta i unikalna.")

    missing = set(suites) - set(results)

    if missing:
        raise ValueError(f"Brak wyników dla zestawów: {sorted(missing)}")

    selected = [results[suite] for suite in suites]

    resolved = sum(result.resolved_tournaments for result in selected)
    total = sum(result.tournaments for result in selected)

    complete = all(result.tournaments > 0 and result.resolved_tournaments == result.tournaments for result in selected)

    scores = [result.normalized_placement_score for result in selected]

    if any(score is None for score in scores):
        return EvaluationSummary(None, None, None, False, resolved, total)

    values = np.asarray(scores, dtype=np.float64)

    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("Nieprawidłowe wartości NPS w wynikach ewaluacji.")

    return EvaluationSummary(
        macro_nps=float(np.mean(values)),
        worst_case_nps=float(np.min(values)),
        nps_std=float(np.std(values, ddof=0)),
        complete=complete,
        resolved_tournaments=resolved,
        total_tournaments=total,
    )

class EvaluationAccumulator:
    """Zbiera surowe zdarzenia, a po serii wylicza stabilne metryki."""

    def __init__(self) -> None:
        self.completed_tournaments = 0
        self.learner_eliminated_stops = 0
        self.hand_limited_matches = 0
        self.action_limited_matches = 0
        self.truncated_tournaments = 0
        self.hands = 0
        self.decisions = 0
        self.tournament_wins = 0
        self.hand_wins = 0
        self.illegal_actions = 0
        self.chip_deltas: list[float] = []
        self.finishing_positions: list[float] = []
        self.actions: Counter[str] = Counter()
        self.actions_by_street: dict[str, Counter[str]] = defaultdict(Counter)
        self.actions_by_category: dict[str, Counter[str]] = defaultdict(Counter)
        self.observed_hands = 0
        self.vpip_hands = 0
        self.pfr_hands = 0
        self.showdowns = 0
        self.showdown_wins = 0

    def record_action(self, observation: np.ndarray, action: int, legal: bool) -> None:
        self.decisions += 1
        self.illegal_actions += not legal

        # CHECK/CALL jest jedną akcją modelu, ale raport rozdziela ją na check
        # i call na podstawie kosztu pozostania w rozdaniu.
        if not 0 <= action < schema.NUM_ACTIONS:
            action_name = "invalid"
        elif action == schema.ACTION_CHECK_CALL:
            action_name = "call" if observation[schema.TO_CALL_INDEX] > 0.0 else "check"
        else:
            action_name = ACTION_NAMES[action]
        self.actions[action_name] += 1

        street_block = observation[schema.STREET]
        street = STREET_NAMES[int(np.argmax(street_block))]
        self.actions_by_street[street][action_name] += 1

        category_block = observation[schema.HAND_CATEGORY]
        category = (
            HAND_CATEGORY_NAMES[int(np.argmax(category_block))]
            if np.any(category_block)
            else "preflop_unknown"
        )
        self.actions_by_category[category][action_name] += 1

    def record_tournament(
        self,
        env: TexasHoldemTournament,
        learner: str,
        *,
        stop_reason: str,
    ) -> None:
        if stop_reason == "completed":
            self.completed_tournaments += 1
        elif stop_reason == "learner_eliminated":
            self.learner_eliminated_stops += 1
        elif stop_reason == "hand_limit":
            self.hand_limited_matches += 1
        elif stop_reason == "action_limit":
            self.action_limited_matches += 1
            self.truncated_tournaments += 1
        else:
            raise ValueError(f"Nieznany powód zakończenia ewaluacji: {stop_reason}")

        player_stats = env.opponent_stats.players[learner]
        # Po odpadnięciu ucznia turniej może trwać dalej. Do bb/100 liczymy
        # wyłącznie rozdania, w których badany gracz faktycznie uczestniczył.
        self.hands += player_stats.observed_hands
        self.hand_wins += env.hand_wins[learner]

        chip_delta = float(env.tournament_chips[learner] - env.starting_chips)
        self.chip_deltas.append(chip_delta)

        # Miejsce ucznia może być znane przed zakończeniem całego turnieju.
        position = env.finishing_positions.get(learner)

        if position is not None:
            self.finishing_positions.append(position)

            if position == 1.0:
                self.tournament_wins += 1

        elif stop_reason == "completed":
            raise RuntimeError(f"Zakończony turniej nie zawiera miejsca ucznia {learner}.")

        # Tracker środowiska liczy VPIP poprawnie: blind i darmowy check nie są
        # dobrowolnym wejściem do puli.
        self.observed_hands += player_stats.observed_hands
        self.vpip_hands += player_stats.vpip_hands
        self.pfr_hands += player_stats.pfr_hands
        self.showdowns += player_stats.showdowns
        self.showdown_wins += player_stats.showdown_wins

    def finish(
        self,
        *,
        stage: str,
        step: int,
        checkpoint: Path,
        opponent_suite: str,
        seed_base: int,
        tournaments: int,
        training_phase: int | str,
        learner_mode: str,
        inference_mode: str,
    ) -> EvaluationResult:
        resolved_tournaments = len(self.finishing_positions)
        unresolved_tournaments = tournaments - resolved_tournaments
        tournament_losses = resolved_tournaments - self.tournament_wins

        tournament_completion_rate = self.completed_tournaments / tournaments if tournaments else None
        outcome_resolution_rate = resolved_tournaments / tournaments if tournaments else None

        tournament_win_rate = self.tournament_wins / resolved_tournaments if resolved_tournaments else None
        win_rate_lower_bound = self.tournament_wins / tournaments if tournaments else None
        win_rate_upper_bound = (self.tournament_wins + unresolved_tournaments) / tournaments if tournaments else None
        average_finish = float(np.mean(self.finishing_positions)) if resolved_tournaments else None
        nps = normalized_placement_score(average_finish, config.NUM_PLAYERS) if average_finish is not None else None
        
        total_chip_delta = float(sum(self.chip_deltas))

        ci95 = None

        if tournaments >= 2:
            chip_std = float(np.std(self.chip_deltas, ddof=1))
            ci95 = 1.96 * chip_std / math.sqrt(tournaments)

        action_rates = {
            action: _safe_ratio(count, self.decisions)
            for action, count in sorted(self.actions.items())
        }

        for action in ("fold", "check", "call", "raise_half", "raise_pot", "all_in"):
            action_rates.setdefault(action, 0.0 if self.decisions else None)

        return EvaluationResult(
            stage=stage,
            step=step,
            checkpoint=str(checkpoint),
            opponent_suite=opponent_suite,
            seed_base=seed_base,
            training_phase=training_phase,
            learner_mode=learner_mode,
            inference_mode=inference_mode if learner_mode == "model" else "random",
            baseline_inference_mode=inference_mode if opponent_suite == "baseline" else None,
            tournaments=tournaments,
            completed_tournaments=self.completed_tournaments,
            learner_eliminated_stops=self.learner_eliminated_stops,
            resolved_tournaments=resolved_tournaments,
            unresolved_tournaments=unresolved_tournaments,
            tournament_losses=tournament_losses,
            tournament_completion_rate=tournament_completion_rate,
            outcome_resolution_rate=outcome_resolution_rate,
            hand_limited_matches=self.hand_limited_matches,
            action_limited_matches=self.action_limited_matches,
            truncated_tournaments=self.truncated_tournaments,
            hands=self.hands,
            decisions=self.decisions,
            tournament_wins=self.tournament_wins,
            hand_wins=self.hand_wins,
            observed_hands=self.observed_hands,
            vpip_hands=self.vpip_hands,
            pfr_hands=self.pfr_hands,
            showdowns=self.showdowns,
            showdown_wins=self.showdown_wins,
            illegal_actions=self.illegal_actions,
            total_chip_delta=total_chip_delta,
            mean_chip_delta_per_tournament=_safe_ratio(total_chip_delta, tournaments),
            mean_chip_delta_per_hand=_safe_ratio(total_chip_delta, self.hands),
            bb_per_100=_safe_ratio(100.0 * total_chip_delta, self.hands * config.BIG_BLIND),
            tournament_win_rate=tournament_win_rate,
            tournament_win_rate_lower_bound=win_rate_lower_bound,
            tournament_win_rate_upper_bound=win_rate_upper_bound,
            average_finish=average_finish,
            normalized_placement_score=nps,
            hand_win_rate=_safe_ratio(self.hand_wins, self.hands),
            chip_delta_ci95=ci95,
            vpip=_safe_ratio(self.vpip_hands, self.observed_hands),
            pfr=_safe_ratio(self.pfr_hands, self.observed_hands),
            showdown_rate=_safe_ratio(self.showdowns, self.observed_hands),
            showdown_win_rate=_safe_ratio(self.showdown_wins, self.showdowns),
            illegal_action_rate=_safe_ratio(self.illegal_actions, self.decisions),
            action_rates=action_rates,
            actions_by_street=_nested_counters_to_dict(self.actions_by_street),
            actions_by_hand_category=_nested_counters_to_dict(self.actions_by_category),
        )


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    """Zwraca None, gdy brak obserwacji potrzebnych do obliczenia wskaźnika."""
    return float(numerator / denominator) if denominator > 0 else None


def _nested_counters_to_dict(
    counters: dict[str, Counter[str]],
) -> dict[str, dict[str, int]]:
    return {name: dict(sorted(counter.items())) for name, counter in sorted(counters.items())}


class BasePokerEvaluator:
    """Wspólna logika ewaluacji modeli DQN i PPO."""

    algorithm_name = "base"

    def __init__(
        self,
        num_tournaments: int = config.EVAL_TOURNAMENTS_PER_SUITE,
        model_path: str | Path = "model.pth",
        baseline_model_path: str | Path | None = None,
        training_phase: int | str = config.TRAINING_PHASE,
        report_dir: str | Path | None = None,
        inference_mode: str | None = None,
    ) -> None:
        self.num_tournaments = num_tournaments
        self.model_path = Path(model_path)
        self.baseline_model_path = Path(baseline_model_path) if baseline_model_path else None
        self.training_phase = training_phase
        self.inference_mode = resolve_inference_mode(self.algorithm_name, inference_mode)
        self.device = config.EVAL_DEVICE

        if self.device != "cpu":
            raise ValueError("Obecny protokół odtwarzalnej ewaluacji obsługuje wyłącznie CPU.")
        self.report_dir = Path(report_dir) if report_dir else evaluation_dir(self.algorithm_name)
        self.env = TexasHoldemTournament(
            num_players=config.NUM_PLAYERS,
            starting_chips=config.STARTING_CHIPS,
            debug=False,
        )

    def load_policy(self, path: Path | None = None):
        raise NotImplementedError("Podklasa musi zaimplementować ładowanie polityki")


    @evaluation_torch_context()
    def evaluate(
        self,
        *,
        suites: tuple[str, ...] | None = None,
        stage: str = "manual",
        step: int = 0,
        seed_base: int = config.EVAL_VALIDATION_SEED,
        save_report: bool = True,
        learner_mode: str = "model",
    ) -> dict[str, EvaluationResult]:
        """Uruchom wszystkie wskazane zestawy i zwróć wyniki w pamięci."""
        if suites is None:
            # Domyślnie uruchamiamy test 'baseline' tylko jeśli podano ścieżkę do modelu bazowego
            suites = tuple(s for s in EVALUATION_SUITES if s != "baseline" or self.baseline_model_path is not None)

        unknown = set(suites) - set(EVALUATION_SUITES)
        if unknown:
            raise ValueError(f"Nieznane zestawy ewaluacyjne: {sorted(unknown)}")

        if "baseline" in suites and self.baseline_model_path is None:
            raise ValueError("Ewaluacja baseline wymaga podania baseline_model_path.")

        if learner_mode not in {"model", "random"}:
            raise ValueError(f"Nieznany tryb badanego gracza: {learner_mode}")

        print(
            f"\nEwaluacja {self.algorithm_name.upper()} ({stage}, krok {step:,}) "
            f"na urządzeniu {self.device}."
        )

        suite_arguments = [
            (
                self.__class__,
                self.num_tournaments,
                self.model_path,
                self.baseline_model_path,
                self.training_phase,
                self.report_dir,
                suite,
                stage,
                step,
                # Zestawy dostają rozłączne seedy, a kolejne checkpointy zawsze
                # używają dokładnie tych samych zakresów.
                seed_base,
                learner_mode,
                self.inference_mode,
            )
            for suite in suites
        ]

        if len(suites) > 1 and config.EVAL_NUM_WORKERS > 1:
            worker_count = min(config.EVAL_NUM_WORKERS, len(suites))
            # `spawn` jest najbezpieczniejszy na macOS i nie dziedziczy stanu
            # PyTorch ani środowisk treningowych po procesie głównym.
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=context,
            ) as executor:
                evaluated = executor.map(
                    _evaluate_suite_worker_unpack,
                    suite_arguments,
                )
                results = dict(evaluated)
        else:
            # W trybie sekwencyjnym wczytujemy model tylko raz. Jest to
            # szybsze dla pojedynczego zestawu i stanowi lekki fallback dla
            # środowisk, w których procesy potomne są niedostępne.
            policy = self.load_policy() if learner_mode == "model" else None
            baseline_policy = self.load_policy(self.baseline_model_path) if "baseline" in suites else None

            if learner_mode == "model" and policy is None:
                raise RuntimeError(f"Nie udało się wczytać ocenianego modelu: {self.model_path}")

            if "baseline" in suites and baseline_policy is None:
                raise RuntimeError(f"Nie udało się wczytać modelu bazowego: {self.baseline_model_path}")
            results = {
                suite: self._evaluate_suite(
                    policy,
                    baseline_policy=baseline_policy,
                    suite=suite,
                    stage=stage,
                    step=step,
                    seed_base=seed_base,
                    learner_mode=learner_mode,
                )
                for suite in suites
            }

        if save_report:
            self._save_report(results, stage=stage, step=step)
        self._print_results(results)
        if save_report:
            print(f"Raporty: {self.report_dir / 'evaluations_v2.csv'}\n")
        return results

    def _evaluate_suite(
        self,
        policy,
        *,
        baseline_policy=None,
        suite: str,
        stage: str,
        step: int,
        seed_base: int,
        learner_mode: str,
    ) -> EvaluationResult:
        accumulator = EvaluationAccumulator()
        split_by_stage = {
            "baseline_untrained": "validation",
            "baseline_random": "validation",
            "validation": "validation",
            "final_last": "final",
            "final_best": "final",
            "manual": "manual",
        }
        if stage not in split_by_stage:
            raise ValueError(f"Brak przypisania etapu {stage!r} do panelu ziaren ewaluacji.")
        split = split_by_stage[stage]

        for tournament_index in range(self.num_tournaments):
            # Każdy turniej otrzymuje własne ziarno. Uczeń równomiernie zmienia miejsca przy stole.
            seat = tournament_index % config.NUM_PLAYERS
            learner = f"player_{seat}"

            tournament_seed = derive_seed("eval-tournament", seed_base, split, suite, tournament_index)
            rng = np.random.default_rng(derive_seed("eval-opponents", tournament_seed))

            policy_seed = derive_seed("eval-policy", tournament_seed, seat)
            torch.random.default_generator.manual_seed(policy_seed)

            opponents = self._opponents_for_tournament(suite, learner, rng)
            self.env.reset(seed=tournament_seed)

            step_count = 0
            stop_reason = "completed"
            for agent in self.env.agent_iter():
                observation, _, termination, truncation, _ = self.env.last()
                if termination or truncation:
                    self.env.step(None)
                    continue

                obs = observation["observation"]
                mask = observation["action_mask"]
                legal_actions = np.flatnonzero(mask)

                if agent == learner:
                    action = (
                        int(rng.choice(legal_actions))
                        if learner_mode == "random"
                        else self._policy_action(policy, obs, mask)
                    )
                    legal = 0 <= action < len(mask) and bool(mask[action])
                    accumulator.record_action(obs, action, legal)
                else:
                    action = self._opponent_action(
                        opponents[agent],
                        legal_actions,
                        rng,
                        baseline_policy=baseline_policy,
                        observation=obs,
                        mask=mask,  
                    )

                self.env.step(action)
                step_count += 1

                if 1.0 in self.env.finishing_positions.values():
                    stop_reason = "completed"
                    break

                if learner in self.env.finishing_positions:
                    stop_reason = "learner_eliminated"
                    break

                if config.EVAL_MAX_HANDS_PER_MATCH is not None and self.env.completed_hands >= config.EVAL_MAX_HANDS_PER_MATCH:
                    stop_reason = "hand_limit"
                    break

                if step_count >= config.EVAL_MAX_ACTIONS_PER_MATCH:
                    stop_reason = "action_limit"
                    break

            accumulator.record_tournament(
                self.env,
                learner,
                stop_reason=stop_reason,
            )

        return accumulator.finish(
            stage=stage,
            step=step,
            checkpoint=self.model_path,
            opponent_suite=suite,
            seed_base=seed_base,
            tournaments=self.num_tournaments,
            training_phase=self.training_phase,
            learner_mode=learner_mode,
            inference_mode=self.inference_mode,
        )

    @staticmethod
    def _policy_action(policy, observation: np.ndarray, mask: np.ndarray) -> int:
        return select_policy_action(policy, observation, mask)

    @staticmethod
    def _opponents_for_tournament(
        suite: str,
        learner: str,
        rng: np.random.Generator,
    ) -> dict[str, str]:
        opponents: dict[str, str] = {}
        for player_index in range(config.NUM_PLAYERS):
            player = f"player_{player_index}"
            if player == learner:
                continue
            opponents[player] = (
                str(rng.choice(PHASE1_OPPONENTS, p=PHASE1_WEIGHTS))
                if suite == "phase1_mix"
                else suite
            )
        return opponents


    @classmethod
    def _opponent_action(
        cls,
        opponent_type: str,
        legal_actions: np.ndarray,
        rng: np.random.Generator,
        *,
        baseline_policy=None,
        observation: np.ndarray | None = None,
        mask: np.ndarray | None = None,
    ) -> int:
        if opponent_type == "baseline":
            if baseline_policy is None or observation is None or mask is None:
                raise ValueError("Brak polityki bazowej lub obserwacji do wykonania ruchu baseline.")
            return cls._policy_action(baseline_policy, observation, mask)
        
        if opponent_type == "passive":
            if schema.ACTION_CHECK_CALL in legal_actions:
                return schema.ACTION_CHECK_CALL
            if schema.ACTION_FOLD in legal_actions:
                return schema.ACTION_FOLD
            return int(legal_actions[0])

        if opponent_type == "mixed":
            legal_weights = MIXED_ACTION_WEIGHTS[legal_actions]
            probabilities = legal_weights / legal_weights.sum()
            return int(rng.choice(legal_actions, p=probabilities))

        if opponent_type == "random":
            return int(rng.choice(legal_actions))

        raise ValueError(f"Nieznany typ przeciwnika: {opponent_type}")

    def _save_report(
        self,
        results: dict[str, EvaluationResult],
        *,
        stage: str,
        step: int,
    ) -> None:
        self.report_dir.mkdir(parents=True, exist_ok=True)
        # Druga wersja raportu rozróżnia prawidłowe zakończenie po limicie
        # rozdań od awaryjnego limitu akcji. Nie dopisujemy nowych kolumn do
        # starego CSV, bo powstałby plik z niezgodnym nagłówkiem.
        csv_path = self.report_dir / "evaluations_v3.csv"
        rows = [result.csv_row() for result in results.values()]
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

        # JSON zachowuje szczegółowe rozkłady ulic i kategorii układu, których
        # nie warto rozpychać na dziesiątki kolumn w głównym pliku CSV.
        result_mode = next(iter(results.values())).inference_mode
        report_name = f"{stage}_step_{step:09d}_{result_mode}"

        json_path = self.report_dir / f"{report_name}.json"
        with json_path.open("w", encoding="utf-8") as json_file:
            json.dump(
                {suite: asdict(result) for suite, result in results.items()},
                json_file,
                ensure_ascii=False,
                indent=2,
            )

        summary = summarize_evaluation(results, tuple(results))

        summary_payload = {
            "stage": stage,
            "step": step,
            "algorithm": self.algorithm_name,
            "training_phase": self.training_phase,
            "learner_mode": next(iter(results.values())).learner_mode,
            "inference_mode": next(iter(results.values())).inference_mode,
            "evaluation_device": self.device,
            "deterministic_algorithms": config.EVAL_DETERMINISTIC_ALGORITHMS,
            "suites": list(results),
            "reward_mode": config.REWARD_MODE,
            "placement_reward_weight": config.PLACEMENT_REWARD_WEIGHT,
            "selection_metric": config.CHECKPOINT_SELECTION_METRIC,
            **asdict(summary),
        }

        summary_path = self.report_dir / f"{report_name}_summary.json"

        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(summary_payload, file, ensure_ascii=False, indent=2, allow_nan=False)

    @staticmethod
    def _print_results(results: dict[str, EvaluationResult]) -> None:
        print("\n=== WYNIKI EWALUACJI ===")

        for suite, result in results.items():
            nps = f"{result.normalized_placement_score:.4f}" if result.normalized_placement_score is not None else "n/d"
            win_rate = f"{result.tournament_win_rate:.1%}" if result.tournament_win_rate is not None else "n/d"
            bb_per_100 = f"{result.bb_per_100:.2f}" if result.bb_per_100 is not None else "n/d"
            average_finish = f"{result.average_finish:.2f}" if result.average_finish is not None else "n/d"
            resolution_rate = f"{result.outcome_resolution_rate:.1%}" if result.outcome_resolution_rate is not None else "n/d"

            print(
                f"NPS {nps} | "
                f"{suite:12s} | {bb_per_100:>8} bb/100 | "
                f"WR {win_rate} | AVG place {average_finish} | "
                f"W/L {result.tournament_wins}/{result.tournament_losses} | "
                f"resolved {result.resolved_tournaments}/{result.tournaments} ({resolution_rate}) | "
                f"completed {result.completed_tournaments}/{result.tournaments} | "
                f"hands {result.hands} | decisions {result.decisions}"
            )

        if results:
            summary = summarize_evaluation(results, tuple(results))

            if summary.macro_nps is not None:
                print(
                    f"\nMacro-NPS: {summary.macro_nps:.4f} | "
                    f"Worst-case NPS: {summary.worst_case_nps:.4f} | "
                    f"NPS SD: {summary.nps_std:.4f} | "
                    f"Resolved: {summary.resolved_tournaments}/{summary.total_tournaments}"
                )

            if not summary.complete:
                print("[UWAGA] Panel zawiera nierozstrzygnięte wyniki.")

        print()
