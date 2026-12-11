"""Jednoagentowy widok turnieju używany wyłącznie do treningu DQN i PPO.

Podstawowe środowisko jest środowiskiem AEC: jeden krok oznacza jeden ruch
przy stole, niezależnie od tego, który gracz go wykonuje. To jest właściwy
interfejs do rozgrywania i ewaluacji pokera, ale nie do uczenia pojedynczego
DQN. Replay buffer DQN musi łączyć decyzję ucznia z jego kolejną decyzją, a
nie z obserwacją przeciwnika, który wykonuje następny ruch.

Ta nakładka pozostawia całą mechanikę pokera w ``TexasHoldemTournament``.
Wewnątrz wykonuje ruch ucznia oraz wszystkie następujące po nim ruchy botów.
Na zewnątrz zwraca sterowanie dopiero wtedy, gdy ponownie rusza się uczeń lub
gdy jego epizod się zakończy. Dzięki temu każda próbka ma poprawną postać:

    obserwacja ucznia -> akcja ucznia -> jego nagroda -> obserwacja ucznia
"""

from __future__ import annotations

from collections.abc import Mapping

import gymnasium as gym
import numpy as np
import torch

import config
from environment import TexasHoldemTournament
from models import MaskedActor, PokerFeatureExtractor
from tianshou.utils.net.discrete import ImplicitQuantileNetwork
import torch.nn as nn
from io import BytesIO
from seeding import derive_seed



# Korzystamy z tego samego rozkładu co ewaluator. Przeciwnik Mixed nie może
# zmieniać charakteru tylko dlatego, że został uruchomiony inną ścieżką kodu.
MIXED_ACTION_WEIGHTS = np.asarray(
    config.MIXED_ACTION_WEIGHTS,
    dtype=np.float64,
)


class PokerLearnerEnv(gym.Env):
    """Pokaż kolektorowi wyłącznie kolejne decyzje jednego ucznia.

    Przeciwnicy są częścią środowiska, a nie osobnymi algorytmami uczonymi
    przez ten sam replay buffer. Ich osobowości losujemy niezależnie na
    początku każdego turnieju i zachowujemy aż do końca tego turnieju.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        learner: str = "player_0",
        opponent_weights: Mapping[str, float] | None = None,
        initial_seed: int | None = None,
        algo_name: str = "ppo",
    ) -> None:
        super().__init__()
        self.learner = learner
        self.algo_name = algo_name
        self.poker_env = TexasHoldemTournament(
            num_players=config.NUM_PLAYERS,
            starting_chips=config.STARTING_CHIPS,
        )

        if learner not in self.poker_env.possible_agents:
            raise ValueError(f"Nieznany uczący się gracz: {learner!r}")

        if config.TRAINING_PHASE == 1:
            weights = dict(opponent_weights or config.PHASE1_OPPONENT_WEIGHTS)
            supported = {"random", "passive", "mixed"}
        elif config.TRAINING_PHASE == 2:
            weights = dict(opponent_weights or config.PHASE2_OPPONENT_WEIGHTS)
            supported = {"historical_self"}
        else:
            raise ValueError(f"Nieobsługiwana faza: {config.TRAINING_PHASE}")

        if set(weights) != supported:
            raise ValueError(f"Faza {config.TRAINING_PHASE} wymaga dokładnie wag: {supported}")
        
        if any(value < 0 for value in weights.values()) or not np.isclose(sum(weights.values()), 1.0):
            raise ValueError("Wagi przeciwników muszą być nieujemne i sumować się do 1")

        self._opponent_names = tuple(weights)
        self._opponent_probabilities = np.asarray(
            tuple(weights.values()),
            dtype=np.float64,
        )
        self._rng = np.random.default_rng()
        self._initial_seed = initial_seed
        self._episode_number = 0
        self.opponent_styles: dict[str, str] = {}
        self.total_table_actions = 0

        # Pamięć dla modeli Self-Play ---

        self.historical_models: list[tuple[int, nn.Module]] = []
        self.next_historical_model_id = 0
        self.historical_opponents: dict[str, tuple[int, nn.Module]] = {}

        self.max_historical = getattr(config, "PHASE2_MAX_HISTORICAL_MODELS", 100)

        # Tianshou rozpoznaje maskowanie akcji po nazwach ``obs`` i ``mask``.
        # Wektor pozostaje dokładnie tym samym 222-elementowym wektorem, który
        # zwraca środowisko pokerowe; zmienia się tylko nazwa pól adaptera.
        self.observation_space = gym.spaces.Dict(
            {
                "obs": self.poker_env.observation_space(learner),
                "mask": gym.spaces.MultiBinary(config.ACTION_SPACE),
            }
        )
        self.action_space = gym.spaces.Discrete(config.ACTION_SPACE)

    @property
    def tournament_seed_state(self) -> dict:
        return {"initial_seed": self._initial_seed, "next_episode_number": self._episode_number}

    @property
    def next_episode_number(self) -> int:
        return self._episode_number

    @next_episode_number.setter
    def next_episode_number(self, value: int) -> None:
        self._episode_number = value

    # --- METODY DLA SELF-PLAY ---

    def _build_historical_model(self, model_state_dict: dict) -> nn.Module:
        if self.algo_name == "iqn":
            feature_net = PokerFeatureExtractor(state_shape=config.OBSERVATION_SIZE).to("cpu")
            model = ImplicitQuantileNetwork(
                preprocess_net=feature_net,
                action_shape=config.ACTION_SPACE,
                num_cosines=config.IQN_NUM_COSINES,
            ).to("cpu")
        else:
            model = MaskedActor().to("cpu")

        model.load_state_dict(model_state_dict, strict=True)
        model.eval()
        return model

    @property
    def new_historical_model_weights(self) -> dict | None:
        return None

    @new_historical_model_weights.setter
    def new_historical_model_weights(self, model_state_dict: dict) -> None:
        model = self._build_historical_model(model_state_dict)
        
        self.historical_models.append((self.next_historical_model_id, model))
        self.next_historical_model_id += 1

        if len(self.historical_models) > self.max_historical:
            idx_to_remove = self._rng.integers(len(self.historical_models))
            self.historical_models.pop(idx_to_remove)


    @property
    def historical_pool_state(self) -> bytes:
        members = [(model_id, model.state_dict()) for model_id, model in self.historical_models]
        state = {"members": members, "next_id": self.next_historical_model_id}

        with BytesIO() as buffer:
            torch.save(state, buffer)
            return buffer.getvalue()

    @historical_pool_state.setter
    def historical_pool_state(self, data: bytes) -> None:
        with BytesIO(data) as buffer:
            state = torch.load(buffer, map_location="cpu", weights_only=True)

        members = state["members"]
        next_id = state["next_id"]
        ids = [model_id for model_id, _ in members]

        if not members or len(members) > self.max_historical:
            raise ValueError("Rozmiar zapisanej puli historycznej jest niezgodny z konfiguracją.")
        if len(set(ids)) != len(ids) or min(ids) < 0 or next_id <= max(ids):
            raise ValueError("Checkpoint zawiera niepoprawne identyfikatory modeli historycznych.")

        restored = [(model_id, self._build_historical_model(weights)) for model_id, weights in members]
        self.historical_models = restored
        self.next_historical_model_id = next_id
    

    def _get_nn_action(self, model: nn.Module, obs: np.ndarray, mask: np.ndarray) -> int:
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
            
            if self.algo_name == "iqn":
                # Kształt out to (batch, action_dim, sample_size), np. (1, 5, 32)
                (out, _), _ = model(obs_tensor, sample_size=config.IQN_SAMPLE_SIZE)
                logits = out.mean(dim=2) # Uśredniamy kwantyle, żeby dostać Q-values
                
                temperature = 0.01
                logits = logits / temperature
            else:
                # Dla PPO i SAC model od razu zwraca poprawne, znormalizowane logity
                logits, _ = model(obs_tensor)
                
            # Maskowanie niedozwolonych akcji
            logits = torch.where(mask_tensor, logits, torch.tensor(-1e9))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample().item()
            
        return int(action)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[str, np.ndarray], dict]:
        """Rozpocznij turniej i dojdź do pierwszej decyzji ucznia."""
        # Kolektor zwykle wywołuje reset bez seedu. Dla nazwanego eksperymentu
        # wyprowadzamy wtedy kolejny, deterministyczny seed dla każdego turnieju.
        effective_seed = seed
        if effective_seed is None and self._initial_seed is not None:
            effective_seed = derive_seed("worker-tournament", self._initial_seed, self._episode_number)
        self._episode_number += 1

        super().reset(seed=effective_seed)
        if effective_seed is not None:
            # Jeden generator steruje doborem osobowości i losowymi decyzjami
            # botów. Jawny seed daje powtarzalny test; trening bez seedu nadal
            # korzysta z niezależnej entropii w każdym procesie środowiska.
            self._rng = np.random.default_rng(derive_seed("worker-opponents", effective_seed))

        self.poker_env.reset(seed=effective_seed, options=options)
        self.total_table_actions = 0
        self.opponent_styles = {
            agent: str(
                self._rng.choice(
                    self._opponent_names,
                    p=self._opponent_probabilities,
                )
            )
            for agent in self.poker_env.possible_agents
            if agent != self.learner
        }

        self.historical_opponents.clear()
        for agent, style in self.opponent_styles.items():
            if style == "historical_self":
                if not self.historical_models:
                    raise RuntimeError(f"Nie można przypisać modelu graczowi {agent}: pula historyczna jest pusta.")
                index = self._rng.integers(len(self.historical_models))
                self.historical_opponents[agent] = self.historical_models[index]

        # Button może sprawić, że pierwszy ruch turnieju należy do bota.
        # Te ruchy nie są osobnymi próbkami DQN, dlatego rozgrywamy je przed
        # zwróceniem pierwszej obserwacji kolektorowi.
        _, opening_actions = self._play_opponents_until_learner()
        return self._learner_observation(), self._info(
            table_actions_this_step=opening_actions
        )

    def step(
        self,
        action: int,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        """Wykonaj jedną decyzję DQN i całą odpowiedź pozostałych graczy."""
        if self._learner_finished():
            raise RuntimeError("Wywołano step() po zakończeniu epizodu ucznia")
        if self.poker_env.agent_selection != self.learner:
            raise RuntimeError(
                "Nakładka DQN oddała sterowanie, mimo że nie rusza się uczeń"
            )

        current = self.poker_env.observe(self.learner)
        action = int(action)
        if not 0 <= action < config.ACTION_SPACE:
            raise ValueError(f"Akcja DQN jest poza zakresem: {action}")
        if not current["action_mask"][action]:
            # Nie zamieniamy błędnej akcji po cichu na fold. Taki fallback
            # fałszowałby replay buffer: zapisana akcja różniłaby się od tej,
            # którą naprawdę wykonało środowisko.
            raise ValueError(f"DQN wybrał niedozwoloną akcję: {action}")

        reward = self._step_underlying(action)
        opponent_reward, opponent_actions = self._play_opponents_until_learner()
        reward += opponent_reward
        table_actions_this_step = 1 + opponent_actions

        terminated = bool(self.poker_env.terminations.get(self.learner, False))
        truncated = bool(self.poker_env.truncations.get(self.learner, False))
        return (
            self._learner_observation(),
            float(reward),
            terminated,
            truncated,
            self._info(table_actions_this_step=table_actions_this_step),
        )

    def _play_opponents_until_learner(self) -> tuple[float, int]:
        """Rozgrywaj stół do następnej decyzji ucznia i sumuj jego nagrody."""
        learner_reward = 0.0
        action_count = 0

        while not self._learner_finished():
            selected = self.poker_env.agent_selection
            _, _, terminated, truncated, _ = self.poker_env.last()

            if selected == self.learner and not terminated and not truncated:
                break

            if terminated or truncated:
                # PettingZoo wymaga osobnego martwego kroku dla wyeliminowanego
                # gracza. Nie jest to akcja pokerowa, więc nie zwiększa licznika.
                self.poker_env.step(None)
                learner_reward += float(self.poker_env.rewards.get(self.learner, 0.0))
                continue

            observation = self.poker_env.observe(selected)
            opponent_action = self._choose_opponent_action(
                selected,
                observation["observation"],
                observation["action_mask"],
            )
            learner_reward += self._step_underlying(opponent_action)
            action_count += 1

        return learner_reward, action_count

    def _step_underlying(self, action: int) -> float:
        """Wykonaj ruch stołu i pobierz natychmiastową nagrodę ucznia."""
        self.poker_env.step(action)
        self.total_table_actions += 1
        # Nagroda może pojawić się po ruchu dowolnego gracza kończącym rozdanie.
        # Odczytujemy ją bezpośrednio po każdym ruchu, zanim kolejny krok AEC ją
        # wyczyści, i przypisujemy do decyzji ucznia rozpoczynającej ten odcinek.
        return float(self.poker_env.rewards.get(self.learner, 0.0))

    def _choose_opponent_action(self, agent: str,obs: np.ndarray, mask: np.ndarray) -> int:
        """Wybierz legalny ruch zgodnie ze stałą osobowością przeciwnika."""
        legal_actions = np.flatnonzero(mask)
        if not len(legal_actions):
            raise RuntimeError(f"Aktywny przeciwnik {agent} nie ma legalnej akcji")

        style = self.opponent_styles[agent]

        # --- Obsługa sieci neuronowych ---
        if style == "historical_self":
            _, model = self.historical_opponents[agent]
            return self._get_nn_action(model, obs, mask)

        if style == "passive":
            # Check/call zachowuje pasywny charakter i jest preferowany zawsze,
            # gdy silnik pokera dopuszcza tę akcję.
            if 1 in legal_actions:
                return 1
            if 0 in legal_actions:
                return 0
            return int(legal_actions[0])

        if style == "mixed":
            legal_weights = MIXED_ACTION_WEIGHTS * np.asarray(mask, dtype=np.float64)
            probabilities = legal_weights / legal_weights.sum()
            return int(self._rng.choice(config.ACTION_SPACE, p=probabilities))

        if style == "random":
            return int(self._rng.choice(legal_actions))

        raise RuntimeError(f"Nieobsługiwana osobowość przeciwnika: {style!r}")

    def _learner_finished(self) -> bool:
        return bool(
            self.poker_env.terminations.get(self.learner, False)
            or self.poker_env.truncations.get(self.learner, False)
        )

    def _learner_observation(self) -> dict[str, np.ndarray]:
        raw = self.poker_env.observe(self.learner)
        return {
            "obs": raw["observation"],
            "mask": raw["action_mask"].astype(np.int8, copy=False),
        }

    def _info(self, *, table_actions_this_step: int) -> dict:
        """Dołącz liczniki pozwalające odróżnić decyzje od ruchów stołu."""
        return {
            "learner_id": self.learner,
            "table_actions_this_step": table_actions_this_step,
            "total_table_actions": self.total_table_actions,
            "completed_hands": self.poker_env.completed_hands,
        }

    def close(self) -> None:
        self.poker_env.close()


def make_learner_env(initial_seed: int | None = None, algo_name: str = "ppo") -> PokerLearnerEnv:
    return PokerLearnerEnv(initial_seed=initial_seed, algo_name=algo_name)
