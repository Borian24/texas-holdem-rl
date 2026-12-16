"""Legalność, odtwarzalność i wznowienie decyzji zamrożonych rywali (#86)."""

from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
import torch

import config
from models import MaskedActor, PokerFeatureExtractor
from tianshou.utils.net.discrete import ImplicitQuantileNetwork
from training.historical_inference import historical_inference_settings, select_historical_action
from training.learner_environment import PokerLearnerEnv


class HistoricalInferenceTests(unittest.TestCase):
    def make_env(self, algorithm):
        with patch.object(config, "TRAINING_PHASE", 2):
            env = PokerLearnerEnv(algo_name=algorithm, initial_seed=42)
        self.addCleanup(env.close)
        return env

    def test_masked_greedy_and_seeded_sampling(self):
        scores = torch.tensor([100., 2., 2., 90., 2.])
        mask = [0, 1, 1, 0, 1]
        rng = torch.Generator()
        evaluation_choice = scores.masked_fill(~torch.tensor(mask, dtype=torch.bool), -torch.inf)
        for algorithm in ("dqn", "iqn"):
            settings = historical_inference_settings(algorithm)
            self.assertEqual(settings["mode"], "greedy")
            self.assertEqual(
                select_historical_action(scores, mask, settings, rng), evaluation_choice.argmax().item()
            )
        for algorithm in ("ppo", "sac", "iqn"):
            settings = historical_inference_settings(algorithm, legacy=True)
            with self.subTest(algorithm=algorithm):
                rng.manual_seed(123)
                first = [select_historical_action(scores, mask, settings, rng) for _ in range(24)]
                rng.manual_seed(123)
                second = [select_historical_action(scores, mask, settings, rng) for _ in range(24)]
                self.assertEqual(first, second)
                self.assertEqual(set(first), {1, 2, 4})

    def test_saved_settings_override_new_defaults_and_restore_rng(self):
        env = self.make_env("ppo")
        # Stały wektor pozwala odróżnić odtworzenie próbkowania od argmax.
        class ConstantActor(MaskedActor):
            def forward(self, obs):
                return torch.zeros((1, config.ACTION_SPACE)), None

        actor = ConstantActor()
        env.new_historical_model_weights = actor.state_dict()
        env._historical_rng.manual_seed(123)
        before = env.historical_pool_state
        with patch.dict(config.HISTORICAL_INFERENCE_MODES, ppo="deterministic"):
            resumed = self.make_env("ppo")
            resumed.historical_pool_state = before
        self.assertEqual(resumed.historical_inference_metadata["mode"], "stochastic")
        self.assertEqual(resumed.historical_inference_metadata["policy_ids"], [0])
        obs = np.zeros(config.OBSERVATION_SIZE, dtype=np.float32)
        mask = np.array([0, 1, 1, 1, 0], dtype=np.int8)
        expected = [env._get_nn_action(actor, obs, mask) for _ in range(12)]
        self.assertGreater(len(set(expected)), 1)
        self.assertEqual(expected, [resumed._get_nn_action(actor, obs, mask) for _ in range(12)])

    def test_iqn_restores_legacy_mode_and_isolates_quantile_sampling(self):
        env = self.make_env("iqn")
        model = ImplicitQuantileNetwork(
            preprocess_net=PokerFeatureExtractor(state_shape=config.OBSERVATION_SIZE),
            action_shape=config.ACTION_SPACE,
            num_cosines=config.IQN_NUM_COSINES,
        )
        model.eval()
        legacy = BytesIO()
        torch.save({"members": [(0, model.state_dict())], "next_id": 1}, legacy)
        env.historical_pool_state = legacy.getvalue()
        self.assertEqual(env.historical_inference_metadata["mode"], "stochastic")
        self.assertEqual(env.historical_inference_metadata["temperature"], 0.01)

        obs = np.zeros(config.OBSERVATION_SIZE, dtype=np.float32)
        mask = np.array([0, 1, 1, 0, 1], dtype=np.int8)
        env._historical_rng.manual_seed(321)
        before = torch.random.get_rng_state()
        expected = [env._get_nn_action(model, obs, mask) for _ in range(4)]
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        env._historical_rng.manual_seed(321)
        self.assertEqual(expected, [env._get_nn_action(model, obs, mask) for _ in range(4)])
        self.assertLessEqual(set(expected), {1, 2, 4})
