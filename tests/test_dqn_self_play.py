"""Krótki przebieg fazy 2 DQN z rzeczywistym kolektorem i gradientami (#76)."""

import unittest
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.env import DummyVectorEnv

import config
from models import MaskedActor
from experiment_provenance import file_sha256
from training import train_dqn
from training.historical_weight_store import HISTORICAL_WEIGHTS_DIR, load_historical_pools
from training.learner_environment import make_learner_env


class DQNSelfPlayTests(unittest.TestCase):
    def test_self_play_updates_weights_and_resumes_with_the_same_baseline(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)

        def env_factory():
            return make_learner_env(123, "dqn")

        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), patch.multiple(
            config,
            TRAINING_PHASE=2,
            EVAL_ROTATION_SCHEME="shared_seed",
            DQN_BUFFER_WARMUP=7,
            DQN_BUFFER_SIZE=64,
            DQN_BATCH_SIZE=4,
            DQN_COLLECTION_STEPS=4,
            DQN_FULL_STATE_INTERVAL_DECISIONS=8,
            EVAL_SMOKE_TOURNAMENTS=1,
            EVAL_TOURNAMENTS_PER_SUITE=1,
            FINAL_EVAL_TOURNAMENTS_PER_SUITE=1,
            EVAL_NUM_WORKERS=1,
            EVAL_MAX_HANDS_PER_MATCH=10,
            VALIDATION_SUITES=("baseline",),
            FINAL_EVAL_SUITES=("baseline",),
        ), patch("training.base_trainer.SubprocVectorEnv", DummyVectorEnv), patch(
            "training.base_trainer.ensure_output_directories"
        ), patch.object(
            train_dqn, "tensorboard_run_dir", side_effect=lambda algo, run: Path(tmp) / "logs" / run
        ):
            root = Path(tmp)
            torch.manual_seed(7)
            env = env_factory()
            self.addCleanup(env.close)
            policy = DiscreteQLearningPolicy(
                model=MaskedActor(), action_space=env.action_space,
                observation_space=env.observation_space,
            )
            source = root / "phase1.pth"
            torch.save(policy.state_dict(), source)

            def train(folder, *, interrupt=False, **kwargs):
                trainer = train_dqn.DQNPokerTrainer(
                    algo_name="dqn", training_phase=2, evaluator_class=train_dqn.DQNEvaluator,
                    num_train_envs=2, num_test_envs=1, max_epochs=1, steps_per_epoch=8,
                    evaluation_interval_steps=8, env_factory=env_factory,
                    checkpoint_dir=root / folder, run_name=folder, **kwargs,
                )
                trainer.run_seed = 123
                try:
                    if interrupt:
                        run = train_dqn.OffPolicyTrainer.run

                        def interrupt_after_training(runtime):
                            run(runtime)
                            raise KeyboardInterrupt

                        with patch.object(train_dqn.OffPolicyTrainer, "run", interrupt_after_training):
                            trainer.setup_and_train()
                    else:
                        trainer.setup_and_train()
                finally:
                    trainer.train_envs.close()
                    trainer.test_envs.close()
                    trainer.env.close()
                state_name = "training_state_latest.pth" if interrupt else "training_state_final.pth"
                return trainer.checkpoint_dir / state_name

            initial = train("phase2", interrupt=True, baseline_model_path=source)
            state = torch.load(initial, weights_only=True)
            self.assertEqual(state["completed_env_steps"], 8)
            self.assertEqual(state["historical_schedule"], {"interval": 8, "next_step": 16})
            self.assertEqual(state["evaluation_schedule"], {"interval": 8, "next_step": 8})
            session = state["training_session"]
            self.assertEqual(session["effective_training"]["new_decisions"], 8)
            self.assertEqual(session["configuration"]["DQN_BUFFER_WARMUP"], 7)
            session_path = initial.parent / "training_sessions" / f'{session["session_id"]}.json'
            self.assertEqual(json.loads(session_path.read_text())["session_warmup_decisions"], 8)
            self.assertEqual(session["launch_mode"], "phase_transfer")
            self.assertEqual(session["source_checkpoint"]["sha256"], file_sha256(source))
            self.assertIsNone(session["source_checkpoint"]["step"])
            # Kolektor wykonuje kroki parami, więc prośba o 7 daje 8 decyzji.
            self.assertEqual(state["decision_budget"], {
                "training_decisions": 8, "warmup_decisions": 8,
                "total_decisions": 16, "recorded_warmup_decisions": 8,
            })
            self.assertGreater(state["algorithm_iteration"], 0)
            final_weights = torch.load(initial.with_name("interrupted.pth"), weights_only=True)
            self.assertTrue(any(
                not torch.equal(value, final_weights[name])
                for name, value in policy.state_dict().items()
            ))
            pools = load_historical_pools(
                initial.parent / HISTORICAL_WEIGHTS_DIR, state["historical_pools"],
            )
            for group in ("train", "test"):
                members = torch.load(BytesIO(pools[group][0]), weights_only=True)["members"]
                self.assertEqual([model_id for model_id, _ in members], [0, 1])
                torch.testing.assert_close(members[0][1], policy.model.state_dict())
                torch.testing.assert_close(members[1][1], {
                    name.removeprefix("model."): tensor for name, tensor in final_weights.items()
                    if name.startswith("model.")
                })

            # Pełne wznowienie nie potrzebuje oryginalnego pliku fazy 1,
            # jeśli razem ze stanem zachowaliśmy zamrożony baseline.
            source.unlink()
            different_weight = config.PLACEMENT_REWARD_WEIGHT + 1
            with patch.object(config, "PLACEMENT_REWARD_WEIGHT", different_weight):
                with self.assertRaisesRegex(ValueError, "placement_reward_weight"):
                    train("incompatible", resume_path=initial)
            self.assertEqual(state["validation_settings"]["MIXED_ACTION_WEIGHTS"], config.MIXED_ACTION_WEIGHTS)
            with patch.object(config, "MIXED_ACTION_WEIGHTS", (0.50, 0.35, 0.08, 0.05, 0.02)):
                with self.assertRaisesRegex(ValueError, "MIXED_ACTION_WEIGHTS"):
                    train("incompatible_mixed", resume_path=initial)
            self.assertEqual(state["action_sizing_version"], config.ACTION_SIZING_VERSION)
            with patch.object(config, "ACTION_SIZING_VERSION", config.ACTION_SIZING_VERSION + 1):
                with self.assertRaisesRegex(ValueError, "action_sizing_version"):
                    train("incompatible_sizing", resume_path=initial)
            self.assertEqual(state["validation_rotation_scheme"], "shared_seed")
            with patch.object(config, "EVAL_ROTATION_SCHEME", "independent"):
                resumed = train("resumed", resume_path=initial)
            resumed_state = torch.load(resumed, weights_only=True)
            self.assertEqual(resumed_state["completed_env_steps"], 16)
            self.assertEqual(resumed_state["historical_schedule"], {"interval": 8, "next_step": 24})
            self.assertEqual(resumed_state["evaluation_schedule"], {"interval": 8, "next_step": 24})
            self.assertEqual(resumed_state["validation_rotation_scheme"], "shared_seed")
            resumed_session = resumed_state["training_session"]
            self.assertEqual(resumed_session["run_id"], session["run_id"])
            self.assertNotEqual(resumed_session["session_id"], session["session_id"])
            self.assertEqual(resumed_session["previous_session_id"], session["session_id"])
            self.assertEqual(resumed_session["launch_mode"], "full_resume")
            self.assertEqual(resumed_session["session_warmup_decisions"], 8)
            self.assertEqual(resumed_session["source_checkpoint"], {
                "path": str(initial), "sha256": file_sha256(initial),
                "step": 8, "step_origin": "checkpoint",
            })
            self.assertEqual(resumed_state["decision_budget"], {
                "training_decisions": 16, "warmup_decisions": 16,
                "total_decisions": 32, "recorded_warmup_decisions": 16,
            })
            self.assertGreater(resumed_state["algorithm_iteration"], state["algorithm_iteration"])
            self.assertEqual(resumed_state["baseline_sha256"], state["baseline_sha256"])
            self.assertEqual(
                resumed.with_name("baseline.pth").read_bytes(),
                initial.with_name("baseline.pth").read_bytes(),
            )
            resumed_pools = load_historical_pools(
                resumed.parent / HISTORICAL_WEIGHTS_DIR, resumed_state["historical_pools"],
            )
            for group in ("train", "test"):
                members = torch.load(BytesIO(resumed_pools[group][0]), weights_only=True)["members"]
                self.assertEqual([model_id for model_id, _ in members], [0, 1, 2])
                torch.testing.assert_close(members[0][1], policy.model.state_dict())
