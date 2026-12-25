"""Stała baza fazy 2 (#68). Testy zatrzymują inicjalizację przed kolektorem."""

import json
from io import BytesIO
import tempfile
import unittest
from types import SimpleNamespace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

import config
from tianshou.env import DummyVectorEnv

from training import train_dqn, train_ppo, train_iqn, train_sac
from training.base_trainer import BasePokerTrainer
from training.learner_environment import make_learner_env


class BeforeCollection(Exception):
    pass


class Phase2BaselineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def initialize(self, module, trainer_class, algo, evaluator, phase, folder, **kwargs):
        # Prawdziwe sieci i zapis stanu, ale bez procesów potomnych, rozdań i gradientów.
        with patch("training.base_trainer.SubprocVectorEnv", DummyVectorEnv), \
                patch("training.base_trainer.ensure_output_directories"):
            trainer = trainer_class(
                algo_name=evaluator.algorithm_name, training_phase=phase,
                evaluator_class=evaluator, num_train_envs=1, num_test_envs=1,
                max_epochs=1, steps_per_epoch=1, checkpoint_dir=folder,
                env_factory=lambda: make_learner_env(123, evaluator.algorithm_name), **kwargs,
            )
        trainer.run_seed = 123
        self.addCleanup(trainer.train_envs.close)
        self.addCleanup(trainer.test_envs.close)
        instances = []
        factory = getattr(module, algo)

        def create(**params):
            instances.append(factory(**params))
            return instances[-1]

        with patch.object(module, algo, create), \
                patch.object(module, "VectorReplayBuffer", side_effect=BeforeCollection), \
                self.assertRaises(BeforeCollection):
            trainer.setup_and_train()
        return trainer, instances[0]

    def test_resume_uses_frozen_opponent_and_preserves_learner(self):
        for spec in (
            (train_ppo, train_ppo.PPOPokerTrainer, "PPO", train_ppo.PPOEvaluator),
            (train_iqn, train_iqn.IQNPokerTrainer, "IQN", train_iqn.IQNEvaluator),
            (train_sac, train_sac.SACPokerTrainer, "DiscreteSAC", train_sac.SACEvaluator),
        ):
            with self.subTest(algo=spec[2]), torch.random.fork_rng(devices=[]):
                root = self.root / spec[2]
                _, initial = self.initialize(*spec, 1, root / "phase1")
                source = root / "phase1" / "best.pth"
                torch.save(initial.policy.state_dict(), source)
                trainer, model = self.initialize(*spec, 2, root / "phase2", base_model_path=source)
                baseline = root / "phase2" / "baseline.pth"
                self.assertEqual(trainer.baseline_model_path, baseline)
                digest = sha256(baseline.read_bytes()).hexdigest()
                candidate = root / "phase2" / "step_000000250.pth"
                torch.save(model.policy.state_dict(), candidate)
                results = {suite: SimpleNamespace(
                    tournaments=1, resolved_tournaments=1, normalized_placement_score=0.4, step=250,
                ) for suite in config.VALIDATION_SUITES}
                trainer._update_best_checkpoint(results, candidate)
                winning_digest = sha256(candidate.read_bytes()).hexdigest()
                # Uczeń ma się różnić od bazy, żeby wykryć nadpisanie jego wag.
                with torch.no_grad():
                    next(model.policy.parameters()).add_(1)
                checkpoint = root / "phase2" / "training_state_latest.pth"
                trainer.save_training_checkpoint(model, 500, checkpoint, best_validation_score=0.4)
                payload = torch.load(checkpoint, weights_only=True)
                self.assertEqual(payload["baseline_sha256"], digest)
                if trainer.algo_name == "ppo":
                    self.assertEqual(payload["decision_budget"], {
                        "training_decisions": 500, "warmup_decisions": 0,
                        "total_decisions": 500, "recorded_warmup_decisions": 0,
                    })
                for group in ("train", "test"):
                    metadata = payload["historical_inference"][group][0]
                    self.assertEqual(metadata["algorithm"], trainer.algo_name)
                    self.assertEqual(metadata["policy_ids"], [0])
                    self.assertEqual(metadata["mode"], trainer.train_envs.get_env_attr(
                        "historical_inference_metadata"
                    )[0]["mode"])
                # Powtórne wskazanie oryginału musi dać ten sam odcisk,
                # także gdy plik fazy 1 miał inną nazwę niż baseline.pth.
                self.initialize(*spec, 2, root / "phase2", resume_path=checkpoint, base_model_path=source)
                source.unlink()
                (root / "phase2" / "best.pth").unlink()
                (root / "phase2" / "best_origin.json").unlink()
                (root / "resumed").mkdir()
                (root / "resumed" / "best.pth").write_bytes(b"stale weights")
                resumed, learner = self.initialize(*spec, 2, root / "resumed", resume_path=checkpoint)
                self.assertEqual(resumed.starting_step, 500)
                self.assertEqual(resumed.baseline_model_path, root / "resumed" / "baseline.pth")
                self.assertEqual(resumed.baseline_model_path.read_bytes(), baseline.read_bytes())
                torch.testing.assert_close(learner.policy.state_dict(), model.policy.state_dict())
                opponent = spec[3](model_path=resumed.baseline_model_path).load_policy()
                torch.testing.assert_close(opponent.state_dict(), initial.policy.state_dict())
                self.assertAlmostEqual(resumed.best_validation_score, 0.4)
                self.assertEqual(sha256((resumed.checkpoint_dir / "best.pth").read_bytes()).hexdigest(), winning_digest)
                with patch.object(spec[3], "evaluate", autospec=True, return_value={}) as evaluate:
                    resumed.run_final_evaluation(learner_policy=learner.policy, env_step=500)
                self.assertEqual([c.kwargs["stage"] for c in evaluate.call_args_list],
                                 ["final_last", "final_best"])
                best_evaluator = evaluate.call_args_list[-1].args[0]
                self.assertEqual(best_evaluator.model_step, 250)
                self.assertEqual(best_evaluator.model_origin_sha256, winning_digest)
                for call in evaluate.call_args_list:
                    self.assertEqual(call.args[0].baseline_model_path, resumed.baseline_model_path)
                    self.assertEqual(call.kwargs["suites"].count("baseline"), 1)

    def test_weights_only_resume_seeds_history_with_learner_for_all_algorithms(self):
        for module, trainer_class, algo, evaluator, base_argument, network_name in (
            (train_dqn, train_dqn.DQNPokerTrainer, "DQN", train_dqn.DQNEvaluator, "baseline_model_path", "model"),
            (train_ppo, train_ppo.PPOPokerTrainer, "PPO", train_ppo.PPOEvaluator, "base_model_path", "actor"),
            (train_iqn, train_iqn.IQNPokerTrainer, "IQN", train_iqn.IQNEvaluator, "base_model_path", "model"),
            (train_sac, train_sac.SACPokerTrainer, "DiscreteSAC", train_sac.SACEvaluator, "base_model_path", "actor"),
        ):
            with self.subTest(algo=algo), torch.random.fork_rng(devices=[]):
                root = self.root / algo
                spec = (module, trainer_class, algo, evaluator)
                _, initial = self.initialize(*spec, 1, root / "phase1")
                base = root / "phase1" / "best.pth"
                torch.save(initial.policy.state_dict(), base)
                base_weights = torch.load(base, weights_only=True)

                # Udajemy późniejszy checkpoint z fazy 2, różny od bazy.
                network = getattr(initial.policy, network_name)
                with torch.no_grad():
                    next(network.parameters()).add_(1)
                source = root / "phase1" / "later.pth"
                torch.save(initial.policy.state_dict(), source)
                trainer, learner = self.initialize(
                    *spec, 2, root / "resumed", resume_path=source, start_step=250,
                    **{base_argument: base},
                )
                self.assertEqual(trainer.starting_step, 250)
                torch.testing.assert_close(learner.policy.state_dict(), initial.policy.state_dict())
                torch.testing.assert_close(torch.load(trainer.baseline_model_path, weights_only=True), base_weights)

                expected = getattr(learner.policy, network_name).state_dict()
                for envs in (trainer.train_envs, trainer.test_envs):
                    state, = envs.get_env_attr("historical_pool_state")
                    history = torch.load(BytesIO(state), weights_only=True)
                    self.assertEqual([model_id for model_id, _ in history["members"]], [0])
                    self.assertEqual(history["next_id"], 1)
                    torch.testing.assert_close(history["members"][0][1], expected)

    def test_legacy_best_requires_matching_run_and_hash(self):
        trainer = BasePokerTrainer.__new__(BasePokerTrainer)
        source = self.root / "source"
        sessions = source / "training_sessions"
        sessions.mkdir(parents=True)
        trainer.checkpoint_dir = self.root / "resumed"
        trainer.resume_path = source / "training_state.pth"
        trainer._existing_checkpoints_preserved = False
        weights = b"legacy best weights"
        (source / "best.pth").write_bytes(weights)
        (source / "best_origin.json").write_text(json.dumps({
            "step": 25, "sha256": sha256(weights).hexdigest(), "training_session_id": "session-1",
        }))
        session = sessions / "session-1.json"
        session.write_text(json.dumps({"run_id": "other-run"}))
        payload = {
            "completed_env_steps": 50,
            "best_validation_score": 0.8,
            "training_session": {"run_id": "expected-run"},
        }
        trainer.restore_best_checkpoint(payload)
        self.assertEqual(trainer.best_validation_score, float("-inf"))
        self.assertFalse((trainer.checkpoint_dir / "best.pth").exists())

        session.write_text(json.dumps({"run_id": "expected-run"}))
        trainer.restore_best_checkpoint(payload)
        self.assertEqual(trainer.best_validation_score, 0.8)
        self.assertEqual((trainer.checkpoint_dir / "best.pth").read_bytes(), weights)

        (source / "best.pth").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            trainer.restore_best_checkpoint(payload)

    def test_missing_corrupt_or_different_reference_is_rejected(self):
        trainer = BasePokerTrainer.__new__(BasePokerTrainer)
        trainer.training_phase = 2
        trainer.algo_name = "ppo"
        trainer.checkpoint_dir = self.root
        trainer.resume_path = self.root / "state.pth"
        trainer.baseline_model_path = None
        policy = torch.nn.Linear(2, 1)
        payload = {"baseline_sha256": "0" * 64}
        with self.assertRaises(FileNotFoundError):
            trainer.prepare_phase2_baseline(policy, payload)
        path = self.root / "baseline.pth"
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            trainer.prepare_phase2_baseline(policy, payload)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "--base-model"):
            trainer.prepare_phase2_baseline(policy, {})
        original = self.root / "old.pth"
        torch.save(policy.state_dict(), original)
        trainer.baseline_model_path = original
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            trainer.prepare_phase2_baseline(policy, payload)
        self.assertFalse(path.exists())
        with torch.no_grad():
            policy.weight.add_(1)
        current = policy.weight.clone()
        trainer.prepare_phase2_baseline(policy, {})
        torch.testing.assert_close(policy.weight, current)
        torch.testing.assert_close(torch.load(path, weights_only=True), torch.load(original, weights_only=True))
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            trainer.verify_phase2_baseline()
