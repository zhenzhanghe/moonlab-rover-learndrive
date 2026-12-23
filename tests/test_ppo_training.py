
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from stable_baselines3 import PPO

from rover_env import LunarRoverEnv
from train_ppo import (
    build_model,
    evaluate_episode,
    evaluate_policy,
    summarize,
    train_model,
    EvaluationCallback,
)


class TestPPOTraining(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        torch.set_num_threads(1)

        cls.env = LunarRoverEnv()

        cls.model = build_model(
            cls.env,
            seed=42,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
        )

    @classmethod
    def tearDownClass(cls):

        cls.env.close()

    def test_model_type(self):

        self.assertIsInstance(self.model, PPO)

    def test_cpu_device(self):

        self.assertEqual(
            self.model.device.type, "cpu"
        )

    def test_network_parameter_count(self):

        count = sum(
            p.numel()
            for p in self.model.policy.parameters()
        )

        self.assertEqual(count, 9029)

    def test_action_shape_and_limits(self):

        obs, _ = self.env.reset(seed=42)

        action, _ = self.model.predict(
            obs, deterministic=True
        )

        self.assertEqual(action.shape, (2,))
        self.assertTrue(
            self.env.action_space.contains(action)
        )

    def test_value_shape(self):

        obs, _ = self.env.reset(seed=42)

        obs_tensor, _ = (
            self.model.policy.obs_to_tensor(obs)
        )

        with torch.no_grad():
            value = self.model.policy.predict_values(
                obs_tensor
            )

        self.assertEqual(tuple(value.shape), (1, 1))
        self.assertTrue(torch.isfinite(value).all())

    def test_episode_evaluation(self):

        record = evaluate_episode(
            self.model, self.env, seed=10000
        )

        self.assertGreater(record["steps"], 0)
        self.assertLessEqual(record["steps"], 300)

        self.assertEqual(
            len(record["trajectory"]),
            record["steps"] + 1,
        )

        self.assertTrue(
            np.isfinite(record["total_reward"])
        )

        self.assertIn(
            record["status"],
            ("SUCCESS", "TIMEOUT", "OUT_OF_BOUNDS"),
        )

    def test_evaluation_reproducibility(self):

        first = evaluate_episode(
            self.model, self.env, seed=10001
        )

        second = evaluate_episode(
            self.model, self.env, seed=10001
        )

        np.testing.assert_allclose(
            first["trajectory"],
            second["trajectory"],
        )

        self.assertEqual(
            first["status"], second["status"]
        )

    def test_summary(self):

        records = [
            {
                "success": True,
                "total_reward": 20.0,
                "final_error": 0.1,
                "elapsed_time": 5.0,
                "path_length": 3.0,
            },
            {
                "success": False,
                "total_reward": -2.0,
                "final_error": 2.0,
                "elapsed_time": 30.0,
                "path_length": 1.0,
            },
        ]

        result = summarize(records)

        self.assertAlmostEqual(
            result["success_rate"], 0.5
        )

        self.assertAlmostEqual(
            result["mean_reward"], 9.0
        )

        self.assertAlmostEqual(
            result["mean_final_error"], 1.05
        )

        self.assertAlmostEqual(
            result["mean_success_time"], 5.0
        )

        self.assertAlmostEqual(
            result["mean_success_path_length"], 3.0
        )

    def test_no_success_summary(self):

        result = summarize([{
            "success": False,
            "total_reward": -1.0,
            "final_error": 3.0,
            "elapsed_time": 30.0,
            "path_length": 1.0,
        }])

        self.assertEqual(
            result["success_rate"], 0.0
        )

        self.assertTrue(
            np.isnan(result["mean_success_time"])
        )

    def test_training_updates_actor_and_critic(self):

        env = LunarRoverEnv()

        try:
            model = build_model(
                env,
                n_steps=64,
                batch_size=32,
                n_epochs=2,
            )

            before = {
                name: p.detach().clone()
                for name, p
                in model.policy.named_parameters()
            }

            callback = EvaluationCallback(
                eval_freq=10240
            )

            train_model(
                model, callback, total_timesteps=128
            )

            after = dict(
                model.policy.named_parameters()
            )

            actor_changed = any(
                not torch.equal(before[name], after[name])
                for name in before
                if (
                    "policy_net" in name
                    or "action_net" in name
                    or name == "log_std"
                )
            )

            critic_changed = any(
                not torch.equal(before[name], after[name])
                for name in before
                if "value_net" in name
            )

            self.assertTrue(actor_changed)
            self.assertTrue(critic_changed)

            self.assertEqual(model.num_timesteps, 128)

            self.assertTrue(all(
                torch.isfinite(p).all()
                for p in after.values()
            ))

        finally:
            env.close()

    def test_save_load(self):

        obs, _ = self.env.reset(seed=42)

        action_before, _ = self.model.predict(
            obs, deterministic=True
        )

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / "test_model"

            self.model.save(path)

            loaded = PPO.load(
                path, device="cpu"
            )

            action_after, _ = loaded.predict(
                obs, deterministic=True
            )

            np.testing.assert_allclose(
                action_before,
                action_after,
                rtol=1e-6,
                atol=1e-7,
            )

    def test_multiple_evaluation_episodes(self):

        records = evaluate_policy(
            self.model,
            seeds=[10000, 10001, 10002],
        )

        self.assertEqual(len(records), 3)

        self.assertEqual(
            [r["seed"] for r in records],
            [10000, 10001, 10002],
        )


if __name__ == "__main__":
    unittest.main()
