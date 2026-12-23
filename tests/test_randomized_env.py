
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gymnasium.utils.env_checker import check_env

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from rover_env import LunarRoverEnv

from randomized_env import (
    RandomizedRoverEnv,
    sample_dynamics,
    validate_range,
)

from train_ppo import (
    build_model,
    train_model,
    EvaluationCallback,
)


class TestRandomizedEnv(unittest.TestCase):

    def setUp(self):

        self.env = RandomizedRoverEnv(
            dynamics_seed=42
        )

        self.addCleanup(self.env.close)

        self.options = {
            "state": (0.0, 0.0, 0.0),
            "goal": (3.0, 0.0),
        }

    def test_valid_range(self):

        self.assertEqual(
            validate_range((0.5, 1.0)),
            (0.5, 1.0),
        )

    def test_invalid_ranges(self):

        invalid_ranges = [
            (-0.1, 1.0),
            (0.5, 1.1),
            (0.8, 0.5),
            (float("nan"), 1.0),
            (0.5, float("inf")),
        ]

        for bounds in invalid_ranges:

            with self.subTest(bounds=bounds):

                with self.assertRaises(ValueError):
                    validate_range(bounds)

    def test_sample_bounds(self):

        rng = np.random.default_rng(42)

        for _ in range(500):

            k_v, k_omega = sample_dynamics(rng)

            self.assertTrue(
                0.5 <= k_v <= 1.0
            )

            self.assertTrue(
                0.5 <= k_omega <= 1.0
            )

            self.assertIsInstance(k_v, float)
            self.assertIsInstance(k_omega, float)

    def test_fixed_sampling_range(self):

        rng = np.random.default_rng(42)

        for _ in range(10):

            self.assertEqual(
                sample_dynamics(
                    rng,
                    (0.6, 0.6),
                    (0.8, 0.8),
                ),
                (0.6, 0.8),
            )

    def test_sampling_distribution(self):

        rng = np.random.default_rng(42)

        samples = np.array([
            sample_dynamics(rng)
            for _ in range(10000)
        ])

        np.testing.assert_allclose(
            samples.mean(axis=0),
            [0.75, 0.75],
            atol=0.01,
        )

        np.testing.assert_allclose(
            samples.std(axis=0),
            [0.5 / math.sqrt(12)] * 2,
            atol=0.01,
        )

        correlation = np.corrcoef(
            samples.T
        )[0, 1]

        self.assertLess(
            abs(correlation),
            0.05,
        )

    def test_reset_applies_gains(self):

        _, info = self.env.reset(seed=42)

        self.assertEqual(
            self.env.env.k_v,
            info["k_v"],
        )

        self.assertEqual(
            self.env.env.k_omega,
            info["k_omega"],
        )

    def test_episode_randomization(self):

        samples = []

        for i in range(20):

            _, info = self.env.reset(
                seed=42 if i == 0 else None
            )

            samples.append((
                info["k_v"],
                info["k_omega"],
            ))

        self.assertGreater(
            len(set(samples)),
            1,
        )

    def test_dynamics_constant_within_episode(self):

        _, info = self.env.reset(
            seed=42,
            options=self.options,
        )

        initial_gains = (
            info["k_v"],
            info["k_omega"],
        )

        action = np.array(
            [-1.0, 0.0],
            dtype=np.float32,
        )

        for _ in range(20):

            _, _, terminated, truncated, info = (
                self.env.step(action)
            )

            self.assertEqual(
                (
                    info["k_v"],
                    info["k_omega"],
                ),
                initial_gains,
            )

            self.assertFalse(terminated)
            self.assertFalse(truncated)

        self.assertEqual(
            len(self.env.dynamics_history),
            1,
        )

    def test_explicit_seed_reproducibility(self):

        obs1, info1 = self.env.reset(seed=42)

        self.env.reset()
        self.env.reset()

        obs2, info2 = self.env.reset(seed=42)

        np.testing.assert_array_equal(
            obs1,
            obs2,
        )

        for key in (
            "state",
            "goal",
            "k_v",
            "k_omega",
        ):

            self.assertEqual(
                info1[key],
                info2[key],
            )

    def test_sequence_reproducibility(self):

        env2 = RandomizedRoverEnv()

        self.addCleanup(env2.close)

        for i in range(20):

            seed = 42 if i == 0 else None

            obs1, info1 = self.env.reset(
                seed=seed
            )

            obs2, info2 = env2.reset(
                seed=seed
            )

            np.testing.assert_array_equal(
                obs1,
                obs2,
            )

            for key in (
                "state",
                "goal",
                "k_v",
                "k_omega",
            ):

                self.assertEqual(
                    info1[key],
                    info2[key],
                )

    def test_initial_conditions_unchanged(self):

        base = LunarRoverEnv()

        self.addCleanup(base.close)

        for seed in range(10):

            obs1, info1 = base.reset(
                seed=seed
            )

            obs2, info2 = self.env.reset(
                seed=seed
            )

            np.testing.assert_array_equal(
                obs1,
                obs2,
            )

            self.assertEqual(
                info1["state"],
                info2["state"],
            )

            self.assertEqual(
                info1["goal"],
                info2["goal"],
            )

    def test_reset_options_forwarded(self):

        _, info = self.env.reset(
            seed=42,
            options=self.options,
        )

        self.assertEqual(
            info["state"],
            self.options["state"],
        )

        self.assertEqual(
            info["goal"],
            self.options["goal"],
        )

    def test_actual_drive_response(self):

        env = RandomizedRoverEnv(
            k_v_range=(0.5, 0.5),
            k_omega_range=(1.0, 1.0),
        )

        self.addCleanup(env.close)

        env.reset(
            seed=42,
            options=self.options,
        )

        _, _, _, _, info = env.step(
            np.array(
                [1.0, 0.0],
                dtype=np.float32,
            )
        )

        self.assertAlmostEqual(
            info["v_actual"],
            0.5,
        )

        self.assertAlmostEqual(
            info["state"][0],
            0.05,
        )

        self.assertAlmostEqual(
            info["state"][1],
            0.0,
        )

        self.assertAlmostEqual(
            info["path_length"],
            0.05,
        )

    def test_actual_turning_response(self):

        env = RandomizedRoverEnv(
            k_v_range=(1.0, 1.0),
            k_omega_range=(0.5, 0.5),
        )

        self.addCleanup(env.close)

        env.reset(
            seed=42,
            options=self.options,
        )

        _, _, _, _, info = env.step(
            np.array(
                [-1.0, 1.0],
                dtype=np.float32,
            )
        )

        self.assertAlmostEqual(
            info["omega_actual"],
            0.75,
        )

        self.assertAlmostEqual(
            info["state"][2],
            0.075,
        )

        self.assertAlmostEqual(
            info["path_length"],
            0.0,
        )

    def test_ideal_equivalence(self):

        base = LunarRoverEnv()

        randomized = RandomizedRoverEnv(
            k_v_range=(1.0, 1.0),
            k_omega_range=(1.0, 1.0),
        )

        self.addCleanup(base.close)
        self.addCleanup(randomized.close)

        obs1, info1 = base.reset(seed=42)

        obs2, info2 = randomized.reset(seed=42)

        np.testing.assert_array_equal(
            obs1,
            obs2,
        )

        self.assertEqual(info1, info2)

        rng = np.random.default_rng(123)

        for _ in range(30):

            action = rng.uniform(
                -1.0, 1.0, size=2
            ).astype(np.float32)

            result1 = base.step(action)
            result2 = randomized.step(action)

            np.testing.assert_array_equal(
                result1[0],
                result2[0],
            )

            self.assertEqual(
                result1[1:],
                result2[1:],
            )

            if result1[2] or result1[3]:
                break

    def test_spaces_unchanged(self):

        base = LunarRoverEnv()

        self.addCleanup(base.close)

        self.assertEqual(
            self.env.observation_space,
            base.observation_space,
        )

        self.assertEqual(
            self.env.action_space,
            base.action_space,
        )

        obs, _ = self.env.reset(seed=42)

        self.assertTrue(
            self.env.observation_space.contains(obs)
        )

        self.assertEqual(obs.shape, (3,))

    def test_dynamics_history(self):

        for i in range(5):

            seed = 42 if i == 0 else None

            _, info = self.env.reset(
                seed=seed
            )

            row = self.env.dynamics_history[-1]

            self.assertEqual(
                row["episode"],
                i + 1,
            )

            self.assertEqual(
                row["reset_seed"],
                seed,
            )

            self.assertEqual(
                row["k_v"],
                info["k_v"],
            )

            self.assertEqual(
                row["k_omega"],
                info["k_omega"],
            )

        self.assertEqual(
            self.env.episode_count,
            5,
        )

        self.assertEqual(
            len(self.env.dynamics_history),
            5,
        )

    def test_gymnasium_interface(self):

        check_env(
            self.env,
            skip_render_check=True,
        )


class TestRandomizedPPO(unittest.TestCase):

    def setUp(self):

        torch.set_num_threads(1)

        self.randomized = RandomizedRoverEnv(
            dynamics_seed=42
        )

        self.env = Monitor(self.randomized)

        self.addCleanup(self.env.close)

        self.model = build_model(
            self.env,
            seed=42,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
        )

    def test_training_updates_actor_and_critic(self):

        before = {
            name: param.detach().clone()
            for name, param in
            self.model.policy.named_parameters()
        }

        callback = EvaluationCallback(
            eval_freq=10240
        )

        trained = train_model(
            self.model,
            callback,
            total_timesteps=128,
        )

        self.assertEqual(
            trained.num_timesteps,
            128,
        )

        after = dict(
            trained.policy.named_parameters()
        )

        actor_changed = any(
            not torch.equal(
                before[name],
                after[name],
            )
            for name in before
            if name.startswith(
                "mlp_extractor.policy_net."
            )
        )

        critic_changed = any(
            not torch.equal(
                before[name],
                after[name],
            )
            for name in before
            if name.startswith(
                "mlp_extractor.value_net."
            )
        )

        self.assertTrue(actor_changed)
        self.assertTrue(critic_changed)

        self.assertGreaterEqual(
            len(self.randomized.dynamics_history),
            1,
        )

    def test_save_load(self):

        obs, _ = self.randomized.reset(
            seed=42
        )

        action_before, _ = self.model.predict(
            obs,
            deterministic=True,
        )

        with tempfile.TemporaryDirectory() as tmp:

            checkpoint = (
                Path(tmp) / "randomized_test.zip"
            )

            self.model.save(checkpoint)

            loaded = PPO.load(
                checkpoint,
                device="cpu",
            )

            action_after, _ = loaded.predict(
                obs,
                deterministic=True,
            )

            np.testing.assert_allclose(
                action_before,
                action_after,
                atol=1e-7,
                rtol=0.0,
            )


if __name__ == "__main__":
    unittest.main()
