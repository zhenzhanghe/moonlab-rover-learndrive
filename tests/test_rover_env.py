
import math
import unittest

import numpy as np
from stable_baselines3.common.env_checker import check_env

from rover_env import LunarRoverEnv


class TestRoverEnv(unittest.TestCase):

    def setUp(self):
        self.env = LunarRoverEnv()
        self.addCleanup(self.env.close)

    def reset_fixed(
        self,
        state=(0.0, 0.0, 0.0),
        goal=(3.0, 0.0),
    ):
        return self.env.reset(
            seed=42,
            options={"state": state, "goal": goal},
        )

    def test_gymnasium_interface(self):
        check_env(self.env, warn=True)

    def test_observation_space(self):
        obs, info = self.reset_fixed()

        self.assertEqual(obs.shape, (3,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(
            self.env.observation_space.contains(obs)
        )
        self.assertIsInstance(info, dict)

    def test_observation_geometry(self):
        obs, _ = self.reset_fixed(
            goal=(0.0, 3.0)
        )

        expected = [
            3.0 / self.env.distance_scale,
            1.0,
            0.0,
        ]

        np.testing.assert_allclose(
            obs, expected, atol=1e-6
        )

    def test_seed_reproducibility(self):
        other = LunarRoverEnv()
        self.addCleanup(other.close)

        obs1, info1 = self.env.reset(seed=42)
        obs2, info2 = other.reset(seed=42)

        np.testing.assert_array_equal(obs1, obs2)
        self.assertEqual(info1["state"], info2["state"])
        self.assertEqual(info1["goal"], info2["goal"])

    def test_action_mapping(self):
        v, w = self.env._map_action([0.0, -0.5])

        self.assertAlmostEqual(v, 0.5)
        self.assertAlmostEqual(w, -0.75)

    def test_action_limits(self):
        self.assertEqual(
            self.env._map_action([-1, 0]),
            (0.0, 0.0),
        )

        self.assertEqual(
            self.env._map_action([1, 1]),
            (1.0, 1.5),
        )

        self.assertEqual(
            self.env._map_action([2, -2]),
            (1.0, -1.5),
        )

    def test_invalid_action(self):
        self.reset_fixed()

        for action in ([0], [np.nan, 0], [0, np.inf]):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    self.env.step(action)

    def test_straight_motion(self):
        self.reset_fixed()

        obs, reward, terminated, truncated, info = (
            self.env.step([1, 0])
        )

        np.testing.assert_allclose(
            info["state"], [0.1, 0.0, 0.0],
            atol=1e-8,
        )

        self.assertAlmostEqual(info["distance"], 2.9)
        self.assertAlmostEqual(info["path_length"], 0.1)
        self.assertAlmostEqual(reward, 0.48)

        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertTrue(
            self.env.observation_space.contains(obs)
        )

    def test_pure_rotation(self):
        self.reset_fixed()

        _, reward, _, _, info = self.env.step([-1, 1])

        np.testing.assert_allclose(
            info["state"], [0.0, 0.0, 0.15],
            atol=1e-8,
        )

        self.assertAlmostEqual(reward, -0.02)
        self.assertAlmostEqual(info["path_length"], 0.0)

    def test_response_gains(self):
        env = LunarRoverEnv(k_v=0.5, k_omega=0.4)
        self.addCleanup(env.close)

        env.reset(options={
            "state": (0, 0, 0),
            "goal": (3, 0),
        })

        _, _, _, _, info = env.step([1, 1])

        np.testing.assert_allclose(
            info["state"], [0.05, 0.0, 0.06],
            atol=1e-8,
        )

    def test_negative_progress_reward(self):
        self.reset_fixed(
            state=(0.0, 0.0, math.pi)
        )

        _, reward, _, _, _ = self.env.step([1, 0])

        self.assertAlmostEqual(reward, -0.52)

    def test_success_termination(self):
        self.reset_fixed(goal=(0.2, 0.0))

        _, reward, terminated, truncated, info = (
            self.env.step([1, 0])
        )

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["is_success"])
        self.assertAlmostEqual(reward, 10.48)

    def test_out_of_bounds(self):
        self.reset_fixed(
            state=(4.95, 0.0, 0.0),
            goal=(0.0, 0.0),
        )

        obs, reward, terminated, truncated, info = (
            self.env.step([1, 0])
        )

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["out_of_bounds"])
        self.assertFalse(info["is_success"])
        self.assertAlmostEqual(reward, -10.52)
        self.assertTrue(
            self.env.observation_space.contains(obs)
        )

    def test_timeout_truncation(self):
        self.reset_fixed()
        self.env.max_steps = 2

        _, _, terminated, truncated, _ = (
            self.env.step([-1, 0])
        )

        self.assertFalse(terminated)
        self.assertFalse(truncated)

        _, _, terminated, truncated, info = (
            self.env.step([-1, 0])
        )

        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info["is_success"])

    def test_success_priority(self):
        self.reset_fixed(goal=(0.2, 0.0))
        self.env.max_steps = 1

        _, _, terminated, truncated, info = (
            self.env.step([1, 0])
        )

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["is_success"])

    def test_reset_clears_history(self):
        self.reset_fixed()
        self.env.step([1, 0])

        _, info = self.reset_fixed()

        self.assertEqual(info["step_count"], 0)
        self.assertEqual(info["path_length"], 0.0)
        self.assertEqual(info["elapsed_time"], 0.0)

    def test_step_after_done(self):
        self.reset_fixed(goal=(0.2, 0.0))
        self.env.step([1, 0])

        with self.assertRaises(RuntimeError):
            self.env.step([1, 0])

    def test_invalid_initial_conditions(self):
        with self.assertRaises(ValueError):
            LunarRoverEnv(k_v=-1)

        with self.assertRaises(ValueError):
            self.reset_fixed(goal=(0.0, 0.0))

        with self.assertRaises(ValueError):
            self.reset_fixed(goal=(6.0, 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
