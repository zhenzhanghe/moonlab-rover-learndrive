
import unittest

import numpy as np

from controller import control
from rover_env import LunarRoverEnv

from train_ppo import evaluate_episode

from compare_controllers import (
    ClassicalPolicy,
    compare_policies,
    build_summary,
    build_paired_results,
)


class TestControllerComparison(unittest.TestCase):

    def setUp(self):

        self.env = LunarRoverEnv()
        self.policy = ClassicalPolicy(self.env)

    def tearDown(self):

        self.env.close()

    def test_action_shape_and_limits(self):

        obs, _ = self.env.reset(seed=42)

        action, _ = self.policy.predict(obs)

        self.assertEqual(action.shape, (2,))

        self.assertTrue(
            self.env.action_space.contains(action)
        )

    def test_forward_action(self):

        obs, _ = self.env.reset(options={
            "state": (0.0, 0.0, 0.0),
            "goal": (3.0, 0.0),
        })

        action, _ = self.policy.predict(obs)

        np.testing.assert_allclose(
            action, [1.0, 0.0], atol=1e-6
        )

    def test_goal_behind(self):

        obs, _ = self.env.reset(options={
            "state": (0.0, 0.0, 0.0),
            "goal": (-3.0, 0.0),
        })

        action, _ = self.policy.predict(obs)

        self.assertAlmostEqual(
            float(action[0]), -1.0
        )

        self.assertAlmostEqual(
            abs(float(action[1])), 1.0
        )

    def test_controller_equivalence(self):

        for seed in range(20):

            obs, info = self.env.reset(seed=seed)

            action, _ = self.policy.predict(obs)

            mapped = self.env._map_action(action)

            expected = control(
                info["state"],
                info["goal"],
            )

            np.testing.assert_allclose(
                mapped,
                expected,
                atol=1e-6,
                rtol=1e-6,
            )

    def test_classical_success(self):

        result = evaluate_episode(
            self.policy,
            self.env,
            seed=10000,
        )

        self.assertTrue(result["success"])

        self.assertLessEqual(
            result["final_error"], 0.15
        )

    def test_paired_evaluation(self):

        # Use a second classical policy as a
        # lightweight stand-in for PPO.
        # No training or checkpoint is required.

        records = compare_policies(
            self.policy,
            seeds=[10000, 10001],
        )

        self.assertEqual(len(records), 4)

        for i in (0, 2):

            a, b = records[i:i+2]

            self.assertEqual(a["seed"], b["seed"])
            self.assertEqual(a["goal"], b["goal"])

            self.assertAlmostEqual(
                a["initial_distance"],
                b["initial_distance"],
            )

            np.testing.assert_allclose(
                a["trajectory"],
                b["trajectory"],
            )

    def test_summary_counts(self):

        records = compare_policies(
            self.policy,
            seeds=[10000, 10001],
        )

        summary = build_summary(records)

        self.assertEqual(len(summary), 2)

        self.assertTrue(
            (summary["episodes"] == 2).all()
        )

    def test_identical_policy_differences(self):

        records = compare_policies(
            self.policy,
            seeds=[10000, 10001],
        )

        paired = build_paired_results(records)

        self.assertTrue(
            paired["both_success"].all()
        )

        for name in (
            "delta_time",
            "delta_path_length",
            "delta_error",
            "delta_reward",
        ):

            np.testing.assert_allclose(
                paired[name], 0.0
            )

    def test_failed_pair_exclusion(self):

        records = compare_policies(
            self.policy,
            seeds=[10000],
        )

        records[1]["success"] = False

        paired = build_paired_results(records)

        self.assertFalse(
            bool(paired["both_success"].iloc[0])
        )

        self.assertTrue(
            np.isnan(paired["delta_time"].iloc[0])
        )

        self.assertTrue(
            np.isnan(
                paired["delta_path_length"].iloc[0]
            )
        )

        self.assertTrue(
            np.isfinite(
                paired["delta_error"].iloc[0]
            )
        )


if __name__ == "__main__":
    unittest.main()
