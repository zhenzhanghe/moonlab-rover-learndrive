import math
import unittest

import numpy as np
import pandas as pd

from analyze_failures import (
    dynamics_gain_ratio,
    heading_error_dynamics,
    heading_error_growth,
    forward_ray_distance,
    scale_forward_action,
    SpeedScaledPolicy,
    build_failure_summary,
    trace_episode,
)

from rover_env import LunarRoverEnv


class DummyPolicy:

    def predict(
        self,
        obs,
        deterministic=True,
    ):

        return np.array(
            [1.0, 0.5],
            dtype=np.float32,
        ), None


class TestFailureAnalysis(unittest.TestCase):

    def test_gain_ratio_ideal(self):

        self.assertAlmostEqual(
            dynamics_gain_ratio(1.0, 1.0),
            1.0,
        )

    def test_gain_ratio_severe_turning(self):

        self.assertAlmostEqual(
            dynamics_gain_ratio(1.0, 0.25),
            4.0,
        )

    def test_gain_ratio_no_turning(self):

        self.assertTrue(
            math.isinf(
                dynamics_gain_ratio(1.0, 0.0)
            )
        )

    def test_gain_ratio_both_zero(self):

        self.assertTrue(
            math.isnan(
                dynamics_gain_ratio(0.0, 0.0)
            )
        )

    def test_gain_ratio_invalid(self):

        for gains in (
            (-0.1, 1.0),
            (1.0, 1.1),
            (math.nan, 1.0),
        ):

            with self.assertRaises(ValueError):

                dynamics_gain_ratio(*gains)

    def test_heading_dynamics_straight(self):

        ddot, adot = heading_error_dynamics(
            2.0, 0.0, 1.0, 0.0
        )

        self.assertAlmostEqual(ddot, -1.0)
        self.assertAlmostEqual(adot, 0.0)

    def test_heading_dynamics_severe_turning(self):

        ddot, adot = heading_error_dynamics(
            1.0,
            math.pi / 4,
            1.0,
            0.375,
        )

        self.assertAlmostEqual(
            ddot,
            -math.sqrt(2) / 2,
        )

        self.assertAlmostEqual(
            adot,
            math.sqrt(2) / 2 - 0.375,
        )

        self.assertGreater(adot, 0)

    def test_heading_dynamics_zero_distance(self):

        with self.assertRaises(ValueError):

            heading_error_dynamics(
                0.0, 0.0, 1.0, 0.0
            )

    def test_heading_growth_positive(self):

        self.assertGreater(
            heading_error_growth(0.5, 0.2),
            0,
        )

        self.assertGreater(
            heading_error_growth(-0.5, -0.2),
            0,
        )

    def test_heading_growth_negative(self):

        self.assertLess(
            heading_error_growth(0.5, -0.2),
            0,
        )

        self.assertLess(
            heading_error_growth(-0.5, 0.2),
            0,
        )

    def test_forward_ray_front(self):

        self.assertAlmostEqual(
            forward_ray_distance(2.0, 0.0),
            0.0,
        )

        self.assertAlmostEqual(
            forward_ray_distance(
                2.0, math.pi / 6
            ),
            1.0,
        )

    def test_forward_ray_behind(self):

        self.assertAlmostEqual(
            forward_ray_distance(2.0, math.pi),
            2.0,
        )

    def test_speed_scale_identity(self):

        action = np.array([0.4, -0.6])

        np.testing.assert_allclose(
            scale_forward_action(action, 1.0),
            action,
        )

    def test_speed_scale_quarter(self):

        action = np.array([1.0, 0.7])

        np.testing.assert_allclose(
            scale_forward_action(action, 0.25),
            [-0.5, 0.7],
        )

    def test_speed_scale_zero(self):

        np.testing.assert_allclose(
            scale_forward_action(
                [0.8, -0.4], 0.0
            ),
            [-1.0, -0.4],
        )

    def test_speed_scale_stationary(self):

        np.testing.assert_allclose(
            scale_forward_action(
                [-1.0, 0.3], 0.25
            ),
            [-1.0, 0.3],
        )

    def test_speed_scale_validation(self):

        with self.assertRaises(ValueError):

            scale_forward_action(
                [0.0, 0.0], -0.1
            )

        with self.assertRaises(ValueError):

            scale_forward_action(
                [math.nan, 0.0], 0.5
            )

        with self.assertRaises(ValueError):

            scale_forward_action(
                [0.0], 0.5
            )

    def test_policy_wrapper(self):

        model = DummyPolicy()

        policy = SpeedScaledPolicy(
            model, 0.25
        )

        action, state = policy.predict(
            np.zeros(3)
        )

        np.testing.assert_allclose(
            action,
            [-0.5, 0.5],
        )

        self.assertIsNone(state)

    def test_intervention_equivalence(self):

        turning = LunarRoverEnv(
            k_v=1.0,
            k_omega=0.25,
        )

        both = LunarRoverEnv(
            k_v=0.25,
            k_omega=0.25,
        )

        try:

            turning.reset(seed=20000)
            both.reset(seed=20000)

            rng = np.random.default_rng(123)

            for _ in range(20):

                action = rng.uniform(
                    -1.0, 1.0, size=2
                )

                scaled = scale_forward_action(
                    action, 0.25
                )

                result1 = turning.step(scaled)
                result2 = both.step(action)

                np.testing.assert_allclose(
                    result1[0],
                    result2[0],
                    atol=1e-7,
                )

                np.testing.assert_allclose(
                    result1[4]["state"],
                    result2[4]["state"],
                    atol=1e-10,
                )

                self.assertAlmostEqual(
                    result1[1],
                    result2[1],
                )

                self.assertEqual(
                    result1[2:4],
                    result2[2:4],
                )

                if result1[2] or result1[3]:
                    break

        finally:

            turning.close()
            both.close()

    def test_summary_and_trace(self):

        raw = pd.DataFrame({
            "scenario": ["Example"] * 3,
            "controller": ["Fixed PPO"] * 3,
            "k_v": [1.0] * 3,
            "k_omega": [0.25] * 3,
            "status": [
                "SUCCESS",
                "TIMEOUT",
                "OUT_OF_BOUNDS",
            ],
            "final_error": [0.1, 1.0, 3.0],
        })

        summary = build_failure_summary(raw)

        self.assertEqual(len(summary), 1)

        self.assertAlmostEqual(
            summary["success_rate"].iloc[0],
            1 / 3,
        )

        self.assertAlmostEqual(
            summary[[
                "success_rate",
                "timeout_rate",
                "out_of_bounds_rate",
            ]].iloc[0].sum(),
            1.0,
        )

        env = LunarRoverEnv(
            k_v=1.0,
            k_omega=0.25,
        )

        try:

            env.max_steps = 3

            frame = trace_episode(
                DummyPolicy(),
                env,
                seed=20000,
                controller="Dummy",
                scenario="Severe Turning",
            )

            self.assertEqual(len(frame), 3)

            self.assertEqual(
                frame["step"].tolist(),
                [0, 1, 2],
            )

            self.assertAlmostEqual(
                frame["time"].iloc[0],
                0.0,
            )

            self.assertTrue(
                frame["truncated"].iloc[-1]
            )

            np.testing.assert_allclose(
                frame["v_actual"],
                frame["v_cmd"],
            )

            np.testing.assert_allclose(
                frame["omega_actual"],
                0.25 * frame["omega_cmd"],
            )

        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()