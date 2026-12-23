import math
import unittest

from controller import wrap_angle, goal_error, control
from kinematics import step


def rollout(k_v, k_omega):
    state = (1.0, 1.0, 0.0)
    goal = (5.0, 4.0)

    for _ in range(300):
        distance, _ = goal_error(state, goal)

        if distance <= 0.15:
            break

        v, omega = control(state, goal)
        state = step(state, v, omega, 0.1, k_v, k_omega)

    distance, _ = goal_error(state, goal)
    return distance


class TestController(unittest.TestCase):

    def test_angle_wrapping(self):
        self.assertAlmostEqual(
            math.degrees(wrap_angle(math.radians(-340))),
            20,
        )
        self.assertAlmostEqual(
            math.degrees(wrap_angle(math.radians(340))),
            -20,
        )

    def test_goal_error(self):
        d, e = goal_error((1, 1, 0), (4, 5))
        self.assertAlmostEqual(d, 5.0)
        self.assertAlmostEqual(e, math.atan2(4, 3))

    def test_coincident_goal(self):
        self.assertEqual(
            goal_error((1, 2, 1.5), (1, 2)),
            (0.0, 0.0),
        )

    def test_control_commands(self):
        v, omega = control((1, 1, 0), (4, 5))
        self.assertAlmostEqual(v, 0.6)
        self.assertAlmostEqual(omega, 1.5)

    def test_negative_turn(self):
        v, omega = control((0, 0, 0), (3, -4))
        self.assertAlmostEqual(v, 0.6)
        self.assertAlmostEqual(omega, -1.5)

    def test_goal_behind(self):
        v, omega = control((0, 0, 0), (-3, 0))
        self.assertAlmostEqual(v, 0.0)
        self.assertAlmostEqual(abs(omega), 1.5)

    def test_stop_near_goal(self):
        self.assertEqual(
            control((0, 0, 0), (0.1, 0)),
            (0.0, 0.0),
        )

    def test_invalid_parameters(self):
        cases = [
            {"kp_v": -1},
            {"omega_max": -1},
            {"goal_tol": float("nan")},
        ]

        for kwargs in cases:
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    control((0, 0, 0), (1, 1), **kwargs)

        with self.assertRaises(ValueError):
            goal_error((float("inf"), 0, 0), (1, 1))

    def test_closed_loop_success(self):
        cases = [
            (1.0, 1.0),
            (0.5, 1.0),
            (1.0, 0.3),
            (0.5, 0.3),
        ]

        for k_v, k_omega in cases:
            with self.subTest(k_v=k_v, k_omega=k_omega):
                self.assertLessEqual(
                    rollout(k_v, k_omega), 0.15
                )

    def test_zero_turning_response(self):
        self.assertGreater(rollout(1.0, 0.0), 0.15)


if __name__ == "__main__":
    unittest.main()