import math
import unittest

from kinematics import step


class TestKinematics(unittest.TestCase):

    def assert_pose(self, actual, expected):
        self.assertEqual(len(actual), 3)
        for a, e in zip(actual, expected):
            self.assertAlmostEqual(a, e, places=9)

    def test_straight_motion(self):
        result = step((0, 0, 0), 1, 0, 1)
        self.assert_pose(result, (1, 0, 0))

    def test_heading_90_degrees(self):
        result = step((1, 2, math.pi / 2), 2, 0, 0.5)
        self.assert_pose(result, (1, 3, math.pi / 2))

    def test_pure_rotation(self):
        result = step((2, 3, 0), 0, -1, 0.5)
        self.assert_pose(result, (2, 3, -0.5))

    def test_euler_old_heading(self):
        result = step((0, 0, 0), 1, 1, 1)
        self.assert_pose(result, (1, 0, 1))

    def test_mobility_response(self):
        result = step((0, 0, 0), 2, 1, 0.5, 0.5, 0.4)
        self.assert_pose(result, (0.5, 0, 0.2))

    def test_zero_time(self):
        state = (1, 2, 0.5)
        result = step(state, 2, 1, 0)
        self.assert_pose(result, state)

    def test_zero_response(self):
        state = (1, 2, 0.5)
        result = step(state, 2, 1, 1, 0, 0)
        self.assert_pose(result, state)

    def test_default_response(self):
        initial = (1, 2, 0.5)
        default = step(initial, 1, 0.5, 0.1)
        explicit = step(initial, 1, 0.5, 0.1, 1, 1)
        self.assert_pose(default, explicit)

    def test_repeated_steps(self):
        state = (0, 0, 0)
        for _ in range(10):
            state = step(state, 1, 0, 0.1)
        self.assert_pose(state, (1, 0, 0))

    def test_invalid_parameters(self):
        cases = [
            {"dt": -0.1},
            {"dt": 1, "k_v": -1},
            {"dt": 1, "k_omega": -1},
            {"dt": float("nan")},
        ]

        for kwargs in cases:
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    step((0, 0, 0), 1, 0, **kwargs)


if __name__ == "__main__":
    unittest.main()