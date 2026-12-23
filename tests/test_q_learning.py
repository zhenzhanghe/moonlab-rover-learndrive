
import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from q_learning import (
    env_step,
    select_action,
    update_q,
    train,
)


class TestQLearning(unittest.TestCase):

    def test_environment_transition(self):

        self.assertEqual(
            env_step(1, 1),
            (2, -1.0, False),
        )

    def test_left_boundary(self):

        self.assertEqual(
            env_step(0, 0),
            (0, -1.0, False),
        )

    def test_goal_termination(self):

        self.assertEqual(
            env_step(3, 1),
            (4, 10.0, True),
        )

    def test_invalid_environment_input(self):

        for state, action in [(-1, 0), (5, 1), (0, 2), (4, 1)]:
            with self.subTest(state=state, action=action):
                with self.assertRaises(ValueError):
                    env_step(state, action)

    def test_greedy_action(self):

        Q = np.zeros((5, 2))
        Q[2] = [1.0, 5.0]

        rng = np.random.default_rng(42)

        self.assertEqual(
            select_action(Q, 2, 0.0, rng),
            1,
        )

    def test_random_exploration(self):

        Q = np.zeros((5, 2))
        Q[0] = [0.0, 10.0]

        rng = np.random.default_rng(42)

        actions = {
            select_action(Q, 0, 1.0, rng)
            for _ in range(100)
        }

        self.assertEqual(actions, {0, 1})

    def test_random_tie_breaking(self):

        Q = np.zeros((5, 2))

        rng = np.random.default_rng(42)

        actions = {
            select_action(Q, 0, 0.0, rng)
            for _ in range(100)
        }

        self.assertEqual(actions, {0, 1})

    def test_nonterminal_q_update(self):

        Q = np.zeros((5, 2))

        Q[1, 1] = 2.0
        Q[2] = [3.0, 5.0]

        expected = Q.copy()
        expected[1, 1] = 2.3

        update_q(
            Q, 1, 1, -1.0, 2,
            False, 0.2, 0.9,
        )

        np.testing.assert_allclose(Q, expected)

    def test_terminal_q_update(self):

        Q = np.zeros((5, 2))

        Q[4] = [100.0, 100.0]

        update_q(
            Q, 3, 1, 10.0, 4,
            True, 0.2, 0.9,
        )

        self.assertAlmostEqual(Q[3, 1], 2.0)

    def test_zero_learning_rate(self):

        Q = np.zeros((5, 2))

        update_q(
            Q, 3, 1, 10.0, 4,
            True, 0.0, 0.9,
        )

        np.testing.assert_array_equal(
            Q, np.zeros((5, 2))
        )

    def test_training_policy(self):

        Q, history = train(
            episodes=300,
            seed=42,
        )

        self.assertEqual(Q.shape, (5, 2))
        self.assertEqual(len(history), 300)
        self.assertTrue(np.isfinite(Q).all())

        for state in range(4):
            self.assertGreater(
                Q[state, 1],
                Q[state, 0],
            )

        np.testing.assert_array_equal(
            Q[4], [0.0, 0.0]
        )

    def test_training_reproducibility(self):

        Q1, history1 = train(seed=42)
        Q2, history2 = train(seed=42)

        np.testing.assert_array_equal(Q1, Q2)
        self.assertEqual(history1, history2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
