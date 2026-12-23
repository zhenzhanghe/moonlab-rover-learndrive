
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ppo_core import ppo_actor_loss, compute_gae


class TestPPOCore(unittest.TestCase):

    def test_equal_policy(self):
        log_prob = torch.zeros(2)
        advantages = torch.tensor([2.0, 4.0])

        loss = ppo_actor_loss(
            log_prob, log_prob, advantages
        )

        self.assertAlmostEqual(loss.item(), -3.0, places=5)

    def test_positive_advantage_clipping(self):
        loss = ppo_actor_loss(
            torch.log(torch.tensor([1.5])),
            torch.zeros(1),
            torch.tensor([4.0]),
        )

        self.assertAlmostEqual(loss.item(), -4.8, places=5)

    def test_negative_advantage_clipping(self):
        loss = ppo_actor_loss(
            torch.log(torch.tensor([0.5])),
            torch.zeros(1),
            torch.tensor([-3.0]),
        )

        self.assertAlmostEqual(loss.item(), 2.4, places=5)

    def test_unfavorable_update_not_clipped(self):
        for ratio, advantage, expected in [
            (0.5, 4.0, -2.0),
            (1.5, -4.0, 6.0),
        ]:
            loss = ppo_actor_loss(
                torch.log(torch.tensor([ratio])),
                torch.zeros(1),
                torch.tensor([advantage]),
            )

            self.assertAlmostEqual(
                loss.item(), expected, places=5
            )

    def test_batch_loss(self):
        ratios = torch.tensor([1.5, 0.5, 1.1, 0.9])
        advantages = torch.tensor([4.0, -3.0, 2.0, -2.0])

        loss = ppo_actor_loss(
            ratios.log(),
            torch.zeros(4),
            advantages,
        )

        self.assertAlmostEqual(loss.item(), -0.7, places=5)

    def test_actor_gradient(self):
        new_log_prob = torch.zeros(1, requires_grad=True)
        old_log_prob = torch.zeros(1, requires_grad=True)
        advantages = torch.ones(1, requires_grad=True)

        loss = ppo_actor_loss(
            new_log_prob, old_log_prob, advantages
        )

        loss.backward()

        self.assertAlmostEqual(
            new_log_prob.grad.item(), -1.0, places=5
        )

        self.assertIsNone(old_log_prob.grad)
        self.assertIsNone(advantages.grad)

    def test_clipped_gradient(self):
        new_log_prob = (
            torch.log(torch.tensor([1.5]))
            .requires_grad_()
        )

        loss = ppo_actor_loss(
            new_log_prob,
            torch.zeros(1),
            torch.tensor([4.0]),
        )

        loss.backward()

        self.assertAlmostEqual(
            new_log_prob.grad.item(), 0.0, places=5
        )

    def test_gae_backward_recursion(self):
        advantages, returns = compute_gae(
            rewards=torch.tensor([1.0, 2.0, 3.0]),
            values=torch.zeros(3),
            next_values=torch.zeros(3),
            terminated=torch.tensor([False, False, True]),
            truncated=torch.zeros(3, dtype=torch.bool),
            gamma=0.9,
            gae_lambda=0.8,
        )

        expected = torch.tensor([3.9952, 4.16, 3.0])

        torch.testing.assert_close(advantages, expected)
        torch.testing.assert_close(returns, expected)

    def test_zero_lambda(self):
        advantages, _ = compute_gae(
            rewards=torch.tensor([1.0, 2.0]),
            values=torch.zeros(2),
            next_values=torch.zeros(2),
            terminated=torch.tensor([False, True]),
            truncated=torch.zeros(2, dtype=torch.bool),
            gae_lambda=0.0,
        )

        torch.testing.assert_close(
            advantages, torch.tensor([1.0, 2.0])
        )

    def test_termination_blocks_bootstrap(self):
        advantages, _ = compute_gae(
            rewards=torch.tensor([2.0]),
            values=torch.tensor([1.0]),
            next_values=torch.tensor([100.0]),
            terminated=torch.tensor([True]),
            truncated=torch.tensor([False]),
        )

        self.assertAlmostEqual(
            advantages.item(), 1.0, places=5
        )

    def test_truncation_keeps_bootstrap(self):
        advantages, returns = compute_gae(
            rewards=torch.tensor([2.0]),
            values=torch.tensor([1.0]),
            next_values=torch.tensor([5.0]),
            terminated=torch.tensor([False]),
            truncated=torch.tensor([True]),
            gamma=0.9,
        )

        self.assertAlmostEqual(
            advantages.item(), 5.5, places=5
        )

        self.assertAlmostEqual(
            returns.item(), 6.5, places=5
        )

    def test_no_cross_episode_leakage(self):
        for terminated, truncated in [
            ([True, True], [False, False]),
            ([False, True], [True, False]),
        ]:
            advantages, _ = compute_gae(
                rewards=torch.tensor([1.0, 100.0]),
                values=torch.zeros(2),
                next_values=torch.zeros(2),
                terminated=torch.tensor(terminated),
                truncated=torch.tensor(truncated),
            )

            self.assertAlmostEqual(
                advantages[0].item(), 1.0, places=5
            )

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            ppo_actor_loss(
                torch.zeros(1),
                torch.zeros(1),
                torch.ones(1),
                epsilon=-0.2,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
