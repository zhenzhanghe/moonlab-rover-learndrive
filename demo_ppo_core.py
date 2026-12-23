
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ppo_core import ppo_actor_loss, compute_gae


def main():

    ratios = torch.linspace(0.1, 2.0, 200)

    epsilon = 0.2

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Plot 1 and 2: PPO objective.

    for ax, advantage in zip(
        axes[0], [4.0, -4.0]
    ):
        raw = ratios * advantage

        objective = np.array([
            -ppo_actor_loss(
                ratio.reshape(1).log(),
                torch.zeros(1),
                torch.tensor([advantage]),
                epsilon,
            ).item()
            for ratio in ratios
        ])

        ax.plot(
            ratios.numpy(),
            raw.numpy(),
            "--",
            label="Unclipped objective",
        )

        ax.plot(
            ratios.numpy(),
            objective,
            linewidth=2,
            label="PPO objective",
        )

        ax.axvspan(
            1 - epsilon,
            1 + epsilon,
            alpha=0.12,
        )

        ax.axvline(1.0, linestyle=":", alpha=0.6)

        ax.set_title(f"Advantage = {advantage:+.1f}")
        ax.set_xlabel("Probability ratio")
        ax.set_ylabel("Objective")
        ax.legend()
        ax.grid(alpha=0.2)

    # Plot 3: GAE future TD-error weights.

    offsets = np.arange(20)
    gamma = 0.99

    for lam in [0.0, 0.5, 0.95, 1.0]:

        weights = (gamma * lam) ** offsets

        axes[1, 0].plot(
            offsets,
            weights,
            marker="o",
            markersize=3,
            label=f"lambda={lam}",
        )

    axes[1, 0].set_title("GAE future TD-error weights")
    axes[1, 0].set_xlabel("Future step offset")
    axes[1, 0].set_ylabel("Weight")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.2)

    # Plot 4: Delayed reward and GAE.

    rewards = torch.tensor([-1.0, -1.0, -1.0, 10.0])

    advantages, returns = compute_gae(
        rewards=rewards,
        values=torch.zeros(4),
        next_values=torch.zeros(4),
        terminated=torch.tensor(
            [False, False, False, True]
        ),
        truncated=torch.zeros(4, dtype=torch.bool),
        gamma=0.99,
        gae_lambda=0.95,
    )

    steps = np.arange(4)

    axes[1, 1].bar(
        steps - 0.18,
        rewards.numpy(),
        width=0.36,
        label="TD error (zero value estimates)",
    )

    axes[1, 1].bar(
        steps + 0.18,
        advantages.numpy(),
        width=0.36,
        label="GAE advantage",
    )

    axes[1, 1].axhline(0, linewidth=0.8)
    axes[1, 1].set_title("Delayed reward propagation")
    axes[1, 1].set_xlabel("Time step")
    axes[1, 1].set_ylabel("Value")
    axes[1, 1].set_xticks(steps)
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.2)

    fig.suptitle(
        "MoonLab-LearnDrive: PPO Core Principles",
        fontsize=15,
    )

    fig.tight_layout()

    output = (
        Path(__file__).resolve().parent
        / "results"
        / "P2.05_ppo_core_demo.png"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output, dpi=180, bbox_inches="tight")

    print("MoonLab-LearnDrive: PPO Core Practice")

    batch_loss = ppo_actor_loss(
        torch.tensor([1.5, 0.5, 1.1, 0.9]).log(),
        torch.zeros(4),
        torch.tensor([4.0, -3.0, 2.0, -2.0]),
    )

    print(f"Batch actor loss: {batch_loss.item():.6f}")
    print("Rewards:", rewards.numpy())
    print("GAE advantages:", advantages.numpy().round(4))
    print("Value targets:", returns.numpy().round(4))
    print(f"Figure saved to: {output}")

    plt.show()


if __name__ == "__main__":
    main()
