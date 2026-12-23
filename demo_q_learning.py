from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from q_learning import (
    train,
    env_step,
    START_STATE,
    GOAL_STATE,
)


def evaluate_policy(Q, max_steps=100):
    """Evaluate the greedy policy without learning."""

    state = START_STATE
    trajectory = [state]
    total_reward = 0.0
    terminated = False

    for _ in range(max_steps):

        action = int(np.argmax(Q[state]))

        state, reward, terminated = env_step(
            state, action
        )

        trajectory.append(state)
        total_reward += reward

        if terminated:
            break

    return trajectory, total_reward, terminated


def main():

    Q, history = train(
        episodes=300,
        max_steps=100,
        alpha=0.2,
        gamma=0.9,
        epsilon=0.2,
        seed=42,
    )

    episodes = np.array([
        h["episode"] for h in history
    ])

    steps = np.array([
        h["steps"] for h in history
    ])

    rewards = np.array([
        h["total_reward"] for h in history
    ])

    successes = np.array([
        h["success"] for h in history
    ])

    window = 20

    avg_steps = np.convolve(
        steps, np.ones(window) / window, mode="valid"
    )

    avg_rewards = np.convolve(
        rewards, np.ones(window) / window, mode="valid"
    )

    trajectory, total_reward, success = evaluate_policy(Q)

    print("Final Q-table:")
    print(np.round(Q, 4))

    print("\nTraining summary:")
    print(f"Episodes: {len(history)}")
    print(f"First 20 mean steps: {steps[:20].mean():.2f}")
    print(f"Last 20 mean steps: {steps[-20:].mean():.2f}")
    print(f"Training success rate: {successes.mean():.2%}")

    print("\nGreedy policy evaluation:")
    print(f"Trajectory: {trajectory}")
    print(f"Success: {success}")
    print(f"Steps: {len(trajectory) - 1}")
    print(f"Total reward: {total_reward:.1f}")

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    fig.suptitle(
        "MoonLab-LearnDrive: Tabular Q-Learning",
        fontsize=17,
    )

    # Panel 1: Training efficiency
    ax = axes[0, 0]

    ax.plot(
        episodes, steps,
        color="gray", alpha=0.35,
        label="Raw steps",
    )

    ax.plot(
        episodes[window - 1:],
        avg_steps,
        color="royalblue",
        label="20-episode moving average",
    )

    ax.axhline(
        4, color="green", linestyle="--",
        label="Optimal: 4 steps",
    )

    ax.set_title("Learning Efficiency")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.legend()
    ax.grid(alpha=0.2)

    # Panel 2: Episode reward
    ax = axes[0, 1]

    ax.plot(
        episodes, rewards,
        color="gray", alpha=0.35,
        label="Raw reward",
    )

    ax.plot(
        episodes[window - 1:],
        avg_rewards,
        color="darkorange",
        label="20-episode moving average",
    )

    ax.axhline(
        7, color="green", linestyle="--",
        label="Optimal: +7",
    )

    ax.set_title("Undiscounted Episode Reward")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.legend()
    ax.grid(alpha=0.2)

    # Panel 3: Learned Q-table
    ax = axes[1, 0]

    image = ax.imshow(
        Q, cmap="viridis", aspect="auto"
    )

    ax.set_xticks(
        [0, 1], labels=["Left", "Right"]
    )

    ax.set_yticks(
        range(5),
        labels=[f"S{i}" for i in range(5)],
    )

    for s in range(5):
        for action in range(2):

            value = Q[s, action]

            color = (
                "white"
                if image.norm(value) < 0.5
                else "black"
            )

            ax.text(
                action, s, f"{value:.2f}",
                ha="center", va="center",
                color=color,
            )

    ax.set_title("Learned Action Values")
    fig.colorbar(image, ax=ax, label="Q-value")

    # Panel 4: Greedy policy trajectory
    ax = axes[1, 1]

    ax.plot(
        range(len(trajectory)),
        trajectory,
        "o-",
        color="royalblue",
        label="Greedy policy",
    )

    ax.axhline(
        GOAL_STATE,
        color="green",
        linestyle="--",
        label="Goal",
    )

    ax.set_title("Policy Evaluation")
    ax.set_xlabel("Step")
    ax.set_ylabel("State")
    ax.set_yticks(range(5))
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout(rect=(0, 0, 1, 0.96))

    output = (
        Path(__file__).resolve().parent
        / "results"
        / "P2.03_q_learning_demo.png"
    )

    output.parent.mkdir(exist_ok=True)

    fig.savefig(output, dpi=160)

    print(f"\nFigure saved to: {output}")

    plt.show()


if __name__ == "__main__":
    main()
