
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from rover_env import LunarRoverEnv
from train_ppo import ROOT, evaluate_episode


def main():

    results_dir = ROOT / "results"
    checkpoints_dir = ROOT / "checkpoints"

    history = pd.read_csv(
        results_dir / "P2.06_ppo_history.csv"
    )

    untrained = PPO.load(
        checkpoints_dir / "P2.06_ppo_untrained",
        device="cpu",
    )

    trained = PPO.load(
        checkpoints_dir / "P2.06_ppo_fixed",
        device="cpu",
    )

    # Fixed visualization seed.
    # Do not select the best-looking trajectory.
    seed = 10000

    env = LunarRoverEnv()

    try:
        before = evaluate_episode(
            untrained, env, seed
        )

        after = evaluate_episode(
            trained, env, seed
        )

    finally:
        env.close()

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    fig.suptitle(
        "MoonLab-LearnDrive: PPO Training",
        fontsize=16,
    )

    # 1. Evaluation success rate
    ax = axes[0, 0]

    ax.plot(
        history["timesteps"],
        history["success_rate"] * 100,
        marker="o",
    )

    ax.set_title("Evaluation success rate")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.3)

    # 2. Mean evaluation reward
    ax = axes[0, 1]

    ax.plot(
        history["timesteps"],
        history["mean_reward"],
        marker="o",
        color="tab:orange",
    )

    ax.set_title("Mean evaluation reward")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Episode reward")
    ax.grid(alpha=0.3)

    # 3. Mean final position error
    ax = axes[1, 0]

    ax.plot(
        history["timesteps"],
        history["mean_final_error"],
        marker="o",
        color="tab:green",
    )

    ax.axhline(
        0.15,
        color="gray",
        linestyle="--",
        label="Success tolerance",
    )

    ax.set_title("Mean final position error")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Distance (m)")
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. Paired trajectory comparison
    ax = axes[1, 1]

    for record, name, color in [
        (before, "Untrained", "tab:red"),
        (after, "Trained", "tab:blue"),
    ]:

        trajectory = record["trajectory"]

        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color=color,
            label=f"{name} ({record['status']})",
        )

        ax.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            color=color,
            marker="x",
            s=70,
        )

    start = before["trajectory"][0]
    goal = before["goal"]

    ax.scatter(
        *start, color="black", label="Start"
    )

    ax.scatter(
        *goal,
        color="green",
        marker="*",
        s=160,
        label="Goal",
    )

    ax.add_patch(
        plt.Circle(
            goal,
            0.15,
            fill=False,
            color="green",
            linestyle="--",
        )
    )

    ax.set_title(f"Paired trajectory: seed {seed}")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-5.2, 5.2)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    path = results_dir / "P2.06_ppo_training.png"

    fig.savefig(path, dpi=160)

    for name, record in [
        ("Untrained", before),
        ("Trained", after),
    ]:
        print(f"\n{name} policy")
        print("Status:", record["status"])
        print("Steps:", record["steps"])
        print("Final error:", record["final_error"])
        print("Total reward:", record["total_reward"])

    print("\nFigure saved to:", path)

    plt.show()


if __name__ == "__main__":
    main()
