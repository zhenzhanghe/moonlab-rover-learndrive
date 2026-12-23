
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from rover_env import LunarRoverEnv
from train_ppo import ROOT, evaluate_episode
from compare_controllers import ClassicalPolicy


def main():

    results = ROOT / "results"

    summary = pd.read_csv(
        results / "P2.06_comparison_summary.csv"
    )

    paired = pd.read_csv(
        results / "P2.06_comparison_paired.csv"
    )

    model = PPO.load(
        ROOT / "checkpoints" / "P2.06_ppo_fixed",
        device="cpu",
    )

    colors = ["tab:orange", "tab:blue"]

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    fig.suptitle(
        "MoonLab-LearnDrive: Classical vs PPO",
        fontsize=16,
    )

    # 1. Success rate

    ax = axes[0, 0]

    bars = ax.bar(
        summary["controller"],
        summary["success_rate"] * 100,
        color=colors,
    )

    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Task success rate")
    ax.grid(axis="y", alpha=0.3)

    # 2. Successful episode time

    ax = axes[0, 1]

    bars = ax.bar(
        summary["controller"],
        summary["mean_success_time"],
        color=colors,
    )

    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylabel("Time (s)")
    ax.set_title("Mean successful episode time")
    ax.grid(axis="y", alpha=0.3)

    # 3. Paired time differences

    ax = axes[1, 0]

    valid = paired.dropna(
        subset=["delta_time"]
    )

    ax.bar(
        np.arange(len(valid)),
        valid["delta_time"],
        color=[
            "tab:blue" if d < 0 else "tab:orange"
            for d in valid["delta_time"]
        ],
    )

    ax.axhline(0, color="black", linewidth=1)

    ax.set_title(
        f"Paired time differences (n={len(valid)})"
    )

    ax.set_xlabel("Jointly successful pair index")
    ax.set_ylabel("PPO - Classical (s)")
    ax.grid(axis="y", alpha=0.3)

    # 4. Paired trajectory

    ax = axes[1, 1]

    env = LunarRoverEnv()
    classical = ClassicalPolicy(env)

    seed = 10000

    try:

        records = [
            evaluate_episode(classical, env, seed),
            evaluate_episode(model, env, seed),
        ]

    finally:
        env.close()

    for record, name, color in zip(
        records,
        ["Classical", "PPO"],
        colors,
    ):

        trajectory = record["trajectory"]

        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color=color,
            label=(
                f"{name}: {record['status']}, "
                f"{record['elapsed_time']:.1f}s"
            ),
        )

        ax.scatter(
            *trajectory[-1],
            marker="x",
            color=color,
            s=70,
        )

    ax.scatter(
        *records[0]["trajectory"][0],
        color="black",
        label="Start",
    )

    goal = records[0]["goal"]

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
            linestyle="--",
            color="green",
        )
    )

    ax.set_title(f"Paired trajectory: seed {seed}")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-5.2, 5.2)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()

    path = results / "P2.06_controller_comparison.png"

    fig.savefig(path, dpi=160)

    print("Figure saved to:", path)

    plt.show()


if __name__ == "__main__":
    main()
