
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_ppo import ROOT, EVAL_SEEDS

from evaluate_robustness import (
    SCENARIOS,
    load_fixed_policy,
    evaluate_scenario,
)


CLASSICAL_COLOR = "tab:orange"
PPO_COLOR = "tab:blue"

SHORT_NAMES = [
    "Ideal",
    "Reduced\nDrive",
    "Reduced\nTurning",
    "Reduced\nBoth",
    "No\nTurning",
]


def main():

    results = ROOT / "results"

    summary = pd.read_csv(
        results / "P2.07A_robustness_summary.csv"
    )

    scenarios = list(SCENARIOS)

    classical = (
        summary[summary["controller"] == "Classical"]
        .set_index("scenario")
        .loc[scenarios]
    )

    ppo = (
        summary[summary["controller"] == "Fixed PPO"]
        .set_index("scenario")
        .loc[scenarios]
    )

    x = np.arange(len(scenarios))
    width = 0.36

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10),
        constrained_layout=True,
    )

    fig.suptitle(
        "MoonLab-LearnDrive: Fixed Policy Robustness",
        fontsize=17,
    )

    # -----------------------------------------
    # 1. Success rate
    # -----------------------------------------

    ax = axes[0, 0]

    for offset, data, name, color in (
        (-width / 2, classical,
         "Classical", CLASSICAL_COLOR),

        (width / 2, ppo,
         "Fixed PPO", PPO_COLOR),
    ):

        values = data["success_rate"] * 100

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=name,
            color=color,
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=9,
        )

    ax.set_title("Task success rate")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 115)
    ax.set_xticks(x, SHORT_NAMES)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # -----------------------------------------
    # 2. Mean successful episode time
    # -----------------------------------------

    ax = axes[0, 1]

    for offset, data, name, color in (
        (-width / 2, classical,
         "Classical", CLASSICAL_COLOR),

        (width / 2, ppo,
         "Fixed PPO", PPO_COLOR),
    ):

        values = data[
            "mean_success_time"
        ].to_numpy(dtype=float)

        valid = np.isfinite(values)

        bars = ax.bar(
            x[valid] + offset,
            values[valid],
            width,
            label=name,
            color=color,
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

        for i in np.flatnonzero(~valid):

            ax.text(
                x[i] + offset,
                0.4,
                "N/A",
                ha="center",
                rotation=90,
                fontsize=9,
                color=color,
            )

    ax.set_title("Mean successful episode time")
    ax.set_ylabel("Time (s)")
    ax.set_ylim(0, 33)
    ax.set_xticks(x, SHORT_NAMES)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # -----------------------------------------
    # 3. Fixed PPO episode outcomes
    # -----------------------------------------

    ax = axes[1, 0]

    bottom = np.zeros(len(scenarios))

    for column, name, color in (
        ("success_rate", "Success", "tab:green"),
        ("out_of_bounds_rate",
         "Out of bounds", "tab:red"),
        ("timeout_rate", "Timeout", "tab:gray"),
    ):

        values = (
            ppo[column].to_numpy(dtype=float)
            * 100
        )

        ax.bar(
            x,
            values,
            bottom=bottom,
            color=color,
            label=name,
        )

        bottom += values

    ax.set_title("Fixed PPO: episode outcomes")
    ax.set_ylabel("Episode proportion (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(x, SHORT_NAMES)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # -----------------------------------------
    # 4. Paired trajectory
    # -----------------------------------------

    ax = axes[1, 1]

    scenario = "Reduced Turning"
    k_v, k_omega = SCENARIOS[scenario]

    seed = EVAL_SEEDS[0]

    model = load_fixed_policy()

    records = evaluate_scenario(
        model,
        scenario,
        k_v,
        k_omega,
        seeds=(seed,),
    )

    for record in records:

        trajectory = record["trajectory"]

        color = (
            CLASSICAL_COLOR
            if record["controller"] == "Classical"
            else PPO_COLOR
        )

        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color=color,
            linewidth=2,
            label=(
                f"{record['controller']}: "
                f"{record['status']}, "
                f"{record['elapsed_time']:.1f}s"
            ),
        )

        ax.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            color=color,
            marker="x",
            s=60,
        )

    start = records[0]["trajectory"][0]
    goal = records[0]["goal"]

    ax.scatter(
        start[0], start[1],
        color="black",
        label="Start",
        zorder=5,
    )

    ax.scatter(
        goal[0], goal[1],
        color="green",
        marker="*",
        s=180,
        label="Goal",
        zorder=5,
    )

    ax.set_title(
        f"{scenario}: seed {seed}"
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    output = results / "P2.07A_robustness.png"

    fig.savefig(
        output,
        dpi=180,
        bbox_inches="tight",
    )

    print("\nRepresentative trajectory:")

    for record in records:

        print(
            record["controller"],
            record["status"],
            f"time={record['elapsed_time']:.3f}s",
            f"error={record['final_error']:.3f}m",
        )

    print("\nFigure saved to:", output)

    plt.show()


if __name__ == "__main__":
    main()
