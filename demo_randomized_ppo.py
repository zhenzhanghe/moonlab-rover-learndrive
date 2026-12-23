
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_ppo import ROOT, EVAL_SEEDS

from evaluate_randomized_ppo import (
    SCENARIOS,
    CONTROLLERS,
    load_policies,
    evaluate_scenario,
)


COLORS = {
    "Classical": "tab:orange",
    "Fixed PPO": "tab:blue",
    "Randomized PPO": "tab:green",
}


def grouped_bars(
    ax,
    summary,
    metric,
    scenarios,
    scale=1.0,
):

    x = np.arange(len(scenarios))
    width = 0.25

    for i, controller in enumerate(CONTROLLERS):

        selected = summary[
            summary["controller"] == controller
        ].set_index("scenario")

        values = (
            selected.reindex(scenarios)[metric]
            .to_numpy(dtype=float) * scale
        )

        positions = x + (i - 1) * width

        ax.bar(
            positions,
            values,
            width=width,
            label=controller,
            color=COLORS[controller],
        )

        for pos, value in zip(positions, values):

            if np.isnan(value):

                ax.annotate(
                    "N/A",
                    (pos, 0),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    rotation=90,
                )

    ax.set_xticks(x)

    ax.set_xticklabels(
        scenarios,
        rotation=35,
        ha="right",
    )

    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)


def main():

    results = ROOT / "results"

    summary = pd.read_csv(
        results / "P2.07C_summary.csv"
    )

    paired = pd.read_csv(
        results / "P2.07C_paired.csv"
    )

    fixed_history = pd.read_csv(
        results / "P2.06_ppo_history.csv"
    )

    randomized_history = pd.read_csv(
        results / "P2.07B_ppo_history.csv"
    )

    dynamics = pd.read_csv(
        results / "P2.07B_dynamics_samples.csv"
    )

    scenarios = list(SCENARIOS)

    fig, axes = plt.subplots(
        4, 2,
        figsize=(19, 20),
        constrained_layout=True,
    )

    fig.suptitle(
        "MoonLab-LearnDrive: "
        "Domain Randomization and Robustness",
        fontsize=20,
    )

    # 1. Success rate

    ax = axes[0, 0]

    grouped_bars(
        ax,
        summary,
        "success_rate",
        scenarios,
        scale=100.0,
    )

    ax.set_title("Task success rate")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)

    # 2. Successful episode time

    ax = axes[0, 1]

    grouped_bars(
        ax,
        summary,
        "mean_success_time",
        scenarios,
    )

    ax.set_title("Mean successful episode time")
    ax.set_ylabel("Time (s)")

    # 3. Out-of-distribution performance

    ax = axes[1, 0]

    severe = [
        "Severe Drive",
        "Severe Turning",
        "Severe Both",
    ]

    grouped_bars(
        ax,
        summary,
        "success_rate",
        severe,
        scale=100.0,
    )

    ax.set_title("Out-of-distribution success")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)

    # 4. Paired time difference

    ax = axes[1, 1]

    values = []
    positions = []

    for i, scenario in enumerate(scenarios):

        selected = paired.loc[
            paired["scenario"] == scenario,
            "delta_time",
        ].dropna()

        if not selected.empty:

            values.append(selected.to_numpy())
            positions.append(i)

        else:

            ax.annotate(
                "N/A",
                (i, 0),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    if values:

        ax.boxplot(
            values,
            positions=positions,
            widths=0.55,
            manage_ticks=False,
        )

    ax.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks(np.arange(len(scenarios)))

    ax.set_xticklabels(
        scenarios,
        rotation=35,
        ha="right",
    )

    ax.set_title(
        "Paired time difference "
        "(Randomized - Fixed)"
    )

    ax.set_ylabel("Delta time (s)")
    ax.grid(axis="y", alpha=0.2)

    # 5. Learning curves

    ax = axes[2, 0]

    for name, history in (
        ("Fixed PPO", fixed_history),
        ("Randomized PPO", randomized_history),
    ):

        ax.plot(
            history["timesteps"],
            history["success_rate"] * 100.0,
            marker="o",
            label=name,
            color=COLORS[name],
        )

    ax.set_title("Ideal evaluation learning curves")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)
    ax.legend()
    ax.grid(alpha=0.2)

    # 6. Actual dynamics samples

    ax = axes[2, 1]

    ax.scatter(
        dynamics["k_v"],
        dynamics["k_omega"],
        s=7,
        alpha=0.3,
        color=COLORS["Randomized PPO"],
        label="Training resets",
    )

    for name, (k_v, k_omega) in SCENARIOS.items():

        ax.scatter(
            k_v,
            k_omega,
            marker="x",
            color="black",
            s=50,
        )

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Drive gain")
    ax.set_ylabel("Turning gain")
    ax.set_title("Training dynamics and test points")
    ax.legend()
    ax.grid(alpha=0.2)

    # 7. Representative trajectories

    ax = axes[3, 0]

    fixed, randomized = load_policies()

    scenario = "Severe Turning"
    seed = EVAL_SEEDS[0]

    k_v, k_omega = SCENARIOS[scenario]

    records = evaluate_scenario(
        fixed,
        randomized,
        scenario,
        k_v,
        k_omega,
        seeds=(seed,),
    )

    for record in records:

        trajectory = record["trajectory"]

        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color=COLORS[record["controller"]],
            label=(
                f"{record['controller']}: "
                f"{record['status']}, "
                f"{record['elapsed_time']:.1f}s"
            ),
        )

        ax.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            marker="x",
            color=COLORS[record["controller"]],
        )

    goal = records[0]["goal"]
    start = records[0]["trajectory"][0]

    ax.scatter(
        *start,
        color="black",
        label="Start",
    )

    ax.scatter(
        *goal,
        marker="*",
        s=180,
        color="red",
        label="Goal",
    )

    ax.set_title(
        f"{scenario}: seed {seed}"
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # 8. Randomized PPO outcomes

    ax = axes[3, 1]

    selected = summary[
        summary["controller"] == "Randomized PPO"
    ].set_index("scenario").reindex(scenarios)

    x = np.arange(len(scenarios))
    bottom = np.zeros(len(scenarios))

    for metric, label, color in (
        ("success_rate", "Success", "tab:green"),
        ("out_of_bounds_rate", "Out of bounds", "tab:red"),
        ("timeout_rate", "Timeout", "gray"),
    ):

        values = (
            selected[metric].to_numpy() * 100.0
        )

        ax.bar(
            x,
            values,
            bottom=bottom,
            label=label,
            color=color,
        )

        bottom += values

    ax.set_xticks(x)

    ax.set_xticklabels(
        scenarios,
        rotation=35,
        ha="right",
    )

    ax.set_title("Randomized PPO episode outcomes")
    ax.set_ylabel("Episode proportion (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)

    output = (
        results / "P2.07C_robustness_comparison.png"
    )

    fig.savefig(
        output,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", output)


if __name__ == "__main__":
    main()
