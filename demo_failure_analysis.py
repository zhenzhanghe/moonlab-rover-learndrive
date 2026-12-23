import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_failures import (
    RESULTS_DIR,
    CONTROLLERS,
    select_representative_seeds,
)

from rover_env import LunarRoverEnv


COLORS = {
    "Classical": "tab:orange",
    "Fixed PPO": "tab:blue",
    "Randomized PPO": "tab:green",
}

OUTCOME_COLORS = {
    "success_rate": "tab:green",
    "timeout_rate": "tab:gray",
    "out_of_bounds_rate": "tab:red",
}


def main():

    failure = pd.read_csv(
        RESULTS_DIR
        / "P2.08B_failure_summary.csv"
    )

    geometry = pd.read_csv(
        RESULTS_DIR
        / "P2.08B_initial_geometry.csv"
    )

    trace = pd.read_csv(
        RESULTS_DIR
        / "P2.08B_step_diagnostics.csv"
    )

    intervention = pd.read_csv(
        RESULTS_DIR
        / "P2.08B_intervention.csv"
    )

    scenarios = (
        failure["scenario"]
        .drop_duplicates()
        .tolist()
    )

    seed = select_representative_seeds(
        geometry
    )[0]

    severe_trace = trace[
        trace["scenario"].eq("Severe Turning")
        & trace["seed"].eq(seed)
    ]

    fig, axes = plt.subplots(
        4, 2,
        figsize=(19, 21),
        constrained_layout=True,
    )

    fig.suptitle(
        "MoonLab-LearnDrive: "
        "Failure Mechanism Analysis",
        fontsize=19,
    )

    # ==============================================
    # Figure 1: Failure outcomes
    # ==============================================

    ax = axes[0, 0]

    positions = np.arange(len(scenarios))
    width = 0.25

    for i, controller in enumerate(CONTROLLERS):

        subset = (
            failure[
                failure["controller"].eq(controller)
            ]
            .set_index("scenario")
            .reindex(scenarios)
        )

        bottom = np.zeros(len(scenarios))

        x = positions + (i - 1) * width

        for column, label in (
            ("success_rate", "Success"),
            ("timeout_rate", "Timeout"),
            ("out_of_bounds_rate", "Out of bounds"),
        ):

            values = (
                subset[column].to_numpy() * 100
            )

            ax.bar(
                x,
                values,
                width=width,
                bottom=bottom,
                color=OUTCOME_COLORS[column],
                label=label if i == 0 else None,
            )

            bottom += values

        for xpos in x:

            ax.text(
                xpos,
                102,
                ("C", "F", "R")[i],
                ha="center",
                fontsize=7,
            )

    ax.set_xticks(
        positions,
        scenarios,
        rotation=35,
        ha="right",
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Episode proportion (%)")
    ax.set_title("Failure outcomes (C / F / R)")
    ax.legend(fontsize=8)

    # ==============================================
    # Figure 2: Gain ratio vs success
    # ==============================================

    ax = axes[0, 1]

    finite = failure[
        np.isfinite(failure["gain_ratio"])
        & failure["gain_ratio"].gt(0)
    ]

    for controller in CONTROLLERS:

        subset = finite[
            finite["controller"].eq(controller)
        ]

        ax.scatter(
            subset["gain_ratio"],
            subset["success_rate"] * 100,
            label=controller,
            color=COLORS[controller],
            alpha=0.8,
            s=55,
        )

    ax.set_xscale("log", base=2)

    ax.set_xticks(
        [0.25, 0.5, 1, 2, 4],
        ["0.25", "0.5", "1", "2", "4"],
    )

    ax.set_xlabel("Gain ratio: k_v / k_omega")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Dynamics imbalance vs success")
    ax.legend(fontsize=8)

    # ==============================================
    # Figure 3: Initial heading error
    # ==============================================

    ax = axes[1, 0]

    subset = geometry[
        geometry["scenario"].eq("Severe Turning")
    ]

    bins = [
        "0-30",
        "30-60",
        "60-90",
        "90-120",
        "120-150",
        "150-180",
    ]

    positions = np.arange(len(bins))

    for i, controller in enumerate(CONTROLLERS):

        group = (
            subset[
                subset["controller"].eq(controller)
            ]
            .groupby("heading_bin")
            .agg(
                rate=("success", "mean"),
                n=("success", "size"),
            )
            .reindex(bins)
        )

        x = positions + (i - 1) * width

        ax.bar(
            x,
            group["rate"] * 100,
            width=width,
            color=COLORS[controller],
            label=controller,
        )

        for xpos, rate, n in zip(
            x,
            group["rate"],
            group["n"],
        ):

            if pd.notna(rate):

                ax.text(
                    xpos,
                    rate * 100 + 2,
                    f"n={int(n)}",
                    fontsize=6,
                    ha="center",
                )

    ax.set_xticks(positions, bins)
    ax.set_ylim(0, 115)
    ax.set_xlabel("Initial absolute heading error (deg)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Severe Turning: initial heading")
    ax.legend(fontsize=8)

    # ==============================================
    # Figure 4: Representative trajectories
    # ==============================================

    ax = axes[1, 1]

    for controller in CONTROLLERS:

        group = severe_trace[
            severe_trace["controller"].eq(controller)
        ].sort_values("step")

        x = np.append(
            group["x"].to_numpy(),
            group["next_x"].iloc[-1],
        )

        y = np.append(
            group["y"].to_numpy(),
            group["next_y"].iloc[-1],
        )

        status = group["episode_status"].iloc[0]

        ax.plot(
            x, y,
            color=COLORS[controller],
            label=f"{controller}: {status}",
        )

        ax.scatter(
            x[-1], y[-1],
            marker="x",
            color=COLORS[controller],
        )

    first = severe_trace.iloc[0]

    ax.scatter(
        first["x"],
        first["y"],
        color="black",
        label="Start",
    )

    ax.scatter(
        first["goal_x"],
        first["goal_y"],
        color="red",
        marker="*",
        s=150,
        label="Goal",
    )

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"Severe Turning: seed {seed}")
    ax.legend(fontsize=8)

    # ==============================================
    # Figure 5: Control commands
    # ==============================================

    ax = axes[2, 0]

    ax_right = ax.twinx()

    for controller in CONTROLLERS:

        group = severe_trace[
            severe_trace["controller"].eq(controller)
        ].sort_values("step")

        ax.plot(
            group["time"],
            group["v_cmd"],
            color=COLORS[controller],
            label=f"{controller}: v",
        )

        ax_right.plot(
            group["time"],
            group["omega_cmd"],
            color=COLORS[controller],
            linestyle="--",
            label=f"{controller}: omega",
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Linear command (m/s)")
    ax_right.set_ylabel("Angular command (rad/s)")

    ax.set_ylim(-0.05, 1.05)
    ax_right.set_ylim(-1.6, 1.6)

    ax.set_title(
        "Control commands: solid v / dashed omega"
    )

    handles1, labels1 = (
        ax.get_legend_handles_labels()
    )

    handles2, labels2 = (
        ax_right.get_legend_handles_labels()
    )

    ax.legend(
        handles1 + handles2,
        labels1 + labels2,
        fontsize=7,
        ncol=2,
    )

    # ==============================================
    # Figure 6: Heading error dynamics
    # ==============================================

    ax = axes[2, 1]

    ax_right = ax.twinx()

    for controller in CONTROLLERS:

        group = severe_trace[
            severe_trace["controller"].eq(controller)
        ].sort_values("step")

        ax.plot(
            group["time"],
            np.degrees(np.abs(group["alpha"])),
            color=COLORS[controller],
            label=f"{controller}: |alpha|",
        )

        ax_right.plot(
            group["time"],
            group["heading_growth"],
            color=COLORS[controller],
            linestyle="--",
            alpha=0.65,
        )

    ax_right.axhline(
        0,
        color="black",
        linestyle=":",
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Absolute heading error (deg)")
    ax_right.set_ylabel("Heading growth (rad²/s)")

    ax.set_title(
        "Heading error: solid error / dashed growth"
    )

    ax.legend(fontsize=8)

    # ==============================================
    # Figure 7: Speed intervention
    # ==============================================

    ax = axes[3, 0]

    for controller in (
        "Fixed PPO",
        "Randomized PPO",
    ):

        group = (
            intervention[
                intervention["controller"].eq(
                    controller
                )
            ]
            .groupby("speed_scale")["success"]
            .mean()
            .sort_index()
        )

        ax.plot(
            group.index,
            group * 100,
            marker="o",
            color=COLORS[controller],
            label=controller,
        )

    ax.set_xticks([0.25, 0.5, 1.0])
    ax.invert_xaxis()
    ax.set_ylim(0, 110)
    ax.set_xlabel("Forward speed scale")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Severe Turning: speed intervention")
    ax.legend(fontsize=8)

    # ==============================================
    # Figure 8: No Turning geometry
    # ==============================================

    ax = axes[3, 1]

    no_turn = geometry[
        geometry["scenario"].eq("No Turning")
    ]

    candidates = no_turn[
        no_turn["success"]
    ]

    if candidates.empty:

        candidates = no_turn[
            no_turn["ray_reachable"]
        ]

    if candidates.empty:

        ax.text(
            0.5, 0.5,
            "No ray-reachable held-out task",
            transform=ax.transAxes,
            ha="center",
        )

    else:

        row = candidates.sort_values(
            "seed"
        ).iloc[0]

        x = row["initial_x"]
        y = row["initial_y"]
        theta = row["initial_theta"]

        gx = row["goal_x"]
        gy = row["goal_y"]

        length = row["recovered_distance"] + 0.5

        ax.plot(
            [x, x + length * math.cos(theta)],
            [y, y + length * math.sin(theta)],
            linestyle="--",
            color="black",
            label="Forward ray",
        )

        ax.scatter(
            x, y,
            color="black",
            label="Start",
        )

        ax.scatter(
            gx, gy,
            marker="*",
            color="red",
            s=150,
            label="Goal",
        )

        env = LunarRoverEnv()

        tolerance = env.goal_tol

        env.close()

        circle = plt.Circle(
            (gx, gy),
            tolerance,
            color="red",
            alpha=0.2,
            label="Goal tolerance",
        )

        ax.add_patch(circle)

        projection = max(
            0.0,
            row["forward_projection"],
        )

        closest_x = (
            x + projection * math.cos(theta)
        )

        closest_y = (
            y + projection * math.sin(theta)
        )

        ax.plot(
            [gx, closest_x],
            [gy, closest_y],
            color="tab:purple",
            label="Ray distance",
        )

        ax.set_title(
            f"No Turning: seed {int(row['seed'])}, "
            f"ray distance="
            f"{row['forward_ray_distance']:.3f} m"
        )

        ax.legend(fontsize=8)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")

    for ax in axes.flat:

        ax.grid(
            True,
            alpha=0.2,
        )

    path = (
        RESULTS_DIR
        / "P2.08B_failure_analysis.png"
    )

    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight",
    )

    print(f"Saved: {path}")

    plt.show()


if __name__ == "__main__":
    main()