"""Generate lightweight README figures from accepted P2.08 CSV records."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

NAVY = "#071426"
CARD = "#0d2238"
GRID = "#31506a"
TEXT = "#eaf3fb"
MUTED = "#a9bfd3"
BLUE = "#4ea8de"
GREEN = "#5cc8a1"
ORANGE = "#f3a64a"

CONTROLLERS = [
    ("Classical", "Classical feedback", ORANGE),
    ("Fixed PPO", "Fixed PPO", BLUE),
    ("Randomized PPO", "Randomized PPO", GREEN),
]


def style_axes(ax, grid_axis="both"):
    """Apply the restrained portfolio visual style."""
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.grid(axis=grid_axis, color=GRID, alpha=0.45, linewidth=0.8)
    ax.set_axisbelow(True)


def save_robustness_benchmark():
    """Plot overall and turning-focused scenario reliability with Wilson CIs."""
    frame = pd.read_csv(RESULTS / "P2.08A_summary.csv")
    grouped = (
        frame.groupby("controller", as_index=False)[["success_count", "episodes"]]
        .sum()
        .set_index("controller")
    )
    scenarios = ["Ideal", "Reduced Turning", "Severe Turning", "Severe Both"]
    scenario_labels = ["Ideal", "Reduced\nTurning", "Severe\nTurning", "Severe\nBoth"]

    fig, (ax_overall, ax_scenario) = plt.subplots(
        1,
        2,
        figsize=(14, 6.2),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.65]},
    )
    fig.patch.set_facecolor(NAVY)
    style_axes(ax_overall, "x")
    style_axes(ax_scenario, "y")
    ax_scenario.grid(axis="x", visible=False)

    overall_rates = {}
    bars = ax_overall.barh(
        [label for _, label, _ in CONTROLLERS][::-1],
        [
            100.0
            * grouped.loc[key, "success_count"]
            / grouped.loc[key, "episodes"]
            for key, _, _ in CONTROLLERS
        ][::-1],
        color=[color for _, _, color in CONTROLLERS][::-1],
        height=0.56,
        edgecolor="none",
    )

    for bar, (key, _, _) in zip(bars, CONTROLLERS[::-1]):
        count = int(grouped.loc[key, "success_count"])
        episodes = int(grouped.loc[key, "episodes"])
        rate = 100.0 * count / episodes
        overall_rates[key] = rate
        ax_overall.text(
            rate + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}%  ({count}/{episodes})",
            va="center",
            ha="left",
            color=TEXT,
            fontsize=12,
            fontweight="bold",
        )

    ax_overall.set_xlim(0, 108)
    ax_overall.set_xticks([0, 20, 40, 60, 80, 100])
    ax_overall.set_xlabel("Overall success (%)", color=TEXT, fontsize=11, labelpad=9)
    ax_overall.set_title(
        "Overall held-out reliability",
        loc="left",
        color=TEXT,
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    ax_overall.text(
        0,
        1.015,
        "1,000 episodes per controller",
        transform=ax_overall.transAxes,
        color=MUTED,
        fontsize=10,
    )

    x = np.arange(len(scenarios))
    width = 0.25
    scenario_rates = {}
    for index, (key, label, color) in enumerate(CONTROLLERS):
        subset = frame[frame["controller"] == key].set_index("scenario")
        rates = np.array([100.0 * subset.loc[name, "success_rate"] for name in scenarios])
        lows = np.array([100.0 * subset.loc[name, "success_ci_low"] for name in scenarios])
        highs = np.array([100.0 * subset.loc[name, "success_ci_high"] for name in scenarios])
        positions = x + (index - 1) * width
        ax_scenario.bar(
            positions,
            rates,
            width=width,
            color=color,
            label=label,
            edgecolor="none",
        )
        ax_scenario.errorbar(
            positions,
            rates,
            yerr=np.vstack([rates - lows, highs - rates]),
            fmt="none",
            ecolor="#d9e8f3",
            elinewidth=1.2,
            capsize=3,
            alpha=0.9,
        )
        for position, rate in zip(positions, rates):
            ax_scenario.text(
                position,
                min(rate + 3.0, 103.0),
                f"{rate:.0f}%",
                ha="center",
                va="bottom",
                color=color,
                fontsize=8.5,
                fontweight="bold",
            )
        scenario_rates[key] = dict(zip(scenarios, rates))

    ax_scenario.set_xticks(x, scenario_labels)
    ax_scenario.set_ylim(0, 112)
    ax_scenario.set_yticks([0, 20, 40, 60, 80, 100])
    ax_scenario.set_ylabel("Scenario success (%)", color=TEXT, fontsize=11, labelpad=9)
    ax_scenario.set_title(
        "Turning-focused scenario comparison",
        loc="left",
        color=TEXT,
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    ax_scenario.text(
        0,
        1.015,
        "100 tasks per scenario  |  Wilson 95% intervals",
        transform=ax_scenario.transAxes,
        color=MUTED,
        fontsize=10,
    )
    ax_scenario.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
        labelcolor=TEXT,
        fontsize=10,
        ncol=3,
    )
    fig.tight_layout(pad=1.7)

    output = ASSETS / "portfolio_robustness_benchmark.png"
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output, overall_rates, scenario_rates


def save_portfolio_intervention():
    """Plot Severe Turning success under the controlled speed transformation."""
    frame = pd.read_csv(RESULTS / "P2.08B_intervention.csv")
    grouped = (
        frame.groupby(["controller", "speed_scale"], as_index=False)["success"]
        .mean()
        .sort_values(["controller", "speed_scale"])
    )

    scales = [1.0, 0.5, 0.25]
    x = list(range(len(scales)))
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=160)
    fig.patch.set_facecolor(NAVY)
    style_axes(ax)
    ax.grid(axis="y", color=GRID, alpha=0.45, linewidth=0.8)
    ax.grid(axis="x", visible=False)

    series = [
        ("Fixed PPO", BLUE, "o", -0.08),
        ("Randomized PPO", GREEN, "s", 0.08),
    ]
    for controller, color, marker, offset in series:
        subset = grouped[grouped["controller"] == controller].set_index("speed_scale")
        values = [100.0 * subset.loc[scale, "success"] for scale in scales]
        ax.plot(
            [value + offset for value in x],
            values,
            color=color,
            marker=marker,
            markersize=9,
            linewidth=3.2,
            label=controller,
        )
        for position, value in zip(x, values):
            vertical_offset = 6 if controller == "Fixed PPO" else -12
            ax.annotate(
                f"{value:.0f}%",
                (position + offset, value),
                xytext=(0, vertical_offset),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=10,
                fontweight="bold",
            )

    ax.set_xticks(x, ["1.00x", "0.50x", "0.25x"])
    ax.set_xlabel("Forward-speed scale", color=TEXT, fontsize=12, labelpad=10)
    ax.set_ylabel("Task success (%)", color=TEXT, fontsize=12, labelpad=10)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title(
        "Controlled speed intervention in Severe Turning",
        loc="left",
        color=TEXT,
        fontsize=20,
        fontweight="bold",
        pad=28,
    )
    ax.text(
        0,
        1.035,
        "Inference-time scaling  |  Same 100 held-out tasks  |  No retraining",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10.5,
    )
    ax.legend(
        loc="lower right",
        frameon=False,
        labelcolor=TEXT,
        fontsize=11,
    )
    fig.tight_layout(pad=1.6)

    output = ASSETS / "portfolio_speed_intervention.png"
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output, grouped


def save_failure_mechanism():
    """Plot accepted representative trajectories, heading error, and commands."""
    frame = pd.read_csv(RESULTS / "P2.08B_step_diagnostics.csv")
    subset = frame[
        (frame["scenario"] == "Severe Turning") & (frame["seed"] == 20000)
    ].copy()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), dpi=160)
    fig.patch.set_facecolor(NAVY)
    ax_trajectory, ax_heading, ax_linear, ax_angular = axes.ravel()
    for ax in axes.ravel():
        style_axes(ax, "both")

    statuses = {}
    goal = None
    for key, label, color in CONTROLLERS:
        data = subset[subset["controller"] == key].sort_values("time")
        if data.empty:
            continue
        raw_status = str(data.iloc[-1]["episode_status"])
        status_labels = {
            "SUCCESS": "Success",
            "TIMEOUT": "Timeout",
            "OUT_OF_BOUNDS": "Out of bounds",
        }
        status = status_labels.get(raw_status, raw_status)
        statuses[key] = status
        goal = (float(data.iloc[0]["goal_x"]), float(data.iloc[0]["goal_y"]))
        ax_trajectory.plot(
            data["x"],
            data["y"],
            color=color,
            linewidth=2.5,
            label=f"{label}: {status}",
        )
        ax_trajectory.scatter(
            data.iloc[-1]["x"],
            data.iloc[-1]["y"],
            color=color,
            marker="x",
            s=70,
            linewidths=2.2,
        )
        ax_heading.plot(
            data["time"],
            180.0 / np.pi * np.abs(data["alpha"]),
            color=color,
            linewidth=2.3,
        )
        ax_linear.plot(
            data["time"],
            data["v_cmd"],
            color=color,
            linewidth=2.2,
        )
        ax_angular.plot(
            data["time"],
            data["omega_cmd"],
            color=color,
            linewidth=2.2,
        )

    first = subset.sort_values("time").iloc[0]
    ax_trajectory.scatter(
        [first["x"]],
        [first["y"]],
        color=TEXT,
        edgecolor=NAVY,
        s=60,
        zorder=5,
        label="Start",
    )
    ax_trajectory.scatter(
        [goal[0]],
        [goal[1]],
        color="#f7d56b",
        marker="*",
        edgecolor=NAVY,
        s=180,
        zorder=5,
        label="Goal",
    )
    ax_trajectory.set_aspect("equal", adjustable="box")
    ax_trajectory.set_xlabel("x (m)", color=TEXT, fontsize=10)
    ax_trajectory.set_ylabel("y (m)", color=TEXT, fontsize=10)
    ax_trajectory.set_title(
        "Representative trajectory",
        loc="left",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
    )
    ax_trajectory.legend(
        loc="best",
        frameon=False,
        labelcolor=TEXT,
        fontsize=8.5,
    )

    ax_heading.set_xlabel("Time (s)", color=TEXT, fontsize=10)
    ax_heading.set_ylabel("Absolute heading error (deg)", color=TEXT, fontsize=10)
    ax_heading.set_title(
        "Heading-error evolution",
        loc="left",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
    )
    ax_linear.set_xlabel("Time (s)", color=TEXT, fontsize=10)
    ax_linear.set_ylabel("Linear command (m/s)", color=TEXT, fontsize=10)
    ax_linear.set_title(
        "Forward command",
        loc="left",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
    )
    ax_angular.set_xlabel("Time (s)", color=TEXT, fontsize=10)
    ax_angular.set_ylabel("Angular command (rad/s)", color=TEXT, fontsize=10)
    ax_angular.set_title(
        "Turning command",
        loc="left",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
    )

    fig.text(
        0.02,
        1.035,
        "Severe Turning failure mechanism  |  representative held-out seed 20000",
        ha="left",
        va="bottom",
        color=TEXT,
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.99,
        "Mobility response: k_v = 1.0, k_omega = 0.25  |  synchronized pre-step diagnostics",
        ha="left",
        va="bottom",
        color=MUTED,
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=1.8)

    output = ASSETS / "portfolio_failure_mechanism.png"
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output, statuses


def save_paired_evaluation():
    """Visualize the mutually exclusive Fixed/Randomized paired outcomes."""
    frame = pd.read_csv(RESULTS / "P2.08A_paired.csv")
    fixed = frame["success_fixed"].astype(bool)
    randomized = frame["success_randomized"].astype(bool)
    counts = {
        "Both success": int((fixed & randomized).sum()),
        "Both failure": int((~fixed & ~randomized).sum()),
        "Fixed PPO only": int((fixed & ~randomized).sum()),
        "Randomized PPO only": int((~fixed & randomized).sum()),
    }
    total = len(frame)

    fig, ax = plt.subplots(figsize=(9.6, 6.2), dpi=160)
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.2)
    ax.axis("off")

    cards = [
        (-0.5, 0.5, counts["Both success"], GREEN, "Both success"),
        (0.5, 0.5, counts["Fixed PPO only"], BLUE, "Fixed PPO only"),
        (-0.5, -0.5, counts["Randomized PPO only"], ORANGE, "Randomized PPO only"),
        (0.5, -0.5, counts["Both failure"], "#6f8192", "Both failure"),
    ]
    size = 0.78
    for x, y, count, color, label in cards:
        patch = FancyBboxPatch(
            (x - size / 2, y - size / 2),
            size,
            size,
            boxstyle="round,pad=0.025,rounding_size=0.055",
            facecolor=color,
            edgecolor="none",
            alpha=0.94,
        )
        ax.add_patch(patch)
        ax.text(
            x,
            y + 0.09,
            f"{count}",
            ha="center",
            va="center",
            color=NAVY,
            fontsize=27,
            fontweight="bold",
        )
        ax.text(
            x,
            y - 0.11,
            f"{100.0 * count / total:.1f}%  |  {label}",
            ha="center",
            va="center",
            color=NAVY,
            fontsize=10,
            fontweight="bold",
        )

    ax.text(0, 1.02, "Randomized PPO", ha="center", color=TEXT, fontsize=12, fontweight="bold")
    ax.text(-0.5, 0.85, "Success", ha="center", color=MUTED, fontsize=10)
    ax.text(0.5, 0.85, "Failure", ha="center", color=MUTED, fontsize=10)
    ax.text(-1.02, 0.5, "Fixed\nSuccess", ha="center", va="center", color=TEXT, fontsize=11, fontweight="bold")
    ax.text(-1.02, -0.5, "Fixed\nFailure", ha="center", va="center", color=TEXT, fontsize=11, fontweight="bold")
    ax.text(0, -1.04, "Fixed PPO", ha="center", color=TEXT, fontsize=12, fontweight="bold")

    ax.text(0, 1.17, "Paired PPO evaluation", ha="center", color=TEXT, fontsize=20, fontweight="bold")
    ax.text(
        0,
        1.105,
        "Domain Randomization outcome  |  1,000 held-out pairs  |  mutually exclusive counts",
        ha="center",
        color=MUTED,
        fontsize=10.5,
    )
    fig.tight_layout(pad=1.2)

    output = ASSETS / "portfolio_paired_evaluation.png"
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output, counts


def main():
    ASSETS.mkdir(exist_ok=True)
    robustness_path, overall_rates, scenario_rates = save_robustness_benchmark()
    failure_path, failure_statuses = save_failure_mechanism()
    intervention_path, intervention = save_portfolio_intervention()
    paired_path, paired_counts = save_paired_evaluation()

    print(f"Saved: {robustness_path}")
    for controller, rate in overall_rates.items():
        print(f"{controller} overall success: {rate:.1f}%")
    for controller, rates in scenario_rates.items():
        print(
            f"{controller} turning scenarios: "
            + ", ".join(f"{name}={value:.0f}%" for name, value in rates.items())
        )

    print(f"Saved: {failure_path}")
    for controller, status in failure_statuses.items():
        print(f"{controller} representative status: {status}")

    print(f"Saved: {intervention_path}")
    for row in intervention.itertuples(index=False):
        print(
            f"{row.controller}, scale={row.speed_scale:.2f}: "
            f"{100.0 * row.success:.0f}%"
        )

    print(f"Saved: {paired_path}")
    for outcome, count in paired_counts.items():
        print(f"{outcome}: {count}")


if __name__ == "__main__":
    main()
