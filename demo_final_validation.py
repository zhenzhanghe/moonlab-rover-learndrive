
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_ppo import ROOT

from evaluate_randomized_ppo import SCENARIOS


CONTROLLERS = (
    "Classical",
    "Fixed PPO",
    "Randomized PPO",
)

COLORS = {
    "Classical": "tab:orange",
    "Fixed PPO": "tab:blue",
    "Randomized PPO": "tab:green",
}

DOMAINS = (
    "In Distribution",
    "Training Boundary",
    "Out of Distribution",
    "Extreme Failure",
)

SCENARIO_NAMES = tuple(SCENARIOS)

RESULTS = ROOT / "results"


def load_results():

    summary = pd.read_csv(
        RESULTS / "P2.08A_summary.csv"
    )

    paired = pd.read_csv(
        RESULTS / "P2.08A_paired.csv"
    )

    domain = pd.read_csv(
        RESULTS / "P2.08A_domain_summary.csv"
    )

    # Locate the historical scenario summary
    # without assuming one exact filename.

    candidates = []

    for path in sorted(
        RESULTS.glob("P2.07C*.csv")
    ):

        columns = pd.read_csv(
            path, nrows=0
        ).columns

        required = {
            "scenario",
            "controller",
            "success_rate",
            "mean_success_time",
        }

        if required.issubset(columns):

            frame = pd.read_csv(path)

            if (
                len(frame) == 30
                and not frame.duplicated(
                    ["scenario", "controller"]
                ).any()
                and set(frame["scenario"])
                == set(SCENARIO_NAMES)
                and set(frame["controller"])
                == set(CONTROLLERS)
            ):

                candidates.append(frame)

    if len(candidates) != 1:

        raise RuntimeError(
            "Expected exactly one P2.07C "
            "historical scenario summary."
        )

    historical = candidates[0]

    return summary, paired, domain, historical


def format_axis(ax, labels):

    ax.set_xticks(
        np.arange(len(labels))
    )

    ax.set_xticklabels(
        labels,
        rotation=30,
        ha="right",
        fontsize=8,
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.set_axisbelow(True)


def controller_rows(
    frame,
    controller,
    group_column,
    labels,
):

    selected = frame[
        frame["controller"] == controller
    ]

    return (
        selected
        .set_index(group_column)
        .loc[list(labels)]
    )


# --------------------------------------------------
# 1 and 2: Success rates with Wilson intervals
# --------------------------------------------------

def plot_success_ci(
    ax,
    frame,
    group_column,
    labels,
    title,
):

    x = np.arange(len(labels))
    width = 0.25

    for i, controller in enumerate(
        CONTROLLERS
    ):

        selected = controller_rows(
            frame,
            controller,
            group_column,
            labels,
        )

        rates = (
            selected["success_rate"]
            .to_numpy() * 100.0
        )

        low = (
            selected["success_ci_low"]
            .to_numpy() * 100.0
        )

        high = (
            selected["success_ci_high"]
            .to_numpy() * 100.0
        )

        errors = np.vstack([
            np.maximum(0.0, rates - low),
            np.maximum(0.0, high - rates),
        ])

        ax.bar(
            x + (i - 1) * width,
            rates,
            width=width,
            color=COLORS[controller],
            label=controller,
            yerr=errors,
            capsize=2,
            error_kw={
                "elinewidth": 0.8,
                "capthick": 0.8,
            },
        )

    ax.set_title(title)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)

    format_axis(ax, labels)

    ax.legend(fontsize=7)


# --------------------------------------------------
# 3: Mean successful episode time
# --------------------------------------------------

def plot_success_time(ax, summary):

    x = np.arange(len(SCENARIO_NAMES))
    width = 0.25

    for i, controller in enumerate(
        CONTROLLERS
    ):

        selected = controller_rows(
            summary,
            controller,
            "scenario",
            SCENARIO_NAMES,
        )

        times = selected[
            "mean_success_time"
        ].to_numpy(dtype=float)

        counts = selected[
            "success_count"
        ].to_numpy(dtype=int)

        positions = x + (i - 1) * width

        valid = np.isfinite(times)

        ax.bar(
            positions[valid],
            times[valid],
            width=width,
            color=COLORS[controller],
            label=controller,
        )

        for position, value, count in zip(
            positions,
            times,
            counts,
        ):

            if np.isfinite(value):

                ax.annotate(
                    f"n={count}",
                    (position, value),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6,
                    rotation=90,
                )

            else:

                ax.text(
                    position,
                    0.02,
                    "N/A",
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=COLORS[controller],
                )

    ax.set_title(
        "Mean successful episode time"
    )

    ax.set_ylabel("Time (s)")
    ax.margins(y=0.25)

    format_axis(ax, SCENARIO_NAMES)

    ax.legend(fontsize=7)


# --------------------------------------------------
# 4: Final error across ALL episodes
# --------------------------------------------------

def plot_final_error(ax, summary):

    x = np.arange(len(SCENARIO_NAMES))
    width = 0.25

    for i, controller in enumerate(
        CONTROLLERS
    ):

        selected = controller_rows(
            summary,
            controller,
            "scenario",
            SCENARIO_NAMES,
        )

        ax.bar(
            x + (i - 1) * width,
            selected["mean_final_error"],
            width=width,
            color=COLORS[controller],
            label=controller,
        )

    ax.set_title(
        "Mean final error (all episodes)"
    )

    ax.set_ylabel("Final error (m)")

    ax.axhline(
        0.15,
        color="black",
        linestyle="--",
        linewidth=0.8,
        label="Goal tolerance",
    )

    format_axis(ax, SCENARIO_NAMES)

    ax.legend(fontsize=7)


# --------------------------------------------------
# 5 and 6: Paired differences
# --------------------------------------------------

def plot_paired_difference(
    ax,
    paired,
    column,
    title,
    ylabel,
):

    datasets = []
    positions = []

    for i, scenario in enumerate(
        SCENARIO_NAMES
    ):

        selected = paired[
            (paired["scenario"] == scenario)
            & paired["both_success"]
        ]

        values = selected[
            column
        ].to_numpy(dtype=float)

        values = values[
            np.isfinite(values)
        ]

        if len(values):

            datasets.append(values)
            positions.append(i)

        else:

            ax.text(
                i,
                0.04,
                "N/A",
                transform=ax.get_xaxis_transform(),
                ha="center",
                fontsize=8,
            )

    if datasets:

        ax.boxplot(
            datasets,
            positions=positions,
            widths=0.5,
            patch_artist=True,
            boxprops={
                "facecolor": "lightgreen",
                "alpha": 0.65,
            },
            medianprops={
                "color": "black",
            },
            flierprops={
                "markersize": 3,
            },
        )

    ax.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=0.8,
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    ax.set_xlim(
        -0.6,
        len(SCENARIO_NAMES) - 0.4,
    )

    format_axis(ax, SCENARIO_NAMES)


# --------------------------------------------------
# 7: Paired success and failure outcomes
# --------------------------------------------------

def plot_paired_outcomes(ax, paired):

    x = np.arange(len(SCENARIO_NAMES))

    categories = (
        "Both success",
        "Fixed only",
        "Randomized only",
        "Both failure",
    )

    colors = (
        "tab:green",
        "tab:blue",
        "tab:orange",
        "tab:gray",
    )

    counts = {
        category: []
        for category in categories
    }

    for scenario in SCENARIO_NAMES:

        selected = paired[
            paired["scenario"] == scenario
        ]

        both = selected["both_success"]

        fixed = selected[
            "fixed_only_success"
        ]

        randomized = selected[
            "randomized_only_success"
        ]

        both_failure = ~(
            both | fixed | randomized
        )

        values = (
            both.sum(),
            fixed.sum(),
            randomized.sum(),
            both_failure.sum(),
        )

        for category, value in zip(
            categories, values
        ):

            counts[category].append(
                int(value)
            )

    bottom = np.zeros(
        len(SCENARIO_NAMES)
    )

    for category, color in zip(
        categories, colors
    ):

        values = np.asarray(
            counts[category]
        )

        ax.bar(
            x,
            values,
            bottom=bottom,
            color=color,
            label=category,
        )

        bottom += values

    ax.set_title(
        "Fixed vs Randomized: paired outcomes"
    )

    ax.set_ylabel("Number of paired tasks")

    format_axis(ax, SCENARIO_NAMES)

    ax.legend(fontsize=7)


# --------------------------------------------------
# 8: Historical vs held-out evaluation
# --------------------------------------------------

def plot_historical_comparison(
    ax,
    historical,
    summary,
):

    x = np.arange(len(SCENARIO_NAMES))

    for controller in CONTROLLERS:

        old = controller_rows(
            historical,
            controller,
            "scenario",
            SCENARIO_NAMES,
        )

        new = controller_rows(
            summary,
            controller,
            "scenario",
            SCENARIO_NAMES,
        )

        ax.plot(
            x,
            old["success_rate"] * 100.0,
            color=COLORS[controller],
            linestyle="--",
            marker="x",
            markersize=4,
            alpha=0.65,
            label=f"{controller}: old",
        )

        ax.plot(
            x,
            new["success_rate"] * 100.0,
            color=COLORS[controller],
            linestyle="-",
            marker="o",
            markersize=4,
            label=f"{controller}: held-out",
        )

    ax.set_title(
        "Historical vs held-out success"
    )

    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)

    format_axis(ax, SCENARIO_NAMES)

    ax.legend(
        fontsize=6,
        ncol=2,
    )


def main():

    (
        summary,
        paired,
        domain,
        historical,
    ) = load_results()

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(19, 21),
    )

    fig.suptitle(
        "MoonLab-LearnDrive: "
        "Final Held-out Scientific Validation",
        fontsize=20,
    )

    plot_success_ci(
        axes[0, 0],
        summary,
        "scenario",
        SCENARIO_NAMES,
        "Scenario success rate (Wilson 95% CI)",
    )

    plot_success_ci(
        axes[0, 1],
        domain,
        "domain",
        DOMAINS,
        "Domain success rate (descriptive CI)",
    )

    plot_success_time(
        axes[1, 0],
        summary,
    )

    plot_final_error(
        axes[1, 1],
        summary,
    )

    plot_paired_difference(
        axes[2, 0],
        paired,
        "delta_time",
        "Paired time difference",
        "Randomized - Fixed (s)",
    )

    plot_paired_difference(
        axes[2, 1],
        paired,
        "delta_path_length",
        "Paired path length difference",
        "Randomized - Fixed (m)",
    )

    plot_paired_outcomes(
        axes[3, 0],
        paired,
    )

    plot_historical_comparison(
        axes[3, 1],
        historical,
        summary,
    )

    fig.text(
        0.5,
        0.012,
        "Held-out seeds: 20000-20099 | "
        "Historical seeds: 10000-10029 | "
        "Domain intervals are descriptive because "
        "seeds are shared across scenarios.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(
        rect=(0, 0.035, 1, 0.97),
        h_pad=2.5,
        w_pad=2.0,
    )

    output = (
        RESULTS
        / "P2.08A_final_validation.png"
    )

    fig.savefig(
        output,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
