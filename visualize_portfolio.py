"""Generate lightweight README figures from accepted P2.08 CSV records."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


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


def style_axes(ax):
    """Apply the restrained portfolio visual style."""
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.grid(axis="x", color=GRID, alpha=0.45, linewidth=0.8)
    ax.set_axisbelow(True)


def save_portfolio_success():
    """Plot overall success across the ten final held-out scenarios."""
    frame = pd.read_csv(RESULTS / "P2.08A_summary.csv")
    grouped = (
        frame.groupby("controller", as_index=False)[["success_count", "episodes"]]
        .sum()
        .set_index("controller")
    )
    order = ["Classical", "Fixed PPO", "Randomized PPO"]
    labels = ["Classical feedback", "Fixed PPO", "Randomized PPO"]
    colors = [ORANGE, BLUE, GREEN]

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=160)
    fig.patch.set_facecolor(NAVY)
    style_axes(ax)

    rates = [100.0 * grouped.loc[name, "success_count"] / grouped.loc[name, "episodes"] for name in order]
    bars = ax.barh(
        labels[::-1],
        rates[::-1],
        color=colors[::-1],
        height=0.56,
        edgecolor="none",
    )

    for bar, name, rate in zip(bars, order[::-1], rates[::-1]):
        count = int(grouped.loc[name, "success_count"])
        episodes = int(grouped.loc[name, "episodes"])
        ax.text(
            rate + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}%  ({count}/{episodes})",
            va="center",
            ha="left",
            color=TEXT,
            fontsize=12,
            fontweight="bold",
        )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Held-out task success rate (%)", color=TEXT, fontsize=12, labelpad=10)
    ax.set_title(
        "Overall held-out reliability",
        loc="left",
        color=TEXT,
        fontsize=20,
        fontweight="bold",
        pad=20,
    )
    ax.text(
        0,
        1.015,
        "10 mobility scenarios  |  100 task seeds  |  1,000 episodes per controller",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=11,
    )
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    fig.tight_layout(pad=1.6)

    output = ASSETS / "portfolio_success_overview.png"
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output, dict(zip(order, rates))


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
        "Same 100 held-out tasks  |  No retraining  |  Angular-action component unscaled at each evaluation",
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


def main():
    ASSETS.mkdir(exist_ok=True)
    success_path, success_rates = save_portfolio_success()
    intervention_path, intervention = save_portfolio_intervention()

    print(f"Saved: {success_path}")
    for controller, rate in success_rates.items():
        print(f"{controller} overall success: {rate:.1f}%")

    print(f"Saved: {intervention_path}")
    for row in intervention.itertuples(index=False):
        print(
            f"{row.controller}, scale={row.speed_scale:.2f}: "
            f"{100.0 * row.success:.0f}%"
        )


if __name__ == "__main__":
    main()
