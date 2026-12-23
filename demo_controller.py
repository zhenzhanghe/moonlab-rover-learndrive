from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from controller import control, goal_error
from kinematics import step


DT = 0.1
MAX_STEPS = 300
GOAL_TOL = 0.15

START = (1.0, 1.0, 0.0)
GOAL = (5.0, 4.0)


def simulate(k_v, k_omega):
    state = START
    trajectory = [state]

    for _ in range(MAX_STEPS):
        distance, _ = goal_error(state, GOAL)

        if distance <= GOAL_TOL:
            break

        v, omega = control(
            state, GOAL, goal_tol=GOAL_TOL
        )

        state = step(
            state, v, omega, DT, k_v, k_omega
        )

        trajectory.append(state)

    distances = [
        goal_error(pose, GOAL)[0]
        for pose in trajectory
    ]

    path_length = sum(
        math.dist(a[:2], b[:2])
        for a, b in zip(trajectory[:-1], trajectory[1:])
    )

    return trajectory, distances, path_length


def main():
    cases = [
        ("Ideal", 1.0, 1.0, "#64748b"),
        ("Reduced linear", 0.5, 1.0, "#2563eb"),
        ("Reduced angular", 1.0, 0.3, "#d97706"),
        ("Combined", 0.5, 0.3, "#16a34a"),
        ("Zero turning", 1.0, 0.0, "#dc2626"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 5.5)
    )

    for label, k_v, k_omega, color in cases:
        trajectory, distances, length = simulate(
            k_v, k_omega
        )

        xs = [p[0] for p in trajectory]
        ys = [p[1] for p in trajectory]
        times = [
            i * DT for i in range(len(trajectory))
        ]

        success = distances[-1] <= GOAL_TOL
        status = "SUCCESS" if success else "TIMEOUT"
        style = "-" if success else "--"

        ax1.plot(
            xs, ys,
            color=color,
            linestyle=style,
            linewidth=2,
            label=label,
        )

        ax1.scatter(
            xs[-1], ys[-1],
            color=color,
            marker="o" if success else "x",
            s=50,
            zorder=4,
        )

        ax2.plot(
            times, distances,
            color=color,
            linestyle=style,
            linewidth=2,
            label=label,
        )

        print(
            f"{label}: {status}, "
            f"steps={len(trajectory)-1}, "
            f"time={times[-1]:.1f}s, "
            f"error={distances[-1]:.4f}m, "
            f"length={length:.3f}m"
        )

    ax1.scatter(*START[:2], color="black", label="Start")
    ax1.scatter(*GOAL, color="green", marker="*", s=120)

    ax1.add_patch(
        Circle(
            GOAL, GOAL_TOL,
            facecolor="green",
            edgecolor="green",
            alpha=0.15,
        )
    )

    ax1.set_title("Waypoint-reaching Trajectories")
    ax1.set_xlabel("X position (m)")
    ax1.set_ylabel("Y position (m)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.axhline(
        GOAL_TOL,
        color="green",
        linestyle=":",
        label="Goal tolerance",
    )

    ax2.set_title("Distance to Goal over Time")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Distance error (m)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle(
        "MoonLab-LearnDrive: Classical Feedback Control"
    )
    fig.tight_layout()

    output = (
        Path(__file__).resolve().parent
        / "results"
        / "P2.02_controller_demo.png"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    print(f"Figure saved to: {output}")


if __name__ == "__main__":
    main()