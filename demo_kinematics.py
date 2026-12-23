from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kinematics import step


def simulate(k_v, k_omega):
    state = (0.0, 0.0, 0.0)
    trajectory = [state]

    for _ in range(60): # 重复执行运动学模型，并记录每一次运动之后的机器人状态
        state = step(
            state,
            v_cmd=1.0,
            omega_cmd=0.4,
            dt=0.1,
            k_v=k_v,
            k_omega=k_omega,
        )
        trajectory.append(state)

    return trajectory


def main():
    cases = [
        ("Ideal", 1.0, 1.0, "#64748b", "--"),
        ("Reduced linear response", 0.5, 1.0, "#2563eb", "-"),
        ("Reduced angular response", 1.0, 0.3, "#d97706", "-"),
        ("Combined reduction", 0.5, 0.3, "#16a34a", "-"),
    ]

    fig, ax = plt.subplots(figsize=(9, 7))

    for label, k_v, k_omega, color, style in cases:
        trajectory = simulate(k_v, k_omega)
        xs = [p[0] for p in trajectory]
        ys = [p[1] for p in trajectory]

        ax.plot(
            xs, ys,
            label=f"{label} (kv={k_v}, kw={k_omega})",
            color=color,
            linestyle=style,
            linewidth=2,
            marker=".",
            markevery=10,
        )

        x, y, theta = trajectory[-1]
        ax.scatter(x, y, color=color, s=45, zorder=3)

        path_length = sum(
            math.dist(a[:2], b[:2])
            for a, b in zip(trajectory[:-1], trajectory[1:])
        )

        print(
            f"{label}: x={x:.3f}, y={y:.3f}, "
            f"theta={theta:.3f}, length={path_length:.3f}"
        )

    ax.scatter(0, 0, color="black", label="Start", zorder=4)
    ax.set_title("MoonLab-LearnDrive: Mobility Response Comparison")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    fig.tight_layout()

    output = (
        Path(__file__).resolve().parent
        / "results"
        / "P2.01_kinematics_demo.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    print(f"Figure saved to: {output}")


if __name__ == "__main__":
    main()