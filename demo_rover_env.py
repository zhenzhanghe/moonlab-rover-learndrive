
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from controller import control
from rover_env import LunarRoverEnv


INITIAL_STATE = (0.0, 0.0, 0.0)
GOAL = (3.0, 3.0)

SCENARIOS = [
    ("Ideal", 1.0, 1.0),
    ("Reduced Response", 0.5, 0.6),
    ("No Turning", 1.0, 0.0),
]


def run_episode(name, k_v, k_omega):

    env = LunarRoverEnv(
        k_v=k_v,
        k_omega=k_omega,
    )

    try:
        obs, info = env.reset(
            seed=42,
            options={
                "state": INITIAL_STATE,
                "goal": GOAL,
            },
        )

        states = [info["state"]]
        distances = [info["distance"]]
        times = [0.0]

        rewards = []
        commands = []
        actuals = []

        terminated = False
        truncated = False

        while not (terminated or truncated):

            # Classical controller acts as the agent.
            v_cmd, omega_cmd = control(
                info["state"],
                GOAL,
                v_max=env.v_max,
                omega_max=env.omega_max,
                goal_tol=env.goal_tol,
            )

            # Convert physical commands back into
            # normalized Gymnasium actions.
            action = np.array([
                2.0 * v_cmd / env.v_max - 1.0,
                omega_cmd / env.omega_max,
            ], dtype=np.float32)

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            states.append(info["state"])
            distances.append(info["distance"])
            times.append(info["elapsed_time"])
            rewards.append(reward)

            commands.append([
                info["v_cmd"],
                info["omega_cmd"],
            ])

            actuals.append([
                info["v_actual"],
                info["omega_actual"],
            ])

        if info["is_success"]:
            status = "SUCCESS"
        elif info["out_of_bounds"]:
            status = "OUT OF BOUNDS"
        else:
            status = "TIMEOUT"

        return {
            "name": name,
            "k_v": k_v,
            "k_omega": k_omega,
            "states": np.asarray(states),
            "distances": np.asarray(distances),
            "times": np.asarray(times),
            "rewards": np.asarray(rewards),
            "commands": np.asarray(commands),
            "actuals": np.asarray(actuals),
            "status": status,
            "steps": info["step_count"],
            "elapsed_time": info["elapsed_time"],
            "final_error": info["distance"],
            "path_length": info["path_length"],
            "total_reward": float(np.sum(rewards)),
        }

    finally:
        env.close()


def main():

    results = [
        run_episode(*scenario)
        for scenario in SCENARIOS
    ]

    print("MoonLab-LearnDrive: Rover Environment Demo")

    for result in results:

        print(f"\nScenario: {result['name']}")
        print(f"Status: {result['status']}")
        print(f"Steps: {result['steps']}")
        print(f"Time: {result['elapsed_time']:.2f} s")
        print(f"Final error: {result['final_error']:.4f} m")
        print(f"Path length: {result['path_length']:.4f} m")
        print(f"Total reward: {result['total_reward']:.4f}")

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    ax_path, ax_dist, ax_reward, ax_velocity = axes.flat

    colors = ["tab:blue", "tab:orange", "tab:red"]

    for result, color in zip(results, colors):

        states = result["states"]
        times = result["times"]

        label = (
            f"{result['name']} "
            f"({result['status']})"
        )

        # Panel 1: Rover trajectories.
        ax_path.plot(
            states[:, 0],
            states[:, 1],
            color=color,
            linewidth=2,
            label=label,
        )

        ax_path.scatter(
            states[-1, 0],
            states[-1, 1],
            color=color,
            marker="x",
            s=70,
        )

        # Panel 2: Distance to goal.
        ax_dist.plot(
            times,
            result["distances"],
            color=color,
            label=result["name"],
        )

        # Panel 3: Cumulative reward.
        cumulative = np.concatenate([
            [0.0],
            np.cumsum(result["rewards"]),
        ])

        ax_reward.plot(
            times,
            cumulative,
            color=color,
            label=result["name"],
        )

    ax_path.scatter(
        INITIAL_STATE[0],
        INITIAL_STATE[1],
        color="black",
        marker="o",
        label="Start",
    )

    ax_path.scatter(
        GOAL[0],
        GOAL[1],
        color="green",
        marker="*",
        s=180,
        label="Goal",
    )

    goal_circle = plt.Circle(
        GOAL,
        0.15,
        fill=False,
        color="green",
        linestyle="--",
    )

    ax_path.add_patch(goal_circle)
    ax_path.set_aspect("equal", adjustable="box")
    ax_path.set_xlim(-5.2, 5.2)
    ax_path.set_ylim(-5.2, 5.2)
    ax_path.set_title("Rover trajectories")
    ax_path.set_xlabel("X (m)")
    ax_path.set_ylabel("Y (m)")

    ax_dist.axhline(
        0.15,
        color="gray",
        linestyle="--",
        label="Success tolerance",
    )

    ax_dist.set_title("Distance to goal")
    ax_dist.set_xlabel("Time (s)")
    ax_dist.set_ylabel("Distance (m)")

    ax_reward.set_title("Cumulative reward")
    ax_reward.set_xlabel("Time (s)")
    ax_reward.set_ylabel("Cumulative reward")

    # Panel 4: Commanded vs actual velocities
    # in the reduced-response scenario.
    reduced = results[1]
    t = reduced["times"][:-1]

    ax_velocity.plot(
        t,
        reduced["commands"][:, 0],
        color="tab:blue",
        linestyle="--",
        label="Commanded v",
    )

    ax_velocity.plot(
        t,
        reduced["actuals"][:, 0],
        color="tab:blue",
        label="Actual v",
    )

    ax_angular = ax_velocity.twinx()

    ax_angular.plot(
        t,
        reduced["commands"][:, 1],
        color="tab:orange",
        linestyle="--",
        label="Commanded omega",
    )

    ax_angular.plot(
        t,
        reduced["actuals"][:, 1],
        color="tab:orange",
        label="Actual omega",
    )

    ax_velocity.set_title(
        "Reduced response: command vs actual"
    )

    ax_velocity.set_xlabel("Time (s)")
    ax_velocity.set_ylabel("Linear velocity (m/s)")
    ax_angular.set_ylabel("Angular velocity (rad/s)")

    lines1, labels1 = ax_velocity.get_legend_handles_labels()
    lines2, labels2 = ax_angular.get_legend_handles_labels()

    ax_velocity.legend(
        lines1 + lines2,
        labels1 + labels2,
        fontsize=8,
    )

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    for ax in (ax_path, ax_dist, ax_reward):
        ax.legend(fontsize=8)

    fig.suptitle(
        "MoonLab-LearnDrive: Lunar Rover Environment",
        fontsize=16,
    )

    fig.tight_layout()

    output = (
        Path(__file__).resolve().parent
        / "results"
        / "P2.06_rover_env_demo.png"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output, dpi=160)

    print(f"\nFigure saved to: {output}")

    plt.show()


if __name__ == "__main__":
    main()
