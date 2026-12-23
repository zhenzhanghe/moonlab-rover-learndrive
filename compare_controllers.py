
import numpy as np
import pandas as pd

from stable_baselines3 import PPO

from controller import control
from rover_env import LunarRoverEnv

from train_ppo import (
    ROOT,
    EVAL_SEEDS,
    evaluate_episode,
    summarize,
)


class ClassicalPolicy:

    def __init__(self, env):
        self.env = env

    def predict(self, obs, deterministic=True):

        # Recover the same goal-relative geometry --> important！
        # available to the PPO controller.
        distance = float(obs[0]) * self.env.distance_scale

        alpha = float(
            np.arctan2(obs[1], obs[2])
        )

        # 1:
        # Call control() using an equivalent
        # goal-relative coordinate system.
        #
        # Rover position: (0, 0)
        # Rover heading: 0
        # Goal: (distance*cos(alpha),
        #        distance*sin(alpha))
        #
        # Obtain v_cmd and omega_cmd.
        v_cmd, omega_cmd = control(
            (0.0, 0.0, 0.0),
            (
                distance * np.cos(alpha),
                distance * np.sin(alpha),
            ),
            v_max=self.env.v_max,
            omega_max=self.env.omega_max,
            goal_tol=self.env.goal_tol,
        )

        # 2:
        # Convert physical commands back to
        # normalized actions a_v and a_omega.
        a_v = 2.0 * v_cmd / self.env.v_max - 1.0
        a_omega = omega_cmd / self.env.omega_max        

        

        action = np.array(
            [a_v, a_omega],
            dtype=np.float32,
        )

        return np.clip(action, -1.0, 1.0), None


def compare_policies(ppo_model, seeds=EVAL_SEEDS):

    env = LunarRoverEnv(
        k_v=1.0,
        k_omega=1.0,
    )

    classical = ClassicalPolicy(env)

    records = []

    try:

        for seed in seeds:

            # 3:
            # Evaluate classical and PPO policies
            # using evaluate_episode().
            # Both must use the same env and seed.
            #
            # Store results in classical_record
            # and ppo_record.
            classical_record = evaluate_episode(
                classical, env, seed
            )

            ppo_record = evaluate_episode(
                ppo_model, env, seed
            )            

            records.append({
                "controller": "Classical",
                **classical_record,
            })

            records.append({
                "controller": "PPO",
                **ppo_record,
            })

    finally:
        env.close()

    return records


def build_summary(records):

    rows = []

    for name in ("Classical", "PPO"):

        selected = [
            r for r in records
            if r["controller"] == name
        ]

        rows.append({
            "controller": name,
            **summarize(selected),
        })

    return pd.DataFrame(rows)


def build_paired_results(records):

    df = pd.DataFrame(records)

    classical = df[
        df["controller"] == "Classical"
    ]

    ppo = df[
        df["controller"] == "PPO"
    ]

    paired = classical.merge(
        ppo,
        on="seed",
        suffixes=("_classical", "_ppo"),
        validate="one_to_one",
    )

    paired["both_success"] = (
        paired["success_classical"]
        & paired["success_ppo"]
    )

    # Time and path differences are defined
    # only for jointly successful episodes.

    paired["delta_time"] = np.where(
        paired["both_success"],
        paired["elapsed_time_ppo"]
        - paired["elapsed_time_classical"],
        np.nan,
    )

    paired["delta_path_length"] = np.where(
        paired["both_success"],
        paired["path_length_ppo"]
        - paired["path_length_classical"],
        np.nan,
    )

    paired["delta_error"] = (
        paired["final_error_ppo"]
        - paired["final_error_classical"]
    )

    paired["delta_reward"] = (
        paired["total_reward_ppo"]
        - paired["total_reward_classical"]
    )

    return paired


def main():

    model = PPO.load(
        ROOT / "checkpoints" / "P2.06_ppo_fixed",
        device="cpu",
    )

    records = compare_policies(model)

    raw = pd.DataFrame([
        {
            key: value
            for key, value in r.items()
            if key not in ("trajectory", "goal")
        }
        for r in records
    ])

    summary = build_summary(records)
    paired = build_paired_results(records)

    results = ROOT / "results"

    raw.to_csv(
        results / "P2.06_comparison_episodes.csv",
        index=False,
    )

    summary.to_csv(
        results / "P2.06_comparison_summary.csv",
        index=False,
    )

    paired.drop(columns=[
        "trajectory_classical",
        "trajectory_ppo",
        "goal_classical",
        "goal_ppo",
    ]).to_csv(
        results / "P2.06_comparison_paired.csv",
        index=False,
    )

    print("MoonLab-LearnDrive: Controller Comparison")
    print(summary.to_string(index=False))

    print("\nPaired differences: PPO - Classical")

    print("Total pairs:", len(paired))
    print("Joint successes:", paired["both_success"].sum())

    for name in (
        "delta_time",
        "delta_path_length",
        "delta_error",
        "delta_reward",
    ):

        values = paired[name].dropna()

        print(
            f"{name}: "
            f"n={len(values)}, "
            f"mean={values.mean():.6f}, "
            f"std={values.std():.6f}"
        )


if __name__ == "__main__":
    main()
