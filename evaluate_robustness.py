
import numpy as np
import pandas as pd

from stable_baselines3 import PPO

from rover_env import LunarRoverEnv
from compare_controllers import ClassicalPolicy

from train_ppo import (
    ROOT,
    EVAL_SEEDS,
    evaluate_episode,
    summarize,
)


SCENARIOS = {
    "Ideal": (1.0, 1.0),
    "Reduced Drive": (0.5, 1.0),
    "Reduced Turning": (1.0, 0.5),
    "Reduced Both": (0.5, 0.5),
    "No Turning": (1.0, 0.0),
}

CONTROLLERS = ("Classical", "Fixed PPO")


def load_fixed_policy():

    checkpoint = (
        ROOT / "checkpoints" / "P2.06_ppo_fixed"
    )

    # 1:
    # Load the existing PPO checkpoint on CPU.
    # Return the loaded model.
    return PPO.load(
        checkpoint,
        device="cpu",
    )


def evaluate_scenario(
    model,
    scenario,
    k_v,
    k_omega,
    seeds=EVAL_SEEDS,
):

    seeds = tuple(seeds)

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(
            "Seeds must be nonempty and unique."
        )

    # 2:
    # Create LunarRoverEnv using the supplied
    # k_v and k_omega.
    #
    # Do NOT hardcode ideal dynamics.
    env = LunarRoverEnv(
        k_v=k_v,
        k_omega=k_omega,
    )

    try:

        classical = ClassicalPolicy(env)

        policies = {
            "Classical": classical,
            "Fixed PPO": model,
        }

        records = []

        for seed in seeds:

            for name, policy in policies.items():

                # 3:
                # Evaluate the current policy
                # using evaluate_episode().
                #
                # Use the same env and seed.
                # Store the returned dictionary
                # in record.
                record = evaluate_episode(
                    policy,
                    env,
                    seed,
                )

                records.append({
                    "scenario": scenario,
                    "k_v": k_v,
                    "k_omega": k_omega,
                    "controller": name,
                    **record,
                })

        return records

    finally:
        env.close()


def evaluate_all_scenarios(
    model,
    scenarios=SCENARIOS,
    seeds=EVAL_SEEDS,
):

    seeds = tuple(seeds)
    records = []

    for scenario, (k_v, k_omega) in scenarios.items():

        print(
            f"Evaluating {scenario}: "
            f"k_v={k_v}, k_omega={k_omega}"
        )

        records.extend(
            evaluate_scenario(
                model,
                scenario,
                k_v,
                k_omega,
                seeds,
            )
        )

    return records


def validate_records(records, scenarios, seeds):

    seeds = tuple(seeds)

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid evaluation seeds.")

    expected = {
        (scenario, controller, seed)
        for scenario in scenarios
        for controller in CONTROLLERS
        for seed in seeds
    }

    actual = [
        (
            r["scenario"],
            r["controller"],
            r["seed"],
        )
        for r in records
    ]

    if len(actual) != len(set(actual)):
        raise ValueError("Duplicate evaluation records.")

    if set(actual) != expected:
        raise ValueError(
            "Missing or unexpected evaluation records."
        )


def build_robustness_summary(
    records,
    scenarios=SCENARIOS,
    seeds=EVAL_SEEDS,
):

    validate_records(records, scenarios, seeds)

    rows = []

    for scenario, (k_v, k_omega) in scenarios.items():

        for controller in CONTROLLERS:

            selected = [
                r for r in records
                if r["scenario"] == scenario
                and r["controller"] == controller
            ]

            rows.append({
                "scenario": scenario,
                "controller": controller,
                "k_v": k_v,
                "k_omega": k_omega,
                **summarize(selected),

                "out_of_bounds_rate": np.mean([
                    r["status"] == "OUT_OF_BOUNDS"
                    for r in selected
                ]),

                "timeout_rate": np.mean([
                    r["status"] == "TIMEOUT"
                    for r in selected
                ]),
            })

    return pd.DataFrame(rows)


def add_degradation_metrics(summary):

    df = summary.copy()

    baseline = df[
        df["scenario"] == "Ideal"
    ].set_index("controller")

    if (
        not baseline.index.is_unique
        or set(baseline.index) != set(CONTROLLERS)
    ):
        raise ValueError("Invalid Ideal baseline.")

    ideal_success = df["controller"].map(
        baseline["success_rate"]
    )

    ideal_time = df["controller"].map(
        baseline["mean_success_time"]
    )

    # 4:
    # Calculate success-rate drop in
    # percentage points:
    #
    # (Ideal success - Current success) * 100
    #
    # Calculate successful episode time
    # change in percent:
    #
    # (Current time - Ideal time)
    # / Ideal time * 100
    #
    # Use ideal_time.where(ideal_time > 0)
    # as the denominator to avoid division
    # by zero.
    df["success_drop_pp"] = (
        ideal_success - df["success_rate"]
    ) * 100.0

    df["time_change_pct"] = (
        (df["mean_success_time"] - ideal_time)
        / ideal_time.where(ideal_time > 0)
    ) * 100.0
    
    return df


def build_paired_results(
    records,
    scenarios=SCENARIOS,
    seeds=EVAL_SEEDS,
):

    validate_records(records, scenarios, seeds)

    df = pd.DataFrame(records).drop(
        columns=["trajectory", "goal"],
        errors="ignore",
    )

    classical = df[
        df["controller"] == "Classical"
    ]

    ppo = df[
        df["controller"] == "Fixed PPO"
    ]

    paired = classical.merge(
        ppo,
        on=[
            "scenario",
            "k_v",
            "k_omega",
            "seed",
        ],
        suffixes=("_classical", "_ppo"),
        validate="one_to_one",
        how="outer",
        indicator=True,
    )

    if not paired["_merge"].eq("both").all():
        raise ValueError("Incomplete paired results.")

    paired = paired.drop(columns="_merge")

    paired["both_success"] = (
        paired["success_classical"]
        & paired["success_ppo"]
    )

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

    model = load_fixed_policy()

    records = evaluate_all_scenarios(model)

    summary = build_robustness_summary(records)

    summary = add_degradation_metrics(summary)

    paired = build_paired_results(records)

    raw = pd.DataFrame(records).drop(
        columns=["trajectory", "goal"]
    )

    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    raw.to_csv(
        results / "P2.07A_robustness_episodes.csv",
        index=False,
    )

    summary.to_csv(
        results / "P2.07A_robustness_summary.csv",
        index=False,
    )

    paired.to_csv(
        results / "P2.07A_robustness_paired.csv",
        index=False,
    )

    print("\nMoonLab-LearnDrive: Fixed Policy Robustness")

    columns = [
        "scenario",
        "controller",
        "episodes",
        "success_rate",
        "mean_success_time",
        "mean_final_error",
        "mean_reward",
        "success_drop_pp",
        "time_change_pct",
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nTotal episodes:", len(records))
    print("Total pairs:", len(paired))
    print("Model training timesteps:", model.num_timesteps)


if __name__ == "__main__":
    main()
