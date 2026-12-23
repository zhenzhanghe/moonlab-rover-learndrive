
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

from evaluate_robustness import load_fixed_policy


SCENARIOS = {
    "Ideal": (1.0, 1.0),
    "Moderate Both": (0.75, 0.75),
    "Reduced Drive": (0.5, 1.0),
    "Reduced Turning": (1.0, 0.5),
    "Reduced Both": (0.5, 0.5),
    "Severe Drive": (0.25, 1.0),
    "Severe Turning": (1.0, 0.25),
    "Severe Both": (0.25, 0.25),
    "No Turning": (1.0, 0.0),
    "No Drive": (0.0, 1.0),
}

CONTROLLERS = (
    "Classical",
    "Fixed PPO",
    "Randomized PPO",
)


def classify_scenario(k_v, k_omega):

    if k_v == 0.0 or k_omega == 0.0:
        return "Extreme Failure"

    if k_v < 0.5 or k_omega < 0.5:
        return "Out of Distribution"

    if (
        k_v in (0.5, 1.0)
        or k_omega in (0.5, 1.0)
    ):
        return "Training Boundary"

    return "In Distribution"


def load_policies():

    fixed = load_fixed_policy()

    checkpoint = (
        ROOT / "checkpoints"
        / "P2.07B_ppo_randomized.zip"
    )

    # 1:
    # Load the randomized PPO checkpoint on CPU.
    # Store it in randomized.

    # 加载随机化模型
    randomized = PPO.load(
        checkpoint,
        device="cpu",
    )

    return fixed, randomized


def evaluate_scenario(
    fixed,
    randomized,
    scenario,
    k_v,
    k_omega,
    seeds=EVAL_SEEDS,
):

    seeds = tuple(seeds)

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid evaluation seeds.")

    env = LunarRoverEnv(
        k_v=k_v,
        k_omega=k_omega,
    )

    try:

        policies = {
            "Classical": ClassicalPolicy(env),
            "Fixed PPO": fixed,
            "Randomized PPO": randomized,
        }

        records = []

        for seed in seeds:

            for name, policy in policies.items():

                # 2:
                # Evaluate each policy using
                # evaluate_episode().
                #
                # Pass policy, env and seed.
                # Store the result in record.

                # 公平评估
                record = evaluate_episode(
                    policy,
                    env,
                    seed,
                )

                records.append({
                    "scenario": scenario,
                    "domain": classify_scenario(
                        k_v, k_omega
                    ),
                    "k_v": k_v,
                    "k_omega": k_omega,
                    "controller": name,
                    **record,
                })

        return records

    finally:
        env.close()


def evaluate_all(
    fixed,
    randomized,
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
                fixed,
                randomized,
                scenario,
                k_v,
                k_omega,
                seeds,
            )
        )

    return records


def validate_records(
    records,
    scenarios=SCENARIOS,
    seeds=EVAL_SEEDS,
):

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
        raise ValueError("Duplicate records.")

    if set(actual) != expected:
        raise ValueError("Incomplete evaluation.")

    for r in records:

        gains = scenarios[r["scenario"]]

        if (r["k_v"], r["k_omega"]) != gains:
            raise ValueError("Incorrect dynamics.")

        if r["status"] not in (
            "SUCCESS",
            "TIMEOUT",
            "OUT_OF_BOUNDS",
        ):
            raise ValueError("Invalid status.")

        if bool(r["success"]) != (
            r["status"] == "SUCCESS"
        ):
            raise ValueError("Inconsistent outcome.")


def build_summary(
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
                "domain": classify_scenario(
                    k_v, k_omega
                ),
                "controller": controller,
                "k_v": k_v,
                "k_omega": k_omega,
                **summarize(selected),

                "timeout_rate": np.mean([
                    r["status"] == "TIMEOUT"
                    for r in selected
                ]),

                "out_of_bounds_rate": np.mean([
                    r["status"] == "OUT_OF_BOUNDS"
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

    fixed = df[
        df["controller"] == "Fixed PPO"
    ]

    randomized = df[
        df["controller"] == "Randomized PPO"
    ]

    paired = fixed.merge(
        randomized,
        on=[
            "scenario",
            "domain",
            "k_v",
            "k_omega",
            "seed",
        ],
        suffixes=("_fixed", "_randomized"),
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not paired["_merge"].eq("both").all():
        raise ValueError("Incomplete pairs.")

    paired = paired.drop(columns="_merge")

    paired["both_success"] = (
        paired["success_fixed"]
        & paired["success_randomized"]
    )

    paired["randomized_only_success"] = (
        paired["success_randomized"]
        & ~paired["success_fixed"]
    )

    paired["fixed_only_success"] = (
        paired["success_fixed"]
        & ~paired["success_randomized"]
    )

    # 3: 配对性能差值
    # Calculate delta_time and delta_path_length.
    #
    # Randomized PPO minus Fixed PPO.
    #
    # Only calculate them when both_success
    # is True. Otherwise use np.nan.
    #
    # Use np.where().
    paired["delta_time"] = np.where(
        paired["both_success"],
        paired["elapsed_time_randomized"]
        - paired["elapsed_time_fixed"],
        np.nan,
    )

    paired["delta_path_length"] = np.where(
        paired["both_success"],
        paired["path_length_randomized"]
        - paired["path_length_fixed"],
        np.nan,
    )

    paired["delta_error"] = (
        paired["final_error_randomized"]
        - paired["final_error_fixed"]
    )

    paired["delta_reward"] = (
        paired["total_reward_randomized"]
        - paired["total_reward_fixed"]
    )

    return paired


def build_domain_summary(records):

    rows = []

    domains = (
        "In Distribution",
        "Training Boundary",
        "Out of Distribution",
        "Extreme Failure",
    )

    for domain in domains:

        for controller in CONTROLLERS:

            selected = [
                r for r in records
                if r["domain"] == domain
                and r["controller"] == controller
            ]

            if not selected:
                continue

            rows.append({
                "domain": domain,
                "controller": controller,
                **summarize(selected),
            })

    return pd.DataFrame(rows)


def main():

    fixed, randomized = load_policies()

    records = evaluate_all(
        fixed,
        randomized,
    )

    summary = build_summary(records)

    summary = add_degradation_metrics(
        summary
    )

    paired = build_paired_results(records)

    domains = build_domain_summary(records)

    raw = pd.DataFrame(records).drop(
        columns=["trajectory", "goal"]
    )

    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    raw.to_csv(
        results / "P2.07C_episodes.csv",
        index=False,
    )

    summary.to_csv(
        results / "P2.07C_summary.csv",
        index=False,
    )

    paired.to_csv(
        results / "P2.07C_paired.csv",
        index=False,
    )

    domains.to_csv(
        results / "P2.07C_domain_summary.csv",
        index=False,
    )

    print("\nScenario comparison:")

    columns = [
        "scenario",
        "controller",
        "success_rate",
        "mean_success_time",
        "mean_final_error",
        "success_drop_pp",
        "time_change_pct",
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nDomain comparison:")

    print(
        domains.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nTotal episodes:", len(records))
    print("Total pairs:", len(paired))

    print(
        "Randomized-only successes:",
        paired["randomized_only_success"].sum(),
    )

    print(
        "Fixed-only successes:",
        paired["fixed_only_success"].sum(),
    )

    print(
        "Fixed training timesteps:",
        fixed.num_timesteps,
    )

    print(
        "Randomized training timesteps:",
        randomized.num_timesteps,
    )


if __name__ == "__main__":
    main()
