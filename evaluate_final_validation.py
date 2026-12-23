
import math

import numpy as np
import pandas as pd
import torch

from train_ppo import (
    ROOT,
    TRAIN_SEED,
    EVAL_SEEDS,
)

from evaluate_randomized_ppo import (
    SCENARIOS,
    load_policies,
    evaluate_all,
    validate_records,
    build_summary,
    add_degradation_metrics,
    build_paired_results,
    build_domain_summary,
)


HELDOUT_SEEDS = tuple(range(20000, 20100))

FORBIDDEN_SEEDS = (
    TRAIN_SEED,
    *EVAL_SEEDS,
)


def wilson_interval(successes, trials, z=1.96):

    if (
        not isinstance(trials, (int, np.integer))
        or isinstance(trials, (bool, np.bool_))
        or trials <= 0
    ):
        raise ValueError("Trials must be a positive integer.")

    if (
        not isinstance(successes, (int, np.integer))
        or isinstance(successes, (bool, np.bool_))
        or not 0 <= successes <= trials
    ):
        raise ValueError("Invalid success count.")

    if not math.isfinite(z) or z <= 0:
        raise ValueError("Invalid z value.")

    # 1: Wilson Interval(数学公式)

    p = successes / trials

    denominator = 1.0 + z**2 / trials

    center = (
        p + z**2 / (2.0 * trials)
    ) / denominator

    half_width = (
        z * math.sqrt(
            p * (1.0 - p) / trials
            + z**2 / (4.0 * trials**2)
        )
        / denominator
    )

    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)

    if successes == 0:
        lower = 0.0

    if successes == trials:
        upper = 1.0

    return float(lower), float(upper)
    


def add_wilson_intervals(summary):

    df = summary.copy()

    episodes = df["episodes"].to_numpy(dtype=float)
    rates = df["success_rate"].to_numpy(dtype=float)

    if (
        not np.isfinite(episodes).all()
        or np.any(episodes <= 0)
        or np.any(episodes != np.rint(episodes))
    ):
        raise ValueError("Invalid episode counts.")

    if (
        not np.isfinite(rates).all()
        or np.any(rates < 0)
        or np.any(rates > 1)
    ):
        raise ValueError("Invalid success rates.")
 
    # 2: 从成功率恢复成功次数，为每一行统计结果计算置信区间
    # Recover integer success counts from
    # episodes * success_rate.
    #
    # Use np.rint() before converting to int.
    # Add success_count to df.
    #
    # Calculate one Wilson interval per row.
    #
    # Add success_ci_low and success_ci_high.
    #
    # Return df.

    estimated_counts = episodes * rates

    counts = np.rint(
        estimated_counts
    ).astype(int)

    if not np.allclose(
        estimated_counts,
        counts,
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError(
            "Inconsistent success rates."
        )

    df["success_count"] = counts

    intervals = [
        wilson_interval(int(s), int(n))
        for s, n in zip(counts, episodes)
    ]

    df["success_ci_low"] = [
        low for low, high in intervals
    ]

    df["success_ci_high"] = [
        high for low, high in intervals
    ]

    return df
    


def validate_heldout_seeds(
    heldout_seeds,
    forbidden_seeds=FORBIDDEN_SEEDS,
):

    seeds = tuple(heldout_seeds)

    # 3: 保证评估种子独立
    # Reject empty seeds.
    # Reject non-integer or negative seeds.
    # Reject duplicate seeds.
    # Reject overlap with forbidden_seeds.
    #
    # Return the validated seed tuple.

    if not seeds:
        raise ValueError("Empty held-out seeds.")

    if any(
        not isinstance(s, (int, np.integer))
        or isinstance(s, (bool, np.bool_))
        or s < 0
        for s in seeds
    ):
        raise ValueError("Invalid seed.")

    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate seeds.")

    if set(seeds) & set(forbidden_seeds):
        raise ValueError(
            "Held-out seeds overlap historical seeds."
        )

    return tuple(map(int, seeds))


def run_final_validation(
    fixed,
    randomized,
    scenarios=SCENARIOS,
    seeds=HELDOUT_SEEDS,
):

    seeds = validate_heldout_seeds(seeds)

    records = evaluate_all(
        fixed,
        randomized,
        scenarios=scenarios,
        seeds=seeds,
    )

    validate_records(
        records,
        scenarios=scenarios,
        seeds=seeds,
    )

    summary = build_summary(
        records,
        scenarios=scenarios,
        seeds=seeds,
    )

    summary = add_degradation_metrics(summary)

    summary = add_wilson_intervals(summary)

    paired = build_paired_results(
        records,
        scenarios=scenarios,
        seeds=seeds,
    )

    domain_summary = build_domain_summary(records)

    domain_summary = add_wilson_intervals(
        domain_summary
    )

    raw = pd.DataFrame(records).drop(
        columns=["trajectory", "goal"],
        errors="ignore",
    )

    return raw, summary, paired, domain_summary


def save_results(
    raw,
    summary,
    paired,
    domain_summary,
    results_dir,
):

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "P2.08A_episodes.csv": raw,
        "P2.08A_summary.csv": summary,
        "P2.08A_paired.csv": paired,
        "P2.08A_domain_summary.csv": domain_summary,
    }

    for filename, frame in outputs.items():

        path = results_dir / filename

        frame.to_csv(
            path,
            index=False,
        )

        print(f"Saved: {path}")


def main():

    torch.set_num_threads(1)

    seeds = validate_heldout_seeds(
        HELDOUT_SEEDS
    )

    fixed, randomized = load_policies()

    print(
        "MoonLab-LearnDrive: "
        "Final Held-out Validation"
    )

    print("Evaluation seeds:", len(seeds))

    print(
        "Seed range:",
        min(seeds),
        max(seeds),
    )

    print(
        "Fixed training timesteps:",
        fixed.num_timesteps,
    )

    print(
        "Randomized training timesteps:",
        randomized.num_timesteps,
    )

    raw, summary, paired, domain_summary = (
        run_final_validation(
            fixed,
            randomized,
            seeds=seeds,
        )
    )

    save_results(
        raw,
        summary,
        paired,
        domain_summary,
        ROOT / "results",
    )

    columns = [
        "scenario",
        "controller",
        "episodes",
        "success_count",
        "success_rate",
        "success_ci_low",
        "success_ci_high",
        "mean_success_time",
        "mean_final_error",
    ]

    print("\nScenario comparison:")

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nDomain comparison:")

    print(
        domain_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nTotal episodes:", len(raw))
    print("Total pairs:", len(paired))

    print(
        "Both-success:",
        int(paired["both_success"].sum()),
    )

    print(
        "Fixed-only successes:",
        int(paired["fixed_only_success"].sum()),
    )

    print(
        "Randomized-only successes:",
        int(paired["randomized_only_success"].sum()),
    )

    print(
        "Both-failure:",
        int(
            (
                ~paired["both_success"]
                & ~paired["fixed_only_success"]
                & ~paired["randomized_only_success"]
            ).sum()
        ),
    )


if __name__ == "__main__":
    main()
