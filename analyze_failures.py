import math

import numpy as np
import pandas as pd
import torch

from rover_env import LunarRoverEnv
from compare_controllers import ClassicalPolicy

from train_ppo import ROOT, evaluate_episode

from evaluate_randomized_ppo import load_policies

from evaluate_final_validation import HELDOUT_SEEDS


EPS = 1e-9

CONTROLLERS = (
    "Classical",
    "Fixed PPO",
    "Randomized PPO",
)

SPEED_SCALES = (1.0, 0.5, 0.25)

FOCUS_SCENARIOS = (
    "Severe Turning",
    "Severe Both",
)

RESULTS_DIR = ROOT / "results"


# ==================================================
# Part 1: Core mathematical functions
# ==================================================

def dynamics_gain_ratio(k_v, k_omega):

    if not (
        math.isfinite(k_v)
        and math.isfinite(k_omega)
        and 0.0 <= k_v <= 1.0
        and 0.0 <= k_omega <= 1.0
    ):
        raise ValueError("Invalid dynamics gains.")

    # 1:

    # 动力学响应比例
    if k_v == 0.0 and k_omega == 0.0:
        return math.nan

    if k_omega == 0.0:
        return math.inf

    return float(k_v / k_omega)    



def heading_error_dynamics(
    distance,
    alpha,
    v_actual,
    omega_actual,
):

    if not all(
        math.isfinite(value)
        for value in (
            distance,
            alpha,
            v_actual,
            omega_actual,
        )
    ):
        raise ValueError("Non-finite input.")

    if distance <= EPS:
        raise ValueError("Distance must be positive.")

    # 2: 航向误差动力学(求导后的结果)
    distance_dot = (
        -v_actual * math.cos(alpha)
    )

    alpha_dot = (
        v_actual / distance * math.sin(alpha)
        - omega_actual
    )

    return distance_dot, alpha_dot


def heading_error_growth(alpha, alpha_dot):

    # 3: 航向误差增长
    return alpha * alpha_dot



def forward_ray_distance(distance, alpha):

    if not (
        math.isfinite(distance)
        and math.isfinite(alpha)
        and distance >= 0.0
    ):
        raise ValueError("Invalid goal geometry.")

    # 4: 前向射线距离 - 如果月球车只能沿当前方向直行、不能转向，它有没有可能直接经过目标附近
    projection = distance * math.cos(alpha)

    if projection < 0.0:
        return distance

    return distance * abs(math.sin(alpha))



def scale_forward_action(action, scale):

    action = np.asarray(
        action,
        dtype=np.float64,
    )

    if (
        action.shape != (2,)
        or not np.isfinite(action).all()
    ):
        raise ValueError("Invalid action.")

    if not (
        math.isfinite(scale)
        and 0.0 <= scale <= 1.0
    ):
        raise ValueError("Invalid speed scale.")

    scaled = np.clip(
        action, -1.0, 1.0
    ).copy()

    # 5: 速度干预
    # 归一化动作 [-1, 1]
    #     ↓
    # 原速度比例 [0, 1]
    #     ↓
    # 乘以 scale
    #     ↓
    # 重新转回 [-1, 1]    
    normalized_speed = (
        scaled[0] + 1.0
    ) / 2.0

    normalized_speed *= scale

    scaled[0] = (
        2.0 * normalized_speed - 1.0
    )

    return scaled


# ==================================================
# Part 2: Policy wrapper
# ==================================================

class SpeedScaledPolicy:

    def __init__(self, model, scale):

        self.model = model
        self.scale = scale

    def predict(self, obs, deterministic=True):

        action, state = self.model.predict(
            obs,
            deterministic=deterministic,
        )

        action = scale_forward_action(
            action,
            self.scale,
        )

        return action, state


# ==================================================
# Part 3: Load historical held-out results
# ==================================================

def load_heldout_results():

    path = (
        RESULTS_DIR
        / "P2.08A_episodes.csv"
    )

    raw = pd.read_csv(path)

    required = {
        "scenario",
        "controller",
        "seed",
        "k_v",
        "k_omega",
        "success",
        "status",
        "steps",
        "initial_distance",
        "final_error",
    }

    if not required.issubset(raw.columns):
        raise ValueError(
            "Missing held-out result columns."
        )

    if len(raw) != 3000:
        raise ValueError(
            "Expected 3000 held-out episodes."
        )

    keys = [
        "scenario",
        "controller",
        "seed",
    ]

    if raw.duplicated(keys).any():
        raise ValueError(
            "Duplicate held-out episodes."
        )

    if set(raw["seed"]) != set(HELDOUT_SEEDS):
        raise ValueError(
            "Unexpected held-out seeds."
        )

    if set(raw["controller"]) != set(CONTROLLERS):
        raise ValueError(
            "Unexpected controllers."
        )

    if not raw["status"].isin([
        "SUCCESS",
        "TIMEOUT",
        "OUT_OF_BOUNDS",
    ]).all():
        raise ValueError("Unknown episode status.")

    if not (
        raw["success"]
        == raw["status"].eq("SUCCESS")
    ).all():
        raise ValueError(
            "Inconsistent success status."
        )

    return raw


# ==================================================
# Part 4: Failure summary
# ==================================================

def build_failure_summary(raw):

    rows = []

    for keys, group in raw.groupby(
        [
            "scenario",
            "controller",
            "k_v",
            "k_omega",
        ],
        sort=False,
    ):

        scenario, controller, k_v, k_omega = keys

        episodes = len(group)

        success_count = int(
            group["status"].eq("SUCCESS").sum()
        )

        timeout_count = int(
            group["status"].eq("TIMEOUT").sum()
        )

        out_of_bounds_count = int(
            group["status"]
            .eq("OUT_OF_BOUNDS")
            .sum()
        )

        rows.append({
            "scenario": scenario,
            "controller": controller,
            "k_v": k_v,
            "k_omega": k_omega,
            "gain_ratio": dynamics_gain_ratio(
                k_v, k_omega
            ),
            "episodes": episodes,
            "success_count": success_count,
            "timeout_count": timeout_count,
            "out_of_bounds_count":
                out_of_bounds_count,
            "success_rate":
                success_count / episodes,
            "timeout_rate":
                timeout_count / episodes,
            "out_of_bounds_rate":
                out_of_bounds_count / episodes,
            "mean_final_error":
                group["final_error"].mean(),
        })

    return pd.DataFrame(rows)


# ==================================================
# Part 5: Recover initial task geometry
# ==================================================

def build_initial_geometry(raw):

    env = LunarRoverEnv()

    geometry_rows = []

    try:

        for seed in HELDOUT_SEEDS:

            _, info = env.reset(seed=int(seed))

            distance = info["distance"]
            alpha = info["heading_error"]

            ray_distance = forward_ray_distance(
                distance,
                alpha,
            )

            x, y, theta = info["state"]
            goal_x, goal_y = info["goal"]

            geometry_rows.append({
                "seed": seed,
                "initial_x": x,
                "initial_y": y,
                "initial_theta": theta,
                "goal_x": goal_x,
                "goal_y": goal_y,
                "recovered_distance": distance,
                "initial_alpha": alpha,
                "abs_alpha_deg":
                    abs(math.degrees(alpha)),
                "forward_projection":
                    distance * math.cos(alpha),
                "forward_ray_distance":
                    ray_distance,
                "ray_reachable":
                    ray_distance <= env.goal_tol,
            })

    finally:
        env.close()

    geometry = pd.DataFrame(geometry_rows)

    result = raw.merge(
        geometry,
        on="seed",
        how="left",
        validate="many_to_one",
    )

    if not np.allclose(
        result["initial_distance"],
        result["recovered_distance"],
        rtol=0,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Recovered geometry mismatch."
        )

    result["heading_bin"] = pd.cut(
        result["abs_alpha_deg"],
        bins=[0, 30, 60, 90, 120, 150, 180],
        include_lowest=True,
        labels=[
            "0-30",
            "30-60",
            "60-90",
            "90-120",
            "120-150",
            "150-180",
        ],
    )

    return result


# ==================================================
# Part 6: Select representative failure cases
# ==================================================

def select_representative_seeds(raw):

    severe = raw[
        raw["scenario"].eq("Severe Turning")
    ]

    pivot = severe.pivot(
        index="seed",
        columns="controller",
        values="success",
    )

    # Classical succeeds while both PPOs fail.
    failure_mask = (
        pivot["Classical"]
        & ~pivot["Fixed PPO"]
        & ~pivot["Randomized PPO"]
    )

    # All three controllers succeed.
    success_mask = pivot[
        list(CONTROLLERS)
    ].all(axis=1)

    selected = []

    failure_seeds = sorted(
        pivot.index[failure_mask]
    )

    success_seeds = sorted(
        pivot.index[success_mask]
    )

    if failure_seeds:
        selected.append(int(failure_seeds[0]))

    if success_seeds:
        selected.append(int(success_seeds[0]))

    if not selected:
        raise RuntimeError(
            "No representative seeds found."
        )

    return tuple(selected)


# ==================================================
# Part 7: Step-level diagnostics
# ==================================================

def trace_episode(
    model,
    env,
    seed,
    controller,
    scenario,
):

    obs, info = env.reset(seed=int(seed))

    rows = []

    terminated = False
    truncated = False

    while not (terminated or truncated):

        # PRE-STEP state and geometry.
        old_info = info

        distance = old_info["distance"]
        alpha = old_info["heading_error"]

        x, y, theta = old_info["state"]

        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        # Commands applied during this transition.
        v_cmd = info["v_cmd"]
        omega_cmd = info["omega_cmd"]

        v_actual = info["v_actual"]
        omega_actual = info["omega_actual"]

        distance_dot, alpha_dot = (
            heading_error_dynamics(
                distance,
                alpha,
                v_actual,
                omega_actual,
            )
        )

        growth = heading_error_growth(
            alpha,
            alpha_dot,
        )

        # Actual finite-difference error change.
        abs_alpha_change = (
            abs(info["heading_error"])
            - abs(alpha)
        ) / env.dt

        rows.append({
            "scenario": scenario,
            "controller": controller,
            "seed": seed,
            "k_v": env.k_v,
            "k_omega": env.k_omega,
            "step": old_info["step_count"],
            "time": old_info["elapsed_time"],
            "x": x,
            "y": y,
            "theta": theta,
            "goal_x": old_info["goal"][0],
            "goal_y": old_info["goal"][1],
            "distance": distance,
            "alpha": alpha,
            "v_cmd": v_cmd,
            "omega_cmd": omega_cmd,
            "v_actual": v_actual,
            "omega_actual": omega_actual,
            "distance_dot": distance_dot,
            "alpha_dot": alpha_dot,
            "heading_growth": growth,
            "abs_alpha_change": abs_alpha_change,
            "next_x": info["state"][0],
            "next_y": info["state"][1],
            "next_distance": info["distance"],
            "next_alpha": info["heading_error"],
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
        })

    if info["is_success"]:
        status = "SUCCESS"
    elif info["out_of_bounds"]:
        status = "OUT_OF_BOUNDS"
    else:
        status = "TIMEOUT"

    frame = pd.DataFrame(rows)

    frame["episode_status"] = status

    return frame


def build_step_diagnostics(models, raw):

    seeds = select_representative_seeds(raw)

    frames = []

    for scenario in FOCUS_SCENARIOS:

        subset = raw[
            raw["scenario"].eq(scenario)
        ]

        k_v = float(subset["k_v"].iloc[0])
        k_omega = float(subset["k_omega"].iloc[0])

        for seed in seeds:

            for controller, model in models.items():

                env = LunarRoverEnv(
                    k_v=k_v,
                    k_omega=k_omega,
                )

                try:

                    if controller == "Classical":
                        policy = ClassicalPolicy(env)
                    else:
                        policy = model

                    frame = trace_episode(
                        policy,
                        env,
                        seed,
                        controller,
                        scenario,
                    )

                finally:
                    env.close()

                # Verify replay against P2.08-A.
                expected = subset[
                    subset["seed"].eq(seed)
                    & subset["controller"].eq(
                        controller
                    )
                ].iloc[0]

                if (
                    frame["episode_status"].iloc[0]
                    != expected["status"]
                    or len(frame) != expected["steps"]
                    or not math.isclose(
                        frame["next_distance"].iloc[-1],
                        expected["final_error"],
                        rel_tol=0,
                        abs_tol=1e-8,
                    )
                ):
                    raise RuntimeError(
                        "Historical replay mismatch."
                    )

                frames.append(frame)

    return pd.concat(
        frames,
        ignore_index=True,
    )


# ==================================================
# Part 8: Controlled speed intervention
# ==================================================

def run_speed_intervention(models):

    rows = []

    for controller in (
        "Fixed PPO",
        "Randomized PPO",
    ):

        model = models[controller]

        for scale in SPEED_SCALES:

            print(
                f"Intervention: {controller}, "
                f"scale={scale}"
            )

            policy = SpeedScaledPolicy(
                model,
                scale,
            )

            env = LunarRoverEnv(
                k_v=1.0,
                k_omega=0.25,
            )

            try:

                for seed in HELDOUT_SEEDS:

                    record = evaluate_episode(
                        policy,
                        env,
                        seed,
                    )

                    rows.append({
                        "scenario": "Severe Turning",
                        "controller": controller,
                        "speed_scale": scale,
                        "seed": seed,
                        "k_v": 1.0,
                        "k_omega": 0.25,
                        "effective_k_v": scale,
                        **{
                            key: value
                            for key, value
                            in record.items()
                            if key not in (
                                "trajectory",
                                "goal",
                            )
                        },
                    })

            finally:
                env.close()

    return pd.DataFrame(rows)


def verify_intervention(raw, intervention):

    # Under the current linear gain model:
    #
    # Severe Turning + scale 1.0
    #     == original Severe Turning.
    #
    # Severe Turning + scale 0.25
    #     == original Severe Both.

    comparisons = (
        (1.0, "Severe Turning"),
        (0.25, "Severe Both"),
    )

    for scale, scenario in comparisons:

        expected = raw[
            raw["scenario"].eq(scenario)
            & raw["controller"].isin([
                "Fixed PPO",
                "Randomized PPO",
            ])
        ]

        observed = intervention[
            intervention["speed_scale"].eq(scale)
        ]

        merged = expected.merge(
            observed,
            on=["controller", "seed"],
            suffixes=("_expected", "_observed"),
            validate="one_to_one",
        )

        if len(merged) != 200:
            raise RuntimeError(
                "Missing intervention pairs."
            )

        for column in (
            "success",
            "status",
            "steps",
        ):

            if not (
                merged[f"{column}_expected"]
                == merged[f"{column}_observed"]
            ).all():
                raise RuntimeError(
                    f"Intervention mismatch: "
                    f"{scale}, {column}"
                )

        for column in (
            "final_error",
            "path_length",
            "total_reward",
        ):

            if not np.allclose(
                merged[f"{column}_expected"],
                merged[f"{column}_observed"],
                rtol=0,
                atol=1e-6,
            ):
                raise RuntimeError(
                    f"Intervention mismatch: "
                    f"{scale}, {column}"
                )


# ==================================================
# Part 9: No-turning physical validation
# ==================================================

def verify_no_turning(geometry):

    subset = geometry[
        geometry["scenario"].eq("No Turning")
    ]

    successful = subset[
        subset["success"]
    ]

    # Ray reachability is a necessary condition,
    # but not sufficient for actual success.
    if not successful["ray_reachable"].all():
        raise RuntimeError(
            "Physically inconsistent success."
        )

    print("\nNo Turning successful episodes:")

    print(
        successful[[
            "controller",
            "seed",
            "abs_alpha_deg",
            "forward_ray_distance",
            "final_error",
        ]].to_string(index=False)
    )


# ==================================================
# Part 10: Main experiment
# ==================================================

def main():

    torch.set_num_threads(1)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw = load_heldout_results()

    fixed, randomized = load_policies()

    models = {
        "Classical": None,
        "Fixed PPO": fixed,
        "Randomized PPO": randomized,
    }

    failure_summary = build_failure_summary(raw)

    geometry = build_initial_geometry(raw)

    diagnostics = build_step_diagnostics(
        models,
        raw,
    )

    intervention = run_speed_intervention(
        models
    )

    verify_intervention(raw, intervention)

    verify_no_turning(geometry)

    outputs = {
        "P2.08B_failure_summary.csv":
            failure_summary,
        "P2.08B_initial_geometry.csv":
            geometry,
        "P2.08B_step_diagnostics.csv":
            diagnostics,
        "P2.08B_intervention.csv":
            intervention,
    }

    for filename, frame in outputs.items():

        path = RESULTS_DIR / filename

        frame.to_csv(
            path,
            index=False,
        )

        print(f"Saved: {path}")

    print("\nFailure summary:")

    print(
        failure_summary[[
            "scenario",
            "controller",
            "gain_ratio",
            "success_count",
            "timeout_count",
            "out_of_bounds_count",
        ]].to_string(index=False)
    )

    print("\nSpeed intervention:")

    print(
        intervention.groupby(
            ["controller", "speed_scale"]
        ).agg(
            episodes=("success", "size"),
            success_rate=("success", "mean"),
            mean_final_error=(
                "final_error", "mean"
            ),
        ).to_string()
    )

    print("\nRepresentative seeds:")

    print(select_representative_seeds(raw))

    print("\nFailure analysis complete.")


if __name__ == "__main__":
    main()