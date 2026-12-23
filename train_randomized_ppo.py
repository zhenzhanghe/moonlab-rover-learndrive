
import pandas as pd
import torch

from stable_baselines3.common.monitor import Monitor

from randomized_env import (
    RandomizedRoverEnv,
    DEFAULT_K_V_RANGE,
    DEFAULT_K_OMEGA_RANGE,
)

from train_ppo import (
    ROOT,
    TRAIN_SEED,
    TOTAL_TIMESTEPS,
    EvaluationCallback,
    build_model,
    train_model,
)


def main():

    torch.set_num_threads(1)

    results_dir = ROOT / "results"
    checkpoints_dir = ROOT / "checkpoints"

    results_dir.mkdir(exist_ok=True)
    checkpoints_dir.mkdir(exist_ok=True)

    randomized_env = RandomizedRoverEnv(
        k_v_range=DEFAULT_K_V_RANGE,
        k_omega_range=DEFAULT_K_OMEGA_RANGE,
        dynamics_seed=TRAIN_SEED,
    )

    env = Monitor(randomized_env)

    try:

        # 4:
        # Create a NEW PPO model using
        # build_model().
        #
        # Pass env and TRAIN_SEED.
        #
        # Do NOT load the fixed PPO checkpoint.

        model = build_model(
            env,
            seed=TRAIN_SEED,
        )

        callback = EvaluationCallback()

        print(
            "MoonLab-LearnDrive: "
            "Domain Randomization Training"
        )

        print("Training seed:", TRAIN_SEED)

        print(
            "Drive range:",
            DEFAULT_K_V_RANGE,
        )

        print(
            "Turning range:",
            DEFAULT_K_OMEGA_RANGE,
        )

        print(
            "Training budget:",
            TOTAL_TIMESTEPS,
        )

        # Evaluate the untrained policy
        # under ideal dynamics.
        callback.record(model, 0)

        # 5:
        # Train the model using train_model().
        #
        # Pass model, callback and
        # TOTAL_TIMESTEPS.
        #
        # Store the returned trained model.

        model = train_model(
            model,
            callback,
            total_timesteps=TOTAL_TIMESTEPS,
        )

        if model.num_timesteps != TOTAL_TIMESTEPS:
            raise RuntimeError(
                "Unexpected training timestep count."
            )

        # Final evaluation after optimization.
        callback.record(
            model,
            model.num_timesteps,
        )

        # Save the NEW checkpoint.
        model.save(
            checkpoints_dir
            / "P2.07B_ppo_randomized.zip"
        )

        pd.DataFrame(
            callback.history
        ).to_csv(
            results_dir
            / "P2.07B_ppo_history.csv",
            index=False,
        )

        pd.DataFrame(
            callback.episode_rows
        ).to_csv(
            results_dir
            / "P2.07B_ppo_episodes.csv",
            index=False,
        )

        dynamics = pd.DataFrame(
            randomized_env.dynamics_history
        )

        dynamics.to_csv(
            results_dir
            / "P2.07B_dynamics_samples.csv",
            index=False,
        )

        print("\nTraining complete.")

        print(
            "Actual timesteps:",
            model.num_timesteps,
        )

        print(
            "Training episode resets:",
            len(dynamics),
        )

        print("\nDynamics statistics:")

        print(
            dynamics[
                ["k_v", "k_omega"]
            ].describe().to_string()
        )

        print(
            "\nFinal ideal evaluation:",
            callback.history[-1],
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()
