from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from rover_env import LunarRoverEnv


TRAIN_SEED = 42
EVAL_SEEDS = tuple(range(10000, 10030))

TOTAL_TIMESTEPS = 102400
EVAL_FREQ = 10240

ROOT = Path(__file__).resolve().parent


def build_model(env, seed=TRAIN_SEED, n_steps=1024,
                batch_size=64, n_epochs=10):

    policy_kwargs = {
        "net_arch": {
            "pi": [64, 64],
            "vf": [64, 64],
        },
        "activation_fn": torch.nn.Tanh,
    }

    # 1:
    # Create and return a PPO model.
    # Use MlpPolicy, env, policy_kwargs, seed,
    # n_steps, batch_size, n_epochs.
    # Set learning_rate=0.0003, gamma=0.99,
    # gae_lambda=0.95, clip_range=0.2,
    # device="cpu", verbose=0.
    return PPO( # 构建 Actor-Critic PPO 模型
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        seed=seed,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        learning_rate=0.0003,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        device="cpu",
        verbose=0,
    )

# 让训练好的模型完整跑一次月球车任务，并记录结果
def evaluate_episode(model, env, seed):

    obs, info = env.reset(seed=seed)

    initial_distance = info["distance"]
    trajectory = [info["state"][:2]]
    goal = info["goal"]

    total_reward = 0.0
    terminated = False
    truncated = False

    while not (terminated or truncated):

        # 2:
        # Use model.predict() to obtain
        # a deterministic action.
        action, _ = model.predict(  # 使用 Actor 进行确定性推理(直接取均值，用于稳定评估) -- 本质上就是前向传播
            obs, deterministic=True
        )        

        # 3:
        # Execute the action using env.step().
        # Unpack all five returned values.
        obs, reward, terminated, truncated, info = (
            env.step(action)
        )        

        total_reward += reward
        trajectory.append(info["state"][:2])

    success = bool(info["is_success"])

    if success:
        status = "SUCCESS"
    elif info["out_of_bounds"]:
        status = "OUT_OF_BOUNDS"
    else:
        status = "TIMEOUT"

    return {
        "seed": seed,
        "success": success,
        "status": status,
        "steps": info["step_count"],
        "elapsed_time": info["elapsed_time"],
        "final_error": info["distance"],
        "initial_distance": initial_distance,
        "path_length": info["path_length"],
        "total_reward": total_reward,
        "trajectory": np.asarray(trajectory),
        "goal": goal,
    }

# 用 30 个固定种子测试策略的整体表现
def evaluate_policy(model, seeds=EVAL_SEEDS):

    env = LunarRoverEnv(k_v=1.0, k_omega=1.0)

    try:
        return [
            evaluate_episode(model, env, seed)
            for seed in seeds
        ]
    finally:
        env.close()

# 把每回合的详细数据压缩成一张总体成绩单
def summarize(records):

    successes = [
        r for r in records if r["success"]
    ]

    return {
        "episodes": len(records),
        "success_rate": np.mean([
            r["success"] for r in records
        ]),
        "mean_reward": np.mean([
            r["total_reward"] for r in records
        ]),
        "mean_final_error": np.mean([
            r["final_error"] for r in records
        ]),
        "mean_success_time": (
            np.mean([
                r["elapsed_time"] for r in successes
            ]) if successes else np.nan
        ),
        "mean_success_path_length": (
            np.mean([
                r["path_length"] for r in successes
            ]) if successes else np.nan
        ),
    }


class EvaluationCallback(BaseCallback):

    def __init__(self, eval_freq=EVAL_FREQ):

        super().__init__(verbose=0)

        self.eval_freq = eval_freq
        self.history = []
        self.episode_rows = []

    def record(self, model, timestep):

        records = evaluate_policy(model)
        summary = summarize(records)

        self.history.append({
            "timesteps": timestep,
            **summary,
        })

        for record in records:
            row = {
                key: value
                for key, value in record.items()
                if key not in ("trajectory", "goal")
            }

            self.episode_rows.append({
                "timesteps": timestep,
                **row,
            })

        print(
            f"Steps: {timestep:6d} | "
            f"Success: {summary['success_rate']:.1%} | "
            f"Reward: {summary['mean_reward']:.3f} | "
            f"Error: {summary['mean_final_error']:.3f} m"
        )

    def _on_rollout_start(self):

        # Evaluation takes place after the preceding
        # rollout has been used for optimization.

        if (
            self.num_timesteps > 0
            and self.num_timesteps % self.eval_freq == 0
        ):
            self.record(self.model, self.num_timesteps)

    def _on_step(self):

        return True

# 让 PPO 真正开始学习
def train_model(model, callback,
                total_timesteps=TOTAL_TIMESTEPS):

    # 4:
    # Call model.learn() using total_timesteps
    # and the evaluation callback.
    # Return the trained model.
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
    )

    return model    


def main():

    torch.set_num_threads(1)

    results_dir = ROOT / "results"
    checkpoints_dir = ROOT / "checkpoints"

    results_dir.mkdir(exist_ok=True)
    checkpoints_dir.mkdir(exist_ok=True)

    env = Monitor(
        LunarRoverEnv(k_v=1.0, k_omega=1.0)
    )

    try:
        model = build_model(env)

        callback = EvaluationCallback()

        print("MoonLab-LearnDrive: PPO Training")
        print("Training seed:", TRAIN_SEED)

        # Evaluate the untrained policy.
        callback.record(model, 0)

        model.save(
            checkpoints_dir / "P2.06_ppo_untrained"
        )

        # Train the policy.
        model = train_model(model, callback)

        # Final evaluation after the last optimization.
        callback.record(model, model.num_timesteps)

        model.save(
            checkpoints_dir / "P2.06_ppo_fixed"
        )

        pd.DataFrame(callback.history).to_csv(
            results_dir / "P2.06_ppo_history.csv",
            index=False,
        )

        pd.DataFrame(callback.episode_rows).to_csv(
            results_dir / "P2.06_ppo_episodes.csv",
            index=False,
        )

        print("\nTraining complete.")
        print("Actual timesteps:", model.num_timesteps)
        print("Final summary:", callback.history[-1])

    finally:
        env.close()


if __name__ == "__main__":
    main()


# 创建环境和 PPO 模型
#         ↓
# 评估初始模型
#         ↓
# 训练 102400 步
#         ↓
# 每 10240 步评估一次
#         ↓
# 最终评估并保存模型、CSV 结果
