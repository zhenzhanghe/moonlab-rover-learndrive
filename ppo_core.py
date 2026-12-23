import torch


def ppo_actor_loss( # 拿到优势分之后，它负责算出策略网络的更新方向
    new_log_prob,
    old_log_prob,
    advantages,
    epsilon=0.2,
):
    # Calculate the PPO clipped actor loss.

    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be between 0 and 1.")

    if not (
        new_log_prob.shape
        == old_log_prob.shape
        == advantages.shape
    ):
        raise ValueError("Input shapes must match.")

    if advantages.numel() == 0:
        raise ValueError("Inputs must not be empty.")

    old_log_prob = old_log_prob.detach() # 作为固定训练数据
    advantages = advantages.detach()

    # Calculate the probability ratio.
    ratio = torch.exp(new_log_prob - old_log_prob)

    # Calculate the original and clipped objectives.
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages

    # Return the negative mean of the element-wise minimum.
    loss = - torch.min(surr1, surr2).mean()

    return loss


@torch.no_grad() # GAE 是训练目标的计算过程，不需要建立反向传播计算图
def compute_gae( # 跑完一轮仿真轨迹后，它负责把原始的奖励数据，加工成两个训练用的标准信号 -- 加工学习信号
    rewards,
    values,
    next_values,
    terminated,
    truncated,
    gamma=0.99,
    gae_lambda=0.95,
):
    # Estimate advantages and value targets.

    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1].")

    if not (
        rewards.shape
        == values.shape
        == next_values.shape
        == terminated.shape
        == truncated.shape
    ):
        raise ValueError("Input shapes must match.")

    if rewards.ndim != 1 or rewards.numel() == 0:
        raise ValueError("Expected a non-empty 1D rollout.")

    bootstrap_mask = (~terminated.bool()).to(values.dtype)

    episode_end = terminated.bool() | truncated.bool()

    continuation_mask = (~episode_end).to(values.dtype)

    deltas = (
        rewards
        + gamma * bootstrap_mask * next_values
        - values
    )

    advantages = torch.zeros_like(values)
    last_gae = torch.zeros_like(values[0])

    for t in reversed(range(len(rewards))):

        # Calculate GAE using backward recursion.
        # Use continuation_mask[t] to prevent leakage
        # across episode boundaries.
        last_gae = deltas[t] + gamma * gae_lambda * last_gae * continuation_mask[t]   # 迭代

        advantages[t] = last_gae

    # 训练就是让平均分预测，尽量接近真实考试分数
    returns = advantages + values # 根据 Advantage 和 Critic 的当前估计构造 Critic 的训练目标 --  Estimated value targets for Critic

    return advantages, returns
