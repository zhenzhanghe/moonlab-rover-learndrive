import numpy as np

N_STATES = 5
N_ACTIONS = 2
START_STATE = 0
GOAL_STATE = 4

def env_step(state, action):
    # Execute one action in the discrete rover environment.

    if state not in range(N_STATES):
        raise ValueError("Invalid state.")

    if action not in range(N_ACTIONS):
        raise ValueError("Invalid action.")

    if state == GOAL_STATE:
        raise ValueError("Reset the environment after termination.")

    movement = -1 if action == 0 else 1

    next_state = max(
        0, min(GOAL_STATE, state + movement)
    )

    terminated = next_state == GOAL_STATE

    reward = 10.0 if terminated else -1.0

    return next_state, reward, terminated


def select_action(Q, state, epsilon, rng): # rng 是 NumPy 的随机数生成器
    # 如果随机数小于 epsilon，随机选择动作。
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    
    # 找出当前状态下所有具有最大 Q 值的动作。
    best_actions = np.flatnonzero(
        Q[state] == np.max(Q[state])
    ) # 找到满足条件的元素索引(返回所有True元素的索引)    

    # 从这些最优动作中随机选择一个并返回。
    return int(rng.choice(best_actions)) # 从数组中随机选择一个元素

# 函数只更新 Q-Table 中的一个单元格 Q[state, action]
def update_q(
    Q,
    state,
    action,
    reward,
    next_state,
    terminated,
    alpha,
    gamma,
):
    # Calculate TD Target.
    # 注意真正的终止状态不包含未来价值。
    if terminated:
        target = reward
    else:
        target = reward + gamma * np.max(Q[next_state])    
         
    # Calculate TD Error.
    error_td = target - Q[state, action]

    # Update the selected Q-value.
    Q[state, action] = Q[state, action] + alpha * error_td



def train(
    episodes=300,
    max_steps=100,
    alpha=0.2,
    gamma=0.9,
    epsilon=0.2,
    seed=42,
):

    rng = np.random.default_rng(seed)
    # 环境可以重新开始，但 Agent 的知识必须保留下来
    Q = np.zeros((N_STATES, N_ACTIONS)) # 为了保留之前学习到的知识

    history = []

    for episode in range(episodes):

        state = START_STATE # 重置环境
        total_reward = 0.0
        terminated = False

        for t in range(max_steps):
            # 1: Select an action.
            action_selected = select_action(Q, state, epsilon, rng)

            # 2: Interact with the environment.
            next_state, reward, terminated = env_step(state, action_selected)

            # 3: Update the Q-table.
            update_q(
                Q,
                state,
                action_selected,
                reward,
                next_state,
                terminated,
                alpha,
                gamma,
            )   

            total_reward += reward

            # 4: Move to the next state.
            state = next_state

            if terminated:
                break

        history.append({
            "episode": episode + 1,
            "steps": t + 1,
            "total_reward": total_reward,
            "success": terminated,
        })

    return Q, history



