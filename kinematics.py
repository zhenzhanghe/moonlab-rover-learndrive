import math


def step(state, v_cmd, omega_cmd, dt, k_v=1.0, k_omega=1.0):
    # Update rover pose using the Euler unicycle model

    x, y, theta = state

    # Validate simulation inputs.
    if not all(math.isfinite(value) for value in
               (x, y, theta, v_cmd, omega_cmd, dt, k_v, k_omega)):
        raise ValueError("All inputs must be finite.")

    if dt < 0 or k_v < 0 or k_omega < 0:
        raise ValueError("Time step and response gains must be non-negative.")

    v_actual = k_v * v_cmd
    omega_actual = k_omega * omega_cmd

    x_next = x + v_actual * dt * math.cos(theta)
    y_next = y + v_actual * dt * math.sin(theta)
    theta_next = theta + omega_actual * dt

    return x_next, y_next, theta_next # 未来强化学习 Environment 中最核心的状态更新操作

