import math
import numpy as np

def wrap_angle(angle):
    # Normalize an angle to [-pi, pi).
    return (angle + math.pi) % (2 * math.pi) - math.pi


def goal_error(state, goal):
    # Calculate distance and heading error.

    x, y, theta = state
    goal_x, goal_y = goal

    if not all(math.isfinite(value) for value in
               (x, y, theta, goal_x, goal_y)):
        raise ValueError("State and goal must be finite.")

    dx = goal_x - x
    dy = goal_y - y

  
    distance = math.hypot(dx, dy)

    if distance == 0:
        return 0.0, 0.0

    goal_heading = math.atan2(dy, dx)

    heading_error = wrap_angle(goal_heading - theta)

    return distance, heading_error


def control(
    state,
    goal,
    kp_v=1.0,
    kp_omega=2.0,
    v_max=1.0,
    omega_max=1.5,
    goal_tol=0.15, # 到达目标的距离容差
):
    # Return velocity commands using feedback control.

    params = (kp_v, kp_omega, v_max, omega_max, goal_tol)

    if not all(math.isfinite(p) and p >= 0 for p in params):
        raise ValueError("Controller parameters must be finite and non-negative.")

    distance, heading_error = goal_error(state, goal)

    if distance <= goal_tol:
        return 0.0, 0.0

    v_cmd = min(v_max, kp_v * distance) * max(0, math.cos(heading_error))

    omega_cmd = np.clip(kp_omega * heading_error, -omega_max, omega_max)

    return v_cmd, omega_cmd
