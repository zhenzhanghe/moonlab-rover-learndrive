import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from kinematics import step as kinematic_step
from controller import goal_error


class LunarRoverEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self, k_v=1.0, k_omega=1.0):

        super().__init__()

        gains = (k_v, k_omega)

        if not all(
            math.isfinite(g) and 0 <= g <= 1
            for g in gains
        ):
            raise ValueError("Response gains must be in [0, 1].")

        self.k_v = float(k_v)
        self.k_omega = float(k_omega)

        self.dt = 0.1
        self.v_max = 1.0
        self.omega_max = 1.5
        self.goal_tol = 0.15

        self.max_steps = 300
        self.world_limit = 5.0

        self.progress_weight = 5.0
        self.step_penalty = 0.02
        self.success_bonus = 10.0
        self.failure_penalty = 10.0

        # Maximum distance including one possible
        # transition beyond the workspace boundary.
        self.distance_scale = (
            2.0 * math.sqrt(2.0) * self.world_limit
            + self.v_max * self.dt
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.state = (0.0, 0.0, 0.0)
        self.goal = (0.0, 0.0)
        self.step_count = 0
        self.path_length = 0.0

        self._episode_done = True

    def _get_obs(self):

        distance, alpha = goal_error(
            self.state, self.goal
        )
        # 1:
        # Return a float32 observation containing:
        # normalized distance, sin(alpha), cos(alpha).
        return np.array([
            distance / self.distance_scale,
            math.sin(alpha),
            math.cos(alpha),
        ], dtype=np.float32) # Gymnasium 声明的数据类型是 float32


    def _map_action(self, action):

        action = np.asarray(action, dtype=np.float64)

        if action.shape != (2,):
            raise ValueError("Action must have shape (2,).")

        if not np.all(np.isfinite(action)):
            raise ValueError("Action must be finite.")

        action = np.clip(action, -1.0, 1.0)

        # 2:
        # Map action[0] to [0, v_max].
        # Map action[1] to [-omega_max, omega_max].
        # Return v_cmd, omega_cmd.
        v_cmd = (action[0] + 1.0) / 2.0 * self.v_max
        omega_cmd = action[1] * self.omega_max

        return float(v_cmd), float(omega_cmd)



    def _compute_reward(
        self,
        old_distance,
        new_distance,
        success,
        out_of_bounds,
    ):
        # 3:
        # Distance progress reward.
        # Subtract the step penalty.
        # Add success bonus if successful.
        # Subtract failure penalty if out of bounds.
        # Return a Python float.

        reward = (
            self.progress_weight * (old_distance - new_distance)
            - self.step_penalty
        )
        if success:
            reward += self.success_bonus
        if out_of_bounds:
            reward -= self.failure_penalty

        return float(reward) 


    def _get_info(self):

        distance, alpha = goal_error(
            self.state, self.goal
        )

        return {
            "distance": float(distance),
            "heading_error": float(alpha),
            "state": tuple(self.state),
            "goal": tuple(self.goal),
            "is_success": bool(distance <= self.goal_tol),
            "step_count": self.step_count,
            "elapsed_time": self.step_count * self.dt,
            "path_length": float(self.path_length),
            "k_v": self.k_v,
            "k_omega": self.k_omega,
        }

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        options = {} if options is None else options

        if "state" in options:
            state = tuple(map(float, options["state"]))
        else:
            state = (
                0.0,
                0.0,
                float(self.np_random.uniform(-math.pi, math.pi)),
            )

        if "goal" in options:
            goal = tuple(map(float, options["goal"]))
        else:
            radius = self.np_random.uniform(2.0, 4.0)
            angle = self.np_random.uniform(-math.pi, math.pi)

            goal = (
                float(radius * math.cos(angle)),
                float(radius * math.sin(angle)),
            )

        if len(state) != 3 or len(goal) != 2:
            raise ValueError("Invalid state or goal shape.")

        if not all(math.isfinite(x) for x in (*state, *goal)):
            raise ValueError("State and goal must be finite.")

        if any(
            abs(x) > self.world_limit
            for x in (*state[:2], *goal)
        ):
            raise ValueError("State or goal outside workspace.")

        distance, _ = goal_error(state, goal)

        if distance <= self.goal_tol:
            raise ValueError("Initial state already at goal.")

        self.state = state
        self.goal = goal

        self.step_count = 0
        self.path_length = 0.0
        self._episode_done = False

        return self._get_obs(), self._get_info()

    def step(self, action):

        if self._episode_done:
            raise RuntimeError("Call reset() before step().")

        old_state = self.state

        old_distance, _ = goal_error(
            old_state, self.goal
        )

        v_cmd, omega_cmd = self._map_action(action)

        # 4:
        # Update self.state using kinematic_step().
        # Pass old_state, commands, dt and both gains.
        self.state = kinematic_step(
            old_state,
            v_cmd,
            omega_cmd,
            self.dt,
            k_v=self.k_v,
            k_omega=self.k_omega,
        )

        self.step_count += 1

        self.path_length += math.hypot(
            self.state[0] - old_state[0],
            self.state[1] - old_state[1],
        )

        new_distance, _ = goal_error(
            self.state, self.goal
        )

        out_of_bounds = bool(
            abs(self.state[0]) > self.world_limit
            or abs(self.state[1]) > self.world_limit
        )

        success = bool(
            new_distance <= self.goal_tol
            and not out_of_bounds
        )

        # 5:
        # Calculate terminated and truncated.
        # Success or out-of-bounds takes priority
        # over the time limit.
        
        terminated = bool(success or out_of_bounds)

        truncated = bool(
            self.step_count >= self.max_steps
            and not terminated
        )


        reward = self._compute_reward(
            old_distance,
            new_distance,
            success,
            out_of_bounds,
        )

        self._episode_done = terminated or truncated

        info = self._get_info()

        info.update({
            "is_success": success,
            "out_of_bounds": out_of_bounds,
            "v_cmd": float(v_cmd),
            "omega_cmd": float(omega_cmd),
            "v_actual": float(self.k_v * v_cmd),
            "omega_actual": float(self.k_omega * omega_cmd),
        })

        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            info,
        )
