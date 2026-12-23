
import math

import gymnasium as gym
import numpy as np

from rover_env import LunarRoverEnv


DEFAULT_K_V_RANGE = (0.5, 1.0)
DEFAULT_K_OMEGA_RANGE = (0.5, 1.0)


def validate_range(bounds):

    low, high = map(float, bounds)

    if not (
        math.isfinite(low)
        and math.isfinite(high)
        and 0.0 <= low <= high <= 1.0
    ):
        raise ValueError(
            "Dynamics range must satisfy "
            "0 <= low <= high <= 1."
        )

    return low, high


def sample_dynamics(
    rng,
    k_v_range=DEFAULT_K_V_RANGE,
    k_omega_range=DEFAULT_K_OMEGA_RANGE,
):

    k_v_range = validate_range(k_v_range)
    k_omega_range = validate_range(k_omega_range)

    # 1:
    # Independently sample k_v and k_omega
    # from their uniform distributions.
    #
    # Return both values as Python floats.
    k_v = rng.uniform(
        k_v_range[0],
        k_v_range[1],
    )

    k_omega = rng.uniform(
        k_omega_range[0],
        k_omega_range[1],
    )

    return float(k_v), float(k_omega)


class RandomizedRoverEnv(gym.Wrapper):

    def __init__(
        self,
        k_v_range=DEFAULT_K_V_RANGE,
        k_omega_range=DEFAULT_K_OMEGA_RANGE,
        dynamics_seed=None,
    ):

        self.k_v_range = validate_range(k_v_range)

        self.k_omega_range = validate_range(
            k_omega_range
        )

        super().__init__(
            LunarRoverEnv()
        )

        self.dynamics_rng = np.random.default_rng(
            dynamics_seed
        )

        self.episode_count = 0
        self.dynamics_history = []

    def reset(self, *, seed=None, options=None):

        # 2:
        # If seed is not None, recreate
        # self.dynamics_rng using a SeedSequence
        # derived from [seed, 1].
        #
        # If seed is None, keep the existing RNG.

        # 隔离动力学随机数与原环境的初始条件随机数 -- 两个独立管理的随机数流，均可通过 seed 复现
        if seed is not None:

            self.dynamics_rng = np.random.default_rng(
                np.random.SeedSequence([seed, 1])
            )        

        # 3:
        # Sample k_v and k_omega using
        # sample_dynamics().
        #
        # Assign them to self.env.k_v
        # and self.env.k_omega.
        #
        # Reset the underlying environment,
        # forwarding seed and options.
        #
        # Store the returned observation and info
        # in obs and info.

        k_v, k_omega = sample_dynamics(
            self.dynamics_rng,
            self.k_v_range,
            self.k_omega_range,
        )

        self.env.k_v = k_v
        self.env.k_omega = k_omega

        obs, info = self.env.reset(
            seed=seed,
            options=options,
        )

        self.episode_count += 1

        self.dynamics_history.append({
            "episode": self.episode_count,
            "reset_seed": seed,
            "k_v": k_v,
            "k_omega": k_omega,
        })

        return obs, info
