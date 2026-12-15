"""PPO (`ppo`) and FastSAC (`fastsac`) for batched GPU `robokit.env.Env`s, such as the `robokit.tasks`."""

from robokit.helpers.rl.fastsac import FastSACConfig
from robokit.helpers.rl.ppo import PPOConfig


__all__ = ["FastSACConfig", "PPOConfig"]
