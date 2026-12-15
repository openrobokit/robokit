"""Cart-pole stabilization with an unwrapped angular error from the upright configuration."""

from dataclasses import replace

import torch

from robokit.env import Env, Reward
from robokit.tasks.classic_control.cartpole_stabilize import STATE


def upright_score(env: Env) -> torch.Tensor:
    """Reward survival and penalize angular displacement without wrapping the pole coordinate."""
    data = env.sim.data.torch
    angle = data.qpos[:, 1]
    speed = data.qvel.abs()
    return 1.0 - 3.0 * env.terminated - angle.square() - 0.01 * speed[:, 0] - 0.005 * speed[:, 1]


UPRIGHT = replace(STATE, rewards={"balance": Reward(upright_score, weight=1)})
