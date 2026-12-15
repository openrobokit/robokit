"""Events: fn(env), after each step's rewards; curricula: fn(env, step)."""

from typing import Any, Callable, Sequence, Tuple

import torch

from robokit.env import Component, Env


class Push(Component):
    """Every U(*`period`) s, a twist within +-`push` (m/s x, y, z; rad/s roll, pitch, yaw) added to the base's."""

    def __init__(
        self, env: Env, push: Sequence[float], period: Tuple[float, float] = (1.0, 3.0), entity: str = "robot"
    ):
        self.push, self.period, self.robot = torch.tensor(push, device=env.device), period, env.sim.entity(entity)
        self.time_left = torch.zeros(env.num_envs, device=env.device)

    @torch.compile
    def apply(self, env: Env):
        """Push the worlds whose time has come: `Event(mdp.Push.apply)`."""
        (lo, hi), robot = self.period, self.robot
        self.time_left -= env.dt
        push = self.time_left < 1e-6
        self.time_left.copy_(torch.where(push, lo + (hi - lo) * torch.rand_like(self.time_left), self.time_left))
        kick = (2 * torch.rand(env.num_envs, 6, device=env.device) - 1) * self.push
        robot.write_root_link_velocity_to_sim(robot.data.root_link_vel_w + kick, push)

    def reset(self, mask: torch.Tensor):
        lo, hi = self.period
        self.time_left.copy_(torch.where(mask, lo + (hi - lo) * torch.rand_like(self.time_left), self.time_left))


class FirstEpisode(Component):
    """An event for metrics on each world's first episode since a full reset: its rewards and its `success` at the end.

    Args:
        success: `success(env, **params)` `(num_envs,)` bool, read at the episode's end.
        params: `success`'s keyword arguments.
    """

    def __init__(self, env: Env, success: Callable[..., torch.Tensor], **params: Any):
        z = lambda dtype=torch.float32: torch.zeros(env.num_envs, dtype=dtype, device=env.device)
        self.success_fn, self.params, self.alive, self.counted, self.success = success, params, z(torch.bool), z(), z()

    def record(self, env: Env):
        """Keep the step's reward and success in the first episodes: `Event(mdp.FirstEpisode.record)`."""
        self.counted.copy_(env.reward * self.alive)
        self.success.copy_(self.alive & (env.terminated | env.truncated) & self.success_fn(env, **self.params))

    def reset(self, mask: torch.Tensor):
        self.alive.copy_(mask.all() | (self.alive & ~mask))
