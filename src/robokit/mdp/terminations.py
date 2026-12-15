"""Terminations: fn(env) -> `(num_envs,)`, true where nonzero."""

import math
from typing import Optional, Sequence, Union

import torch

from robokit.env import Env


def _position(env: Env, key: str) -> torch.Tensor:
    """The position `(num_envs, 3)` of body `key`, else of entity `key`'s root."""
    try:
        return env.sim.data.torch.xpos[:, env.sim.mjm.body(key).id]
    except KeyError:
        return env.sim.entity(key).data.root_link_pos_w


def time_out(env: Env, steps: int) -> torch.Tensor:
    """True once a world has run `steps` steps since its reset."""
    return env.steps >= steps


def diverged(env: Env, max_speed: float = math.inf) -> torch.Tensor:
    """The physics blew up: a non-finite position or velocity, or a joint speed past `max_speed`."""
    data = env.sim.data.torch
    finite = data.qpos.isfinite().all(1) & data.qvel.isfinite().all(1)
    return ~finite | (data.qvel.abs() > max_speed).any(1)


def out_of_bounds(
    env: Env, keys: Union[str, Sequence[str]], size: float = 1.0, floor: Optional[float] = 0.0
) -> torch.Tensor:
    """A body (else an entity's root) of `keys` left the `size` m box about the origin, or went below `floor`."""
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for key in [keys] if isinstance(keys, str) else keys:
        position = _position(env, key)
        out = out | (position.abs() > size).any(1)
        if floor is not None:
            out = out | (position[:, 2] < floor)
    return out


def tilted(env: Env, up: float, body: Optional[str] = None, entity: str = "robot") -> torch.Tensor:
    """Body `body`'s (of the entity's `body_names`; None: the base's) z axis' up component below `up`."""
    robot = env.sim.entity(entity)
    data = robot.data
    z = -data.projected_gravity_b[:, 2] if body is None else data.body_link_mat_w[:, robot.find_bodies([body])[0], 2, 2]
    return z < up
