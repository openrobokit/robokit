"""Observations: fn(env) -> `(num_envs, ...)`."""

from typing import Optional

import torch

from robokit.env import Env
from robokit.mdp.resets import _on_device


def pack_observation(worlds: int, *fields: torch.Tensor) -> torch.Tensor:
    """Flatten the per-world fields in policy observation order."""
    return torch.cat([value.reshape(worlds, -1) for value in fields], dim=1).float()


def measurement(env: Env, device: str, key: str = "q") -> torch.Tensor:
    """Device `device`'s latest measurement `key` `(num_envs, ...)`, such as a driver's `"q"`."""
    return env.measurements[device][key]


def last_action(env: Env, previous: bool = False) -> torch.Tensor:
    """The policy's action this step `(num_envs, len(action_names))` (`previous`: the step before's)."""
    return env.last_action if previous else env.action


def base_lin_vel(env: Env, entity: str = "robot", point: Optional[str] = None) -> torch.Tensor:
    """The base's linear velocity in its frame (m/s); `point`: at site `point` on the base (an IMU's)."""
    data = env.sim.entity(entity).data
    if point is None:
        return data.root_link_lin_vel_b
    offset = _on_device(tuple(env.sim.mjm.site(point).pos.tolist()), str(env.device))
    return data.root_link_lin_vel_b + torch.linalg.cross(data.root_link_ang_vel_b, offset[None])


def base_ang_vel(env: Env, entity: str = "robot") -> torch.Tensor:
    """The base's angular velocity in its frame (rad/s)."""
    return env.sim.entity(entity).data.root_link_ang_vel_b


def projected_gravity(env: Env, entity: str = "robot") -> torch.Tensor:
    """Gravity's direction in the base frame."""
    return env.sim.entity(entity).data.projected_gravity_b


def joint_pos(env: Env, entity: str = "robot", biased: bool = False) -> torch.Tensor:
    """The joints' angles from home (rad), as the biased encoders read them if `biased`."""
    data = env.sim.entity(entity).data
    return (data.joint_pos_biased if biased else data.joint_pos) - data.default_joint_pos


def joint_vel(env: Env, entity: str = "robot") -> torch.Tensor:
    """The joints' velocities (rad/s)."""
    return env.sim.entity(entity).data.joint_vel


def rgb(env: Env, camera: str = "camera") -> torch.Tensor:
    """Every world's picture `(num_envs, height, width, 3)`, uint8, from the env's camera `camera` (`env.cameras`)."""
    return env.cameras[camera].render()
