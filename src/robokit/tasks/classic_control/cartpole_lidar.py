"""Upright cart-pole stabilization from two side-view lidar range images."""

import math
from dataclasses import replace

import torch
import warp as wp

from robokit.env import Build, Component, Env, Observation
from robokit.tasks.classic_control.cartpole_stabilize import STATE, build_scene, joint_state


class RangeFrames(Component):
    """Normalized ranges, with zero for misses and unsampled pixels."""

    def __init__(self, env: Env):
        self.sim = env.sim
        self.current = torch.zeros((env.num_envs, 49, 161), dtype=torch.float32, device=env.device)
        self.previous = torch.zeros_like(self.current)
        self.scan = torch.zeros_like(self.current)
        elevation = torch.linspace(12, -12, 49, dtype=self.current.dtype, device=env.device).deg2rad()
        azimuth = torch.linspace(-40, 40, 161, dtype=self.current.dtype, device=env.device).deg2rad()
        elevation, azimuth = torch.meshgrid(elevation, azimuth, indexing="ij")
        direction = torch.stack((elevation.cos() * azimuth.cos(), elevation.cos() * azimuth.sin(), elevation.sin()), -1)
        count = 49 * 161 // 2
        direction = direction.reshape(-1, 3)[0 : 2 * count : 2].expand(env.num_envs, count, 3).contiguous()
        origin = direction.new_tensor((-5, 0, 2)).expand_as(direction).contiguous()
        self.rays = wp.from_torch(origin, dtype=wp.vec3), wp.from_torch(direction, dtype=wp.vec3)
        self.distance = torch.zeros((env.num_envs, count), device=env.device)
        self.hits = wp.from_torch(self.distance), wp.empty(self.distance.shape, dtype=wp.vec3, device=self.sim.device)  # pyright: ignore[reportArgumentType]
        self.hits += (wp.empty(self.distance.shape, dtype=int, device=self.sim.device),)

    def _scan(self) -> torch.Tensor:
        self.sim.cast_rays(*self.rays, self.hits)
        slots = self.scan.flatten(1)[:, : 2 * self.distance.shape[1] : 2]
        slots.copy_(torch.where((self.distance >= 0) & (self.distance <= 12), self.distance / 12, 0))
        return self.scan

    def reset(self, mask: torch.Tensor):
        """Repeat the first scan in both history slots of each reset world."""
        if mask.any():
            scan = self._scan()
            self.current.copy_(torch.where(mask[:, None, None], scan, self.current))
            self.previous.copy_(torch.where(mask[:, None, None], scan, self.previous))

    def step(self, env: Env):
        """Cast the next scan after physics advances."""
        self.previous.copy_(self.current)
        self.current.copy_(self._scan())

    def frames(self, env: Env) -> torch.Tensor:
        """Return both lidar scans in chronological order."""
        return torch.stack((self.previous, self.current), dim=1)


LIDAR = replace(
    STATE,
    num_envs=64,
    scene=Build(build_scene, angle_limit=math.pi / 8, cpu_state=False),
    observations={"policy": [Observation(RangeFrames.frames)], "critic": [Observation(joint_state, pure=True)]},
    components={**STATE.components, "frames": RangeFrames},
)
