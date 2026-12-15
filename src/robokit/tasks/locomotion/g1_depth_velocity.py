"""G1 velocity tracking from proprioception history and torso-mounted depth cameras."""

from dataclasses import replace
from typing import Tuple

import torch

from robokit.env import Build, Component, Env, Event, Observation
from robokit.sim import RenderConfig
from robokit.tasks.locomotion.g1_velocity import G1_ROUGH_VELOCITY, build_scene
from robokit.tasks.locomotion.velocity import VelocityCommand


class DepthHistory(Component):
    """Keep five proprioceptive frames and three depth frames for each camera."""

    def __init__(self, env: Env, command: VelocityCommand):
        self.env = env
        self.command = command
        self.terms = G1_ROUGH_VELOCITY.observations["policy"][1:7]
        joint_count = len(env.sim.entity("robot").joint_names)
        self.proprio_history = torch.zeros((env.num_envs, 5, 9 + 3 * joint_count), device=env.device)
        self.depth = torch.zeros((env.num_envs, 3, 38, 64), device=env.device)
        self.depth_mirror = torch.zeros_like(self.depth)

    def _sample(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = []
        for term in self.terms:
            value = (
                self.command.observe(self.env)
                if term.fn is VelocityCommand.observe
                else term.fn(self.env, **term.params)
            )
            if term.noise:
                value = value + term.noise * (2 * torch.rand_like(value) - 1)
            values.append(value)
        cameras = [self.env.cameras[name] for name in ("depth", "depth_mirror")]
        for camera in cameras:
            camera.render()
        depth, depth_mirror = (camera.depth.nan_to_num(nan=3.0, posinf=3.0).clamp(0.0, 3.0) / 3.0 for camera in cameras)
        return torch.cat(values, dim=1), depth, depth_mirror

    def advance(self, env: Env):
        """Shift in the latest sensor frame after each control step."""
        for history, value in zip((self.proprio_history, self.depth, self.depth_mirror), self._sample()):
            history.copy_(torch.cat((history[:, 1:], value[:, None]), dim=1))

    def reset(self, mask: torch.Tensor):
        for history, value in zip((self.proprio_history, self.depth, self.depth_mirror), self._sample()):
            worlds = mask.reshape((-1,) + (1,) * (history.ndim - 1))
            history.copy_(torch.where(worlds, value[:, None], history))

    def read_proprioception(self, env: Env) -> torch.Tensor:
        """Read the five proprioceptive frames."""
        return self.proprio_history

    def read_depth(self, env: Env, mirror: bool = False) -> torch.Tensor:
        """Read the three frames from the main or mirrored depth camera."""
        return self.depth_mirror if mirror else self.depth


G1_DEPTH_VELOCITY = replace(
    G1_ROUGH_VELOCITY,
    scene=Build(build_scene, depth=True),
    cameras={name: RenderConfig(f"robot/{name}", (64, 38), depth=True) for name in ("depth", "depth_mirror")},
    render=RenderConfig("robot/depth", (64, 38)),
    observations={
        "policy": [
            Observation(DepthHistory.read_proprioception, pure=True),
            Observation(DepthHistory.read_depth, pure=True),
        ],
        "critic": G1_ROUGH_VELOCITY.observations["critic"],
        "depth_mirror": [Observation(DepthHistory.read_depth, pure=True, mirror=True)],
    },
    components={**G1_ROUGH_VELOCITY.components, "depth": DepthHistory},
    events={**G1_ROUGH_VELOCITY.events, "depth": Event(DepthHistory.advance)},
)
