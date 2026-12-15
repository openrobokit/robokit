"""Continuous-action CartPole with joint state or a single side-view RGB image."""

from dataclasses import replace

import torch

from robokit import mdp
from robokit.env import Action, Build, Env, Observation
from robokit.sim import RenderConfig
from robokit.tasks.classic_control.cartpole_stabilize import STATE as _STATE
from robokit.tasks.classic_control.cartpole_stabilize import build_scene


def joint_observation(env: Env) -> torch.Tensor:
    """Pole angle and speed followed by cart position and speed."""
    data = env.sim.data.torch
    q, v = data.qpos, data.qvel
    return torch.stack((q[:, 1], v[:, 1], q[:, 0], v[:, 0]), dim=1).float()


def rgb_image(env: Env) -> torch.Tensor:
    """One float32 RGB image with its per-channel spatial mean removed."""
    image = mdp.rgb(env).float().div_(255.0)
    return image.sub_(image.mean(dim=(1, 2), keepdim=True))


STATE = replace(
    _STATE,
    actions=Action(mdp.raw_action, device="motor", clip=1.0, bound=1.0),
    observations={"policy": [Observation(joint_observation, pure=True)]},
)
RGB = replace(
    STATE,
    num_envs=512,
    scene=Build(build_scene, camera=True, angle_limit=0.125),  # the side camera, a narrow upright reset
    cameras={"camera": RenderConfig("policy", (100, 100))},
    observations={"policy": [Observation(rgb_image, pure=True)]},
)
