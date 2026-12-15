"""Stack three colored cubes from table and wrist RGB images."""

from dataclasses import replace

import torch

from robokit.env import Build, Env, Observation
from robokit.sim import RenderConfig
from robokit.tasks.gripper.panda_stack import PANDA_STACK_IK_REL, build_scene


def rgb(env: Env) -> torch.Tensor:
    """The table and wrist images as uint8 RGB for each world."""
    return torch.stack((env.cameras["table"].render(), env.cameras["wrist"].render()), dim=1)


PANDA_STACK_RGB = replace(
    PANDA_STACK_IK_REL,
    num_envs=64,
    scene=Build(build_scene, pose="relative", cameras=True),
    cameras={name: RenderConfig(name, (200, 200)) for name in ("table", "wrist")},
    render=RenderConfig("table", (200, 200)),
    observations={**PANDA_STACK_IK_REL.observations, "policy": [Observation(rgb)]},
)
