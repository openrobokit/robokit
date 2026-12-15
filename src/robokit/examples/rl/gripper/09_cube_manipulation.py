# /// script
# requires-python = ">=3.12"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Train a cube manipulation policy with joint state or RGB observations."""

from dataclasses import dataclass, replace
from typing import Literal

import torch
import tyro

from robokit.env import Env, Observation
from robokit.helpers.rl import ppo, presets
from robokit.tasks.gripper.panda_pick import PANDA_PICK_ORIENTATION
from robokit.tasks.gripper.panda_pick_cartesian import PANDA_PICK_CARTESIAN, PANDA_PICK_CARTESIAN_RGB, pixels
from robokit.tasks.gripper.panda_push_box import PANDA_PUSH_BOX
from robokit.tasks.gripper.tabletop_cube import (
    SO101_CUBE_PICK,
    SO101_CUBE_PICK_RGB,
    TROSSEN_CUBE_PICK,
    TROSSEN_CUBE_PICK_RGB,
)


@dataclass
class Args:
    task: Literal[
        "panda-orientation",
        "panda-cartesian",
        "panda-cartesian-rgb",
        "panda-push",
        "so101",
        "so101-rgb",
        "trossen",
        "trossen-rgb",
    ] = "panda-orientation"
    num_envs: int = 256
    minutes: float = 5.0
    physics: str = "mjwarp"
    renderer: str = "mujoco"


def flat_pixels(env: Env) -> torch.Tensor:
    """Flatten the front camera for the default PPO actor and critic."""
    return pixels(env).flatten(1)


if __name__ == "__main__":
    args = tyro.cli(Args)
    task = {
        "panda-orientation": PANDA_PICK_ORIENTATION,
        "panda-cartesian": PANDA_PICK_CARTESIAN,
        "panda-cartesian-rgb": PANDA_PICK_CARTESIAN_RGB,
        "panda-push": PANDA_PUSH_BOX,
        "so101": SO101_CUBE_PICK,
        "so101-rgb": SO101_CUBE_PICK_RGB,
        "trossen": TROSSEN_CUBE_PICK,
        "trossen-rgb": TROSSEN_CUBE_PICK_RGB,
    }[args.task]
    obs = dict(task.observations)
    if "camera" in obs:
        obs["policy"] = [*obs["policy"], *obs.pop("camera")]
    if args.task == "panda-cartesian-rgb":
        obs = {key: [Observation(flat_pixels)] for key in obs}
    env = Env(replace(task, observations=obs, num_envs=args.num_envs, physics=args.physics, renderer=args.renderer))
    try:
        learner = ppo.PPO(env, presets.cube_manipulation)
        learner.train(env, args.minutes)
    finally:
        env.close()
