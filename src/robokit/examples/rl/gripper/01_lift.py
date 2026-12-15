# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,newton,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Lift: a YAM arm learns to carry a cube to random targets with PPO on 4096 MuJoCo Warp worlds, then is scored.

Usage:
    uv run src/robokit/examples/rl/gripper/01_lift.py --minutes 5
    uv run src/robokit/examples/rl/gripper/01_lift.py --minutes 5 --physics newton
"""

from dataclasses import dataclass, replace
from typing import Literal

import torch
import tyro

from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.gripper.lift import LIFT, LIFT_CUBES, LIFT_DEPTH, LIFT_RGB, Target


@dataclass
class Args:
    minutes: float = 5.0
    """Wall time to train, compilation included."""
    num_envs: int = 4096
    """Simulated worlds."""
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    observations: Literal["state", "rgb", "depth", "segmentation"] = "state"
    """Observation mode: proprioception and either object state or wrist-camera pixels."""
    renderer: str = "mujoco"
    """The wrist-camera renderer for visual modes."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    preset = {"state": LIFT, "rgb": LIFT_RGB, "depth": LIFT_DEPTH, "segmentation": LIFT_CUBES}[args.observations]
    env = Env(replace(preset, num_envs=args.num_envs, physics=args.physics, renderer=args.renderer))
    learner = ppo.PPO(env, presets.lift)
    policy = learner.train(env, args.minutes)
    target = env.component(Target)

    def at_goal() -> torch.Tensor:
        return ((target.cube_position() - target.target).norm(dim=1) < 0.05).float()

    print(ppo.evaluate(env, policy, {"at_goal": at_goal}))
