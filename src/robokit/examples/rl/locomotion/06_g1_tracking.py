# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""G1 tracking: a Unitree G1 learns to track a LAFAN1 dance on 4096 MuJoCo Warp worlds, scored on tracking errors.

Usage:
    uv run src/robokit/examples/rl/locomotion/06_g1_tracking.py --minutes 10
"""

from dataclasses import dataclass, replace

import tyro

from robokit.env import Env, Use
from robokit.helpers.rl import ppo, presets
from robokit.tasks.locomotion.g1_tracking import G1_TRACKING, G1_TRACKING_PROPRIO, MOTION, Motion


@dataclass
class Args:
    minutes: float = 10.0
    """Wall time to train, compilation included."""
    num_envs: int = 4096
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    state_estimation: bool = True
    """Give the policy estimated anchor position and base linear velocity."""
    clip: str = MOTION
    """The G1 LAFAN1 clip to track (`robokit.assets.datasets.lafan1`)."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    preset = G1_TRACKING if args.state_estimation else G1_TRACKING_PROPRIO
    env = Env(
        replace(
            preset,
            num_envs=args.num_envs,
            physics=args.physics,
            components={**preset.components, "motion": Use(Motion, clip=args.clip)},
        )
    )
    learner = ppo.PPO(env, presets.g1_tracking)
    policy = learner.train(env, args.minutes)
    print(
        ppo.evaluate(env, policy)
    )  # the tracking errors and success rate are zero-weight rewards, among the logged ones
