# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""H1 gait: a Unitree H1 learns to walk at joystick commands with a given step rate and swing height, on 8192 worlds.

Usage:
    uv run src/robokit/examples/rl/locomotion/03_h1_gait.py --minutes 5
"""

from dataclasses import dataclass, replace

import torch
import tyro

from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.locomotion.h1_gait import H1_GAIT


@dataclass
class Args:
    minutes: float = 5.0
    """Wall time to train, compilation included."""
    num_envs: int = 8192
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    """MuJoCo Warp worlds."""
    noise_level: float = 0.6
    """The scale of the observation noise."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    for observation in [o for group in H1_GAIT.observations.values() for o in group]:
        observation.noise *= args.noise_level / 0.6  # the task's noise is at scale 0.6
    env = Env(replace(H1_GAIT, num_envs=args.num_envs, physics=args.physics))
    learner = ppo.PPO(env, presets.h1_gait)
    policy = learner.train(env, args.minutes)
    episode = H1_GAIT.terminations["timeout"].params["steps"]
    first = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)  # in its first episode since evaluate's reset

    def episode_reward() -> torch.Tensor:
        """Each step's share of each world's first-episode return: their mean over `episode` steps is that return."""
        share = env.reward * first * episode
        first.logical_and_(~(env.terminated | env.truncated))
        return share

    print(ppo.evaluate(env, policy, {"episode_reward": episode_reward}, steps=episode))
