# /// script
# requires-python = ">=3.12"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Go1 handstand: a Unitree Go1 learns to balance on its front feet on 4096 MuJoCo Warp worlds.

Usage:
    uv run src/robokit/examples/rl/locomotion/05_go1_handstand.py --minutes 5
"""

from dataclasses import dataclass, replace

import torch
import tyro

from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.locomotion.go1_handstand import GO1_HANDSTAND


@dataclass
class Args:
    minutes: float = 5.0
    """Wall time to train, compilation included."""
    num_envs: int = 4096
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    """MuJoCo Warp worlds."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    env = Env(replace(GO1_HANDSTAND, num_envs=args.num_envs, physics=args.physics))
    policy = ppo.PPO(env, presets.go1_handstand).train(env, args.minutes)
    episode = GO1_HANDSTAND.terminations["timeout"].params["steps"]
    first = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)  # in its first episode since evaluate's reset

    def episode_reward() -> torch.Tensor:
        """Each step's share of each world's first-episode return: their mean over `episode` steps is that return."""
        share = env.reward * first * episode
        first.logical_and_(~(env.terminated | env.truncated))
        return share

    print(ppo.evaluate(env, policy, {"episode_reward": episode_reward}, steps=episode))
