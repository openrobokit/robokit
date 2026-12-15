# /// script
# requires-python = ">=3.12"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Aloha handover: two ALOHA arms learn to pass a box between their grippers and carry it to a target, on 2048 worlds.

Usage:
    uv run src/robokit/examples/rl/gripper/04_aloha_handover.py --minutes 10
"""

from dataclasses import dataclass, replace

import tyro

from robokit import mdp
from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.gripper.aloha_handover import ALOHA_HANDOVER


@dataclass
class Args:
    minutes: float = 10.0
    """Wall time to train, compilation included."""
    num_envs: int = 2048
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    """MuJoCo Warp worlds."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    env = Env(replace(ALOHA_HANDOVER, num_envs=args.num_envs, physics=args.physics))
    learner = ppo.PPO(env, presets.aloha_handover)
    policy = learner.train(env, args.minutes)
    # each metric times the steps: its sum over each world's first episode
    episode, first = ALOHA_HANDOVER.terminations["timeout"].params["steps"], env.component(mdp.FirstEpisode)
    metrics = {"episode_reward": lambda: first.counted * episode, "success": lambda: first.success * episode}
    print(ppo.evaluate(env, policy, metrics, steps=episode))
