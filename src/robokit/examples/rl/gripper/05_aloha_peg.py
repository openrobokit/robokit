# /// script
# requires-python = ">=3.12"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Aloha peg insertion: two ALOHA arms learn with PPO to lift a socket and a peg and push the peg in, in the air.

Usage:
    uv run src/robokit/examples/rl/gripper/05_aloha_peg.py --minutes 15
"""

from dataclasses import dataclass, replace

import tyro

from robokit import mdp
from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.gripper.aloha_peg import ALOHA_PEG


@dataclass
class Args:
    minutes: float = 15.0
    """Wall time to train, compilation included."""
    num_envs: int = 1024
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    """MuJoCo Warp worlds."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    env = Env(replace(ALOHA_PEG, num_envs=args.num_envs, physics=args.physics))
    policy = ppo.PPO(env, presets.aloha_peg).train(env, args.minutes)
    # each step's metric x steps: sums over each episode
    episode, first = ALOHA_PEG.terminations["timeout"].params["steps"], env.component(mdp.FirstEpisode)
    metrics = {"episode_reward": lambda: first.counted * episode, "success": lambda: first.success * episode}
    print(ppo.evaluate(env, policy, metrics, steps=episode))
