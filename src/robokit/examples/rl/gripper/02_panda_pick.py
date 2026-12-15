# /// script
# requires-python = ">=3.12"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Panda pick: a Franka Panda learns with PPO on 4096 MuJoCo Warp worlds to lift a cube to a random target 20-40 cm up.

Usage:
    uv run src/robokit/examples/rl/gripper/02_panda_pick.py --minutes 5
"""

from dataclasses import dataclass, replace

import tyro

from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.gripper.panda_pick import PANDA_PICK, Target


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
    env = Env(replace(PANDA_PICK, num_envs=args.num_envs, physics=args.physics))
    learner = ppo.PPO(env, presets.panda_pick)
    policy = learner.train(env, args.minutes)
    target = env.component(Target).target
    episode = PANDA_PICK.terminations["timeout"].params["steps"]
    # the return per episode at each step's reward, and the share of worlds with the cube at its target
    metrics = {
        "episode_reward": lambda: env.reward * episode,
        "at_target": lambda: 1.0 * ((target - env.sim.entity("box").data.root_link_pos_w).norm(dim=1) < 0.05),
    }
    print(ppo.evaluate(env, policy, metrics))
