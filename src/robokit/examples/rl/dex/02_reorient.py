# /// script
# requires-python = ">=3.12"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Reorient: a hand (LEAP by default) learns to turn a cube to goal after goal with PPO on 4096 MuJoCo Warp worlds.

Usage:
    uv run src/robokit/examples/rl/dex/02_reorient.py --minutes 30 [--hand xhand]
"""

import time
from dataclasses import dataclass, replace

import tyro

from robokit.env import Build, Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.dex.reorient import REORIENT, Tally, build_scene


@dataclass
class Args:
    hand: str = "leap"
    """The hand (`robokit.assets.robots.end_effectors.NAMES`)."""
    num_envs: int = 4096
    """Sim worlds."""
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    minutes: float = 30.0
    """Wall time to train, compilation included."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    scene = Build(build_scene, hand=args.hand)
    env = Env(replace(REORIENT, scene=scene, num_envs=args.num_envs, physics=args.physics))
    learner = ppo.PPO(env, presets.reorient)
    t = time.perf_counter()
    actor = learner.train(env, args.minutes)
    steps_per_s = learner.it * learner.config.horizon * env.num_envs / (time.perf_counter() - t)
    # first episodes span `evaluate`'s 1000 steps: the mean of the tally's per-step shares is the episode total
    tally = env.component(Tally)
    metrics = {"episode_reward": lambda: tally.value[0], "successes": lambda: tally.value[1]}
    print({**ppo.evaluate(env, actor, metrics), "steps_per_s": round(steps_per_s)})  # training env steps/s
