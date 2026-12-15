# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Train a classical-control task with PPO on any physics backend."""

import dataclasses
import importlib
import time
from typing import Callable, Literal, Optional, get_args

import torch
import tyro

from robokit.env import Build, Env, EnvConfig, Scene, Use
from robokit.helpers.rl import ppo, presets


Domain = Literal[
    "acrobot",
    "ball_in_cup",
    "cartpole",
    "cheetah",
    "finger",
    "fish",
    "hopper",
    "humanoid",
    "pendulum",
    "point_mass",
    "reacher",
    "swimmer",
    "walker",
]


def load(domain: str, task: str, num_envs: int = 4096, device: Optional[str] = None, seed: int = 0) -> EnvConfig:
    """`robokit.tasks.classic_control.<domain>.<TASK>` in `num_envs` worlds on `device`, its first reset seeded."""
    config = getattr(importlib.import_module(f"robokit.tasks.classic_control.{domain}"), task.upper())
    scene, joints = config.scene, config.components["joints"]  # a `Build` or a bare builder, a `Use` or a bare class
    fn: Callable[..., Scene] = scene.fn if isinstance(scene, Build) else scene
    params = scene.params if isinstance(scene, Build) else {}
    joints = joints if isinstance(joints, Use) else Use(joints)
    return dataclasses.replace(
        config,
        num_envs=num_envs,
        scene=Build(fn, **params, device=device),
        components={**config.components, "joints": Use(joints.cls, **joints.params, seed=seed)},
    )


@dataclasses.dataclass
class Args:
    domain: Domain = "cartpole"
    task: str = "swingup"
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    num_envs: int = 4096
    seed: int = 0
    minutes: float = 1.0
    updates: Optional[int] = None
    """Stop after this many PPO updates, regardless of elapsed time."""
    threshold: Optional[float] = None
    """Stop when deterministic evaluation reaches this episode return."""
    eval_every: int = 10
    """PPO updates between evaluations when using a threshold."""
    eval_worlds: int = 32
    """The number of parallel evaluation episodes."""
    list_tasks: bool = False


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.list_tasks:
        for domain in get_args(Domain):
            module = importlib.import_module(f"robokit.tasks.classic_control.{domain}")
            print("\n".join(f"{domain}/{k.lower()}" for k, v in vars(module).items() if isinstance(v, EnvConfig)))
        raise SystemExit
    if args.eval_every < 1 or args.eval_worlds < 1:
        raise ValueError("eval_every and eval_worlds must be positive")
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    config = dataclasses.replace(load(args.domain, args.task, args.num_envs, seed=args.seed), physics=args.physics)
    env = Env(config)
    learner = ppo.PPO(env, presets.classic_control)
    eval_env = Env(
        dataclasses.replace(
            load(args.domain, args.task, device=str(env.device), seed=args.seed + 10000),
            num_envs=args.eval_worlds,
            physics=args.physics,
        )
    )
    steps = config.terminations["timeout"].params["steps"]
    while True:
        learner.update(env)
        if env.device.type == "cuda":
            torch.cuda.synchronize(env.device)
        elapsed = time.perf_counter() - start
        last = learner.it >= args.updates if args.updates is not None else elapsed >= args.minutes * 60
        if last or (args.threshold is not None and learner.it % args.eval_every == 0):
            with torch.random.fork_rng([env.device] if env.device.type == "cuda" else []), torch.no_grad():
                obs, _ = eval_env.reset(seed=0)
                total = torch.zeros(eval_env.num_envs, device=eval_env.device)
                for _ in range(steps):
                    obs, reward, *_ = eval_env.step(learner.actor(obs["policy"]))
                    total += reward
                ret = float(total.mean())
            elapsed = time.perf_counter() - start
            print(f"update={learner.it} seconds={elapsed:.3f} episode_return={ret:.3f}", flush=True)
            if last or (args.threshold is not None and ret >= args.threshold):
                break
