# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Train PPO on AssembleNIST's six NIST board assemblies with cheaper physics, then score it on the scenes' own physics.

Usage:
    uv run src/robokit/examples/rl/gripper/06_nist_assembly.py --minutes 75
    uv run src/robokit/examples/rl/gripper/06_nist_assembly.py --eval ~/.robokit/runs/nist/model_001150.pt
    uv run src/robokit/examples/rl/gripper/06_nist_assembly.py --eval ~/.robokit/runs/nist/model_001150.pt \
        --eval-mean  # mean actions
"""

# The network is AlphaNIST's SimBa (Lee et al. 2025).

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import tyro
from torch import nn

from robokit.assets import RUNS_DIR
from robokit.assets.datasets import nist_assembly
from robokit.env import Build, Env, Event, Use
from robokit.helpers.rl import ppo, presets
from robokit.sim import SceneConfig
from robokit.tasks.gripper.nist_assembly import NIST_ASSEMBLY, Bank, Proprio, build_scene


class RunningNorm(nn.Module):
    """The running normalization of the proprio, clipped to 10 standard deviations."""

    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-5)).clamp(-10.0, 10.0)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        """Merge the statistics of the proprio of observations `x`, in place and without host syncs."""
        proprio = x[:, -self.mean.shape[0] :]
        samples = proprio.shape[0]
        delta = proprio.mean(0) - self.mean
        total = self.count + samples
        batch_var = proprio.var(0, unbiased=False)
        self.var.copy_((self.var * self.count + batch_var * samples + delta**2 * self.count * samples / total) / total)
        self.mean.add_(delta * samples / total)
        self.count.copy_(total)


class ResBlock(nn.Module):
    """SimBa's residual block: x + MLP(LayerNorm(x))."""

    def __init__(self, dim: int = 256, expansion: int = 1024):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, expansion)
        self.fc2 = nn.Linear(expansion, dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.ln(x))))


class SimBa(nn.Module):
    """A point encoder, then residual blocks on points and proprio."""

    def __init__(self, out: int, points: int, proprio: int, hidden: int = 256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(3 * points, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU())
        self.inp = nn.Linear(128 + proprio, hidden)
        self.blocks = nn.Sequential(ResBlock(hidden), ResBlock(hidden))
        self.ln = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, out)


class Policy(nn.Module):
    """AssembleNIST's actor-critic, named as its checkpoints: SimBa actor and critic, a log-std."""

    def __init__(self, points: int, proprio: int, init_std: float = 1.0):
        super().__init__()
        self.norm = RunningNorm(proprio)
        self.actor = SimBa(8, points, proprio)
        self.critic = SimBa(1, points, proprio)
        self.log_std = nn.Parameter(torch.full((8,), math.log(init_std)))
        nn.init.orthogonal_(self.actor.head.weight, 0.01)  # pyright: ignore[reportArgumentType]  # torch 2.4's stubs (Python 3.8)
        nn.init.zeros_(self.actor.head.bias)
        nn.init.orthogonal_(self.critic.head.weight, 1.0)  # pyright: ignore[reportArgumentType]  # torch 2.4's stubs (Python 3.8)
        nn.init.zeros_(self.critic.head.bias)


class Net(nn.Module):
    """The policy's actor (with its log-std) or critic, on `Proprio`'s observations, for robokit's PPO."""

    def __init__(self, policy: Policy, env: Env, critic: bool = False):
        super().__init__()
        self.obs_normalizer = policy.norm  # shared; PPO updates it after each update
        self.net = policy.critic if critic else policy.actor
        self.log_std = policy.log_std
        self.points = env.component(Bank).points
        self.split = env.component(Proprio, "policy/0").split
        self.finger_axis = self.points["left_finger_points"].new_tensor([0.0, 1.0, 0.0])  # the fingers open along y
        self.squash = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        task, tcp_pos, R_world_tcp, part, fingers, proprio = x.split(self.split, 1)
        # the part's and mating geometry's points, then the fingers', in the tcp frame, in dm
        task = task[:, 0].long()
        R_world_part = part[:, 3:].reshape(-1, 3, 3)
        part_points = part[:, None, :3] + self.points["part_points"][task] @ R_world_part.transpose(1, 2)
        world_points = torch.cat([part_points, self.points["mating_points"][task]], 1)
        left = self.points["left_finger_points"] + fingers[:, :1, None] * self.finger_axis
        right = self.points["right_finger_points"] - fingers[:, 1:, None] * self.finger_axis
        tcp_points = (world_points - tcp_pos[:, None]) @ R_world_tcp.reshape(-1, 3, 3)
        points = 10.0 * torch.cat([tcp_points, left, right], 1).flatten(1)
        hidden = self.net.inp(torch.cat([self.net.enc(points), self.obs_normalizer(proprio)], -1))
        with torch.autocast("cuda", torch.bfloat16):  # only the residual blocks, as AssembleNIST's run
            hidden = self.net.blocks(hidden)
        return self.net.head(self.net.ln(hidden))

    def dist(self, x: torch.Tensor, std_range: Tuple[float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        std = self.log_std.clamp(math.log(std_range[0]), math.log(std_range[1])).exp()  # clamped in log space
        return self(x), std


@dataclass(frozen=True)
class Args:
    """Train on `NIST_ASSEMBLY`'s physics, saving checkpoints, or score checkpoint `eval` on the scenes' own."""

    eval: str = ""  # a checkpoint to score instead of training, by AssembleNIST's evaluation
    eval_seeds: int = 5  # the evaluation's draws: per seed, `eval_draws` episodes per task
    eval_draws: int = 32
    eval_mean: bool = False  # mean actions; AssembleNIST's evaluation samples them
    run_dir: str = str(RUNS_DIR / "nist")  # where training saves a checkpoint every 50 iterations
    num_envs: int = NIST_ASSEMBLY.num_envs  # worlds to train on
    physics: str = "mjwarp"  # the physics backend (`robokit.sim.BACKENDS`)
    minutes: float = 75.0  # wall time to train
    seed: int = 0  # torch's


if __name__ == "__main__":
    args = tyro.cli(Args)
    learner_config = presets.nist_assembly
    torch.manual_seed(args.seed)
    data = nist_assembly.DIR
    tasks = [str(task) for task in np.load(data / "tables.npz")["tasks"]]
    if args.eval:
        # AssembleNIST's evaluation: each seed `s` draws every task's eval-bank entries with `rng(10_000 + s)`
        banks = [np.load(data / "banks" / f"{task}_eval.npz") for task in tasks]
        states = np.concatenate([bank["states"] for bank in banks])
        task_of = np.concatenate([np.full(len(bank["states"]), k) for k, bank in enumerate(banks)])
        offsets = np.cumsum([0] + [len(bank["states"]) for bank in banks])
        entries = []
        for seed in range(args.eval_seeds):
            rng = np.random.default_rng(10_000 + seed)
            entries += [
                offsets[k] + rng.integers(0, len(bank["states"]), args.eval_draws) for k, bank in enumerate(banks)
            ]
        entries = np.concatenate(entries)

        # one episode per entry on fine physics (the scenes' own), a success if assembled within 15 s safely
        fine = Build(build_scene, physics=SceneConfig(), njmax=2048, nconmax=512)
        components = {**NIST_ASSEMBLY.components, "bank": Use(Bank, entries=entries, states=states, task_of=task_of)}
        env = Env(replace(NIST_ASSEMBLY, num_envs=len(entries), scene=fine, components=components))
        points = sum(len(p) if p.ndim == 2 else p.shape[1] for p in env.component(Bank).points.values())
        policy = Policy(points, env.component(Proprio, "policy/0").split[-1]).cuda()
        policy.load_state_dict(torch.load(args.eval, map_location="cuda", weights_only=True)["model"])
        actor = Net(policy, env)
        ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        success, obs = torch.zeros_like(ended), env.get_observation()
        with torch.no_grad():
            for _ in range(NIST_ASSEMBLY.terminations["timeout"].params["steps"]):  # an ended episode keeps stepping
                mean, std = actor.dist(obs["policy"], learner_config.std_range)
                obs, _, terminated, truncated, _ = env.step(
                    mean if args.eval_mean else mean + std * torch.randn_like(mean)
                )
                success |= ~ended & env.component(Bank).succeeded  # its outcome is kept
                ended |= terminated | truncated
        family = np.concatenate([bank["family"] for bank in banks])[entries]
        success = success.cpu().numpy()
        # report the mean and std over seeds
        per_seed = success.reshape(args.eval_seeds, -1).mean(1)
        actions = "mean" if args.eval_mean else "sampled"
        print(f"{actions} actions, {len(success)} episodes: success {per_seed.mean():.3f} ± {per_seed.std():.3f}")
        print("tasks:", {task: round(float(success[task_of[entries] == k].mean()), 3) for k, task in enumerate(tasks)})
        families = ("loose", "pickup", "inhand", "partial", "near")  # AssembleNIST's reset families, bank["family"]
        print("families:", {name: round(float(success[family == i].mean()), 3) for i, name in enumerate(families)})
    else:
        marks = [
            torch.cuda.Event(enable_timing=True) for _ in range(3)
        ]  # the rollout's start and end, the update's end

        def curriculum(env: Env, step: int):  # Success Guided Sampling, then the rollout starts
            Bank.success_guided(env, step)
            marks[0].record()  # pyright: ignore[reportCallIssue]  # torch 2.4's stubs (Python 3.8)

        # each step's end: the last one in an update is the rollout's
        events = {"mark": Event(lambda env: marks[1].record())}  # pyright: ignore[reportCallIssue]  # torch 2.4's stubs (Python 3.8)
        env = Env(
            replace(NIST_ASSEMBLY, num_envs=args.num_envs, physics=args.physics, events=events, curriculum=curriculum)
        )
        env.sim.opt.warn_overflow = 0  # rows past `njmax` drop, as in AssembleNIST's run
        points = sum(len(p) if p.ndim == 2 else p.shape[1] for p in env.component(Bank).points.values())
        policy = Policy(points, env.component(Proprio, "policy/0").split[-1]).cuda()
        actor = Net(policy, env)
        critic = Net(policy, env, critic=True)
        learner = ppo.PPO(env, learner_config, actor=actor, critic=critic)
        bank = env.component(Bank)
        Path(args.run_dir).mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        while time.perf_counter() - start < args.minutes * 60:  # `PPO.train`'s loop, with logs and checkpoints
            learner.update(env)
            marks[2].record()  # pyright: ignore[reportCallIssue]  # torch 2.4's stubs (Python 3.8)
            marks[2].synchronize()
            it = learner.it
            if it % 10 == 0 or it <= 3:
                rollout = marks[0].elapsed_time(marks[1]) / 1e3
                update = marks[1].elapsed_time(marks[2]) / 1e3
                lr = float(learner.opt.param_groups[0]["lr"])
                std = float(policy.log_std.exp().mean())
                print(
                    f"it {it} {time.perf_counter() - start:.0f} s: rollout {rollout:.2f} s update {update:.2f} s, "
                    f"success {bank.success_rate:.3f} of {bank.episodes} episodes, lr {lr:.1e}, std {std:.3f}",
                    flush=True,
                )
            if it % 50 == 0:
                torch.save({"model": policy.state_dict(), "it": it}, Path(args.run_dir) / f"model_{it:06d}.pt")
