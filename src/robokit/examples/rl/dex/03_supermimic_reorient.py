# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportOperatorIssue=false
"""Train a hand to turn a cube (`robokit.tasks.dex.supermimic_reorient`) through a learned world model in under 10 min.

Usage:
    uv run src/robokit/examples/rl/dex/03_supermimic_reorient.py train --out runs/r0 --seed 0 [--hand xhand]
    uv run src/robokit/examples/rl/dex/03_supermimic_reorient.py eval --policy runs/r0/policy.pt [--hand xhand]
"""

# The actor is Dex-SuperMimic's.

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Dict, List, Union

import torch
import tyro
from torch import nn
from torch.optim.adam import Adam
from torch.optim.optimizer import Optimizer

from robokit import mdp
from robokit.env import Build, Env, EnvConfig, Termination
from robokit.tasks.dex.supermimic_reorient import (
    SPEC,
    SUPERMIMIC_REORIENT,
    Control,
    Task,
    build_scene,
)


def task_config(hand: str, **changes: Any) -> EnvConfig:
    """`SUPERMIMIC_REORIENT` on `hand`, with `changes`."""
    return replace(SUPERMIMIC_REORIENT, scene=Build(build_scene, hand=hand), **changes)


def flat_memory(task: Task, m: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([m[k] for k in task.memory], -1)


def unflat_memory(task: Task, v: torch.Tensor) -> Dict[str, torch.Tensor]:
    return dict(zip(task.memory, v.split(tuple(task.memory.values()), -1)))


def unflat_history(task: Task, o: torch.Tensor) -> torch.Tensor:
    return torch.cat([t.view(-1, 3, d) for t, d in zip(o.split([3 * d for d in task.frame], -1), task.frame)], -1)


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    theta = v.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return Task.quat_matrix(torch.cat([torch.cos(theta / 2), torch.sin(theta / 2) * v / theta], -1))


class Norm(nn.Module):
    """Running mean/variance normalizer, updated in place (CUDA graphs read its buffers)."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor, w: torch.Tensor):
        """Add the rows of `x` (..., dim) weighted by `w` (...,), 0 or 1."""
        x, w = x.reshape(-1, x.shape[-1]), w.reshape(-1, 1).float()
        n = w.sum().clamp(min=1)
        mean = (x * w).sum(0) / n
        var = ((x - mean).square() * w).sum(0) / n
        tot = self.count + n
        delta = mean - self.mean
        self.var.copy_((self.var * self.count + var * n + delta.square() * self.count * n / tot) / tot)
        self.mean.add_(delta * n / tot)
        self.count.copy_(tot)

    def std(self) -> torch.Tensor:
        return (self.var + self.eps**2).sqrt()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()


def mlp(dims: List[int], act: type = nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers = []
    for a, b in zip(dims[:-2], dims[1:-1]):
        layers += [nn.Linear(a, b), *([nn.LayerNorm(b)] if layer_norm else []), act()]
    return nn.Sequential(*layers, nn.Linear(dims[-2], dims[-1]))


class Actor(nn.Module):
    """The actor: normalized observations, an ELU MLP, tanh."""

    def __init__(self, obs: int, nj: int):
        super().__init__()
        self.norm, self.net = Norm(obs), mlp([obs, 512, 256, 128, nj])
        nn.init.orthogonal_(self.net[-1].weight, 0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(self.norm(obs)))


class WorldModel(nn.Module):
    """A LayerNorm-SiLU MLP that predicts the next palm-frame state from the state, gravity and the PD targets."""

    def __init__(self, nx: int, nu: int):
        super().__init__()
        self.norm, self.delta = Norm(nx + 3 + nu), Norm(nx - 6, eps=1e-4)  # the state's change: its rotation as 3
        self.net = mlp([nx + 3 + nu, 2048, 2048, 2048, nx - 6], nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = self.net(self.norm(torch.cat([x, g, u], -1)))
        d = y.float() * self.delta.std() + self.delta.mean
        r = x[:, -15:-6].view(-1, 3, 3) @ so3_exp(d[:, -9:-6])  # the cube's rotation, then its velocities
        return torch.cat([x[:, :-15] + d[:, :-9], r.flatten(1), x[:, -6:] + d[:, -6:]], -1)


def difference(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """y - x as the world model's changes (the cube rotation's as a rotation vector)."""
    r = x[..., -15:-6].unflatten(-1, (3, 3)).transpose(-1, -2) @ y[..., -15:-6].unflatten(-1, (3, 3))
    return torch.cat([y[..., :-15] - x[..., :-15], Task.so3_log(r), y[..., -6:] - x[..., -6:]], -1)


class Critic(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm, self.net = Norm(dim), mlp([dim, 512, 512, 256, 128, 1])

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(f))[..., 0]


def critic_features(task: Task, x: torch.Tensor, g: torch.Tensor, m: Dict[str, torch.Tensor]) -> torch.Tensor:
    """The observation frame, the state, gravity and the goal logic's progress."""
    progress = [m["hold"] / SPEC.hold, m["window"], m["timer"] / SPEC.window, m["rsnap"] / SPEC.window, m["within"],
                m["cage"] / SPEC.max_outside, (m["age"] / SPEC.warmup).clamp(max=1)]  # fmt: skip
    return torch.cat([task.observation(x, m), x, g, *progress], -1)


@dataclass
class TrainConfig:
    out: str
    seed: int = 0
    hand: str = "wuji1"
    """The hand (`robokit.assets.robots.end_effectors.NAMES` or "wuji1", Wuji Hand 1)."""
    launched: float = 0.0
    """Launch time (time.time()); the budget counts from it (0: from now)."""
    budget: float = 595.0
    """Seconds from launch to the saved policy."""
    iterations: int = 0
    """Also stop after this many iterations (0: the budget only)."""
    worlds: int = 1024
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    eval_worlds: int = 1024


def train(cfg: TrainConfig):
    t_start = cfg.launched or time.time()
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg)))
    log = out / "log.txt"
    log.write_text("")

    def say(msg: str):
        line = f"[{time.time() - t_start:7.0f}s] {msg}"
        print(line, flush=True)
        with log.open("a") as f:
            f.write(line + "\n")

    timeout = Termination(mdp.time_out, time_out=True, steps=round(50.0 / SPEC.dt))  # 50 s episodes
    terminations = {**SUPERMIMIC_REORIENT.terminations, "timeout": timeout}
    env = Env(task_config(cfg.hand, num_envs=cfg.worlds, physics=cfg.physics, terminations=terminations))
    dev = "cuda"
    control, n = env.component(Control), cfg.worlds  # control: the memory and the task
    task = control.task
    cap = 1000  # replay steps per world
    nj, nx, obs = task.nj, control.x.shape[1], 3 * sum(task.frame)
    actor, wm = Actor(obs, nj).to(dev), WorldModel(nx, nj).to(dev)
    critic = Critic(sum(task.frame) + nx + 3 + 7).to(dev)  # `critic_features`
    opt_wm = Adam(wm.parameters(), lr=6e-4, capturable=True)
    opt_actor = Adam(actor.parameters(), lr=6e-4, betas=(0.9, 0.95), capturable=True)
    opt_critic = Adam(critic.parameters(), lr=6e-4, capturable=True)
    dims = {"x": nx, "x1": nx, "g": 3, "u": nj, "m": sum(task.memory.values()), "obs": obs, "done": 1, "valid": 1}
    buf = {k: torch.zeros(cap, n, d, device=dev) for k, d in dims.items()}
    ptr, size = torch.zeros((), dtype=torch.long, device=dev), torch.zeros((), dtype=torch.long, device=dev)

    @torch.no_grad()
    def collect(steps: int):
        for _ in range(steps):
            obs, x, g, m = env.get_observation()["policy"], control.x, control.g, flat_memory(task, control.m)
            actor.norm.update(obs, torch.isfinite(obs).all(-1))
            a = (actor(obs) + 0.5 * torch.randn(n, nj, device=dev)).clamp(-1, 1)  # exploration noise
            u = task.ema(a, control.m)
            _, _, dropped, timeout, _ = env.step(a)
            x1 = control.x  # the state after the physics, before the reset
            env.reset(options={"reset_mask": dropped | timeout})
            valid = torch.isfinite(x).all(-1) & torch.isfinite(x1).all(-1)
            x, x1 = torch.nan_to_num(x), torch.nan_to_num(x1)
            wm.norm.update(torch.cat([x, g, u], -1), valid)
            wm.delta.update(difference(x, x1), valid)
            row = {
                "x": x,
                "x1": x1,
                "g": g,
                "u": u,
                "m": m,
                "obs": obs,
                "done": (dropped | timeout)[:, None],
                "valid": valid[:, None],
            }
            for k, v in row.items():
                buf[k][ptr] = torch.nan_to_num(v.float())
            ptr.copy_((ptr + 1) % cap)
            size.copy_((size + 1).clamp(max=cap))

    def update(opt: Optimizer, loss: torch.Tensor, params: List[nn.Parameter], clip_value: float = 0.0):
        opt.zero_grad(set_to_none=False)
        loss.backward(inputs=params)
        norm = nn.utils.clip_grad_norm_(params, 1.0)
        if clip_value:
            nn.utils.clip_grad_value_(params, clip_value)
        for p in params:  # a non-finite gradient: a zero step, without a host sync
            p.grad.copy_(torch.where(torch.isfinite(norm), p.grad, torch.zeros_like(p.grad)))
        opt.step()

    def fit():
        """The world model's loss over 8 steps of replay, each step from its own prediction."""
        b, w = 2048, 8
        t0 = (torch.rand(b, device=dev) * (size - w + 1)).long()
        rows = (ptr - size + t0[:, None] + torch.arange(w, device=dev)) % cap
        j = torch.randint(n, (b, 1), device=dev)
        s = {k: v[rows, j] for k, v in buf.items()}
        alive = torch.cat([torch.ones_like(s["done"][:, :1]), 1 - s["done"][:, :-1]], 1).cumprod(1)
        mask = (alive * s["valid"].cumprod(1))[..., 0]
        x, loss = s["x"][:, 0], 0.0
        for k in range(w):
            x = wm(x, s["g"][:, k], s["u"][:, k])
            loss = loss + (difference(x, s["x1"][:, k]) / wm.delta.std()).square().mean(-1) * mask[:, k]
        loss = loss.sum() / b
        update(opt_wm, loss, list(wm.parameters()))
        return loss.detach()

    def imagine():
        """The actor's update through 24 imagined steps, then the critic's on their lambda-returns."""
        b, h, gamma, lam = 512, 24, 0.99, 0.95
        rows = (ptr - size + (torch.rand(b, device=dev) * size).long()) % cap
        j = torch.randint(n, (b,), device=dev)
        s = {k: v[rows, j] for k, v in buf.items()}
        x, g, m, hist = s["x"], s["g"], unflat_memory(task, s["m"]), unflat_history(task, s["obs"])
        survival, objective, feats, rewards, conts = torch.ones(b, device=dev), 0.0, [], [], []
        for t in range(h):
            feats.append(critic_features(task, x, g, m))
            a = actor(task.flat_history(hist))
            c = task.ema(a, m)
            x1 = wm(x, g, c)
            r, cage = task.reward(x, x1, m, c)
            d = torch.sigmoid((m["cage"][:, 0] - SPEC.max_outside + 0.5) / 0.25)  # the drop, from the counter before
            m, _ = task.command(x1, m, Task.random_rotation(b, dev), soft=True)
            m.update(c1=c, c2=m["c1"], a1=a, a2=m["a1"], cage=cage, age=m["age"] + 1)
            objective = objective + gamma**t * survival * r
            survival = survival * (1 - d)
            rewards.append(r.detach())
            conts.append((1 - d).detach())
            x = x1
            hist = torch.cat([hist[:, 1:], task.observation(x, m)[:, None]], 1)
        feats.append(critic_features(task, x, g, m))
        objective = objective + gamma**h * survival * critic(feats[-1])
        loss = -(objective * s["valid"][:, 0]).mean()
        update(opt_actor, loss, list(actor.parameters()), clip_value=0.1)
        f = torch.stack(feats).detach()
        critic.norm.update(f, torch.ones(f.shape[:2], device=dev))
        with torch.no_grad():
            values, targets = critic(f), []
            ret = values[-1]
            for t in reversed(range(h)):
                ret = rewards[t] + gamma * conts[t] * ((1 - lam) * values[t + 1] + lam * ret)
                targets.append(ret)
            targets = torch.stack(targets[::-1]).flatten()
        f = f[:-1].flatten(0, 1)
        for _ in range(2):  # the critic's epochs
            for ids in torch.argsort(torch.rand(f.shape[0], device=dev)).view(4, -1):
                update(opt_critic, (critic(f[ids]) - targets[ids]).square().mean(), list(critic.parameters()))
        return loss.detach(), survival.mean().detach()

    graphs = {}

    def run(name: str, fn):
        """`fn` as a CUDA graph (captured after 3 warm-up calls on a side stream)."""
        if name not in graphs:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = fn()
            graphs[name] = (graph, result)
        graphs[name][0].replay()
        return graphs[name][1]

    collect(64)  # warm-up
    torch.save(actor.state_dict(), out / "policy.pt")  # torch.save's lazy imports now, not at the deadline
    say("setup done, 64 warm-up steps")
    deadline, it, t_train = t_start + cfg.budget, 0, time.time()
    while time.time() < deadline and not 0 < cfg.iterations <= it:
        collect(2)  # env steps per iteration
        for _ in range(3):
            wm_loss = run("wm", fit)
        for _ in range(3):
            pi_loss, surv = run("pi", imagine)
        it += 1
        torch.cuda.synchronize()  # the deadline in GPU time
        if it % 100 == 0:
            losses = f"wm {float(wm_loss):.3f} actor {float(pi_loss):.3f} survival {float(surv):.3f}"
            say(f"it {it} {losses} ({(time.time() - t_train) / it:.3f} s/it)")
    torch.save(actor.state_dict(), out / "policy.pt")
    train_s = time.time() - t_start
    say(f"trained {it} iterations, saved at {train_s:.0f} s")
    del env, buf, graphs
    goals, drops = evaluate(actor.eval(), cfg.hand, cfg.eval_worlds)
    steps_per_s = (64 + 2 * it) * n / train_s  # training env steps/s, setup included
    say(f"[eval] goals_per_env {goals:.3f} drops_per_env {drops:.3f} steps_per_s {steps_per_s:.0f}")
    (out / "result.json").write_text(json.dumps({"train_s": train_s, "iterations": it, "goals": goals, "drops": drops}))


@dataclass
class EvalConfig:
    policy: str
    """policy.pt from `train`."""
    hand: str = "wuji1"
    """The hand it was trained on."""
    worlds: int = 1024
    steps: int = 3000
    seed: int = 0


@torch.no_grad()
def evaluate(policy: nn.Module, hand: str = "wuji1", worlds: int = 1024, steps: int = 3000, seed: int = 0) -> tuple:
    """Goals reached and drops per world in `steps` play steps (60 s)."""
    torch.manual_seed(seed)
    env = Env(task_config(hand, num_envs=worlds))
    goals, drops = torch.zeros(worlds, device=env.device), torch.zeros(worlds, device=env.device)
    obs = env.get_observation()
    for _ in range(steps):
        _, _, dropped, timeout, _ = env.step(policy(obs["policy"]))
        goals += env.component(Control).reached & ~(dropped | timeout)
        obs, _ = env.reset(options={"reset_mask": dropped | timeout})
        drops += dropped
    return float(goals.mean()), float(drops.mean())


def main(cfg: Union[TrainConfig, EvalConfig]):
    if isinstance(cfg, TrainConfig):
        return train(cfg)
    weights = torch.load(cfg.policy, map_location="cuda")
    actor = Actor(weights["norm.mean"].numel(), weights[list(weights)[-1]].numel()).cuda()  # sizes from the weights
    actor.load_state_dict(weights)
    t = time.time()
    goals, drops = evaluate(actor.eval(), cfg.hand, cfg.worlds, cfg.steps, cfg.seed)
    print(f"goals_per_env {goals:.3f} drops_per_env {drops:.3f} ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main(tyro.cli(Union[Annotated[TrainConfig, tyro.conf.subcommand("train")],
                        Annotated[EvalConfig, tyro.conf.subcommand("eval")]]))  # fmt: skip
