"""Run PPO with GAE, a KL-adaptive learning rate and observation normalizers, capturing each update as a CUDA graph."""

import math
import time
from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Tuple, cast

import gymnasium as gym
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.adam import Adam
from torch.optim.optimizer import Optimizer

from robokit.env import Env, Policy


@dataclass(frozen=True)
class PPOConfig:
    """PPO hyperparameters for locomotion and manipulation tasks.

    Example:
        >>> # xdoctest: +REQUIRES(module:torch)
        >>> PPOConfig(entropy=0.005).horizon
        24
    """

    gamma: float = 0.99
    """Discount."""
    value_coef: float = 1.0
    """Value loss weight."""
    entropy: float = 0.01
    """Entropy bonus weight."""
    lr: float = 1e-3
    """Initial learning rate."""
    critic_lr: Optional[float] = None
    """The critic's fixed learning rate; None: the actor's adaptive one."""
    lr_range: Tuple[float, float] = (1e-5, 1e-2)
    """Bounds of the adaptive learning rate."""
    kl: float = 0.01
    """Target KL divergence per minibatch: the rate divides by 1.5 above `2 kl`, multiplies by 1.5 under `kl / 2`."""
    epochs: int = 5
    """Passes over each rollout."""
    minibatches: int = 4
    """Minibatches per pass."""
    reshuffle: bool = False
    """A new minibatch split each pass, not one split per update."""
    grad_clip: Literal["network", "joint"] = "network"
    """Clip each network's gradient norm at 1 (shared parameters count as the actor's), or one norm over both."""
    horizon: int = 24
    """Env steps per world per rollout."""
    hidden: Tuple[int, ...] = (512, 256, 128)
    """Hidden widths of the actor's and the critic's ELU MLPs."""
    init_std: float = 1.0
    """Initial action std."""
    std_range: Tuple[float, float] = (1e-6, 1e6)
    """Clamp of the action std."""
    std: Literal["global", "state"] = "global"
    """`global`: a learned std per action; `state`: a softplus std per sample, actions tanh-squashed."""
    squash_entropy: bool = False
    """With `std="state"`, the squashed entropy (tanh log-Jacobian at a sample added): saturation loses entropy."""
    normalize: bool = True
    """Empirical normalization of both networks' observations (off for cartpole)."""
    normalize_rollout: bool = False
    """The actor's normalizer takes each rollout step before acting, the critic's the rollout before the epochs."""

    def restored(self, saved: Mapping[str, Any]) -> "PPOConfig":
        """This config with a saved run's values (its `asdict`, as JSON) for the fields it still has.

        Example:
            >>> # xdoctest: +REQUIRES(module:torch)
            >>> PPOConfig().restored({"horizon": 8, "dropped_field": 1}).horizon
            8
        """
        return replace(self, **{f.name: saved[f.name] for f in fields(self) if f.name in saved})


class Normalizer(nn.Module):
    """Empirical normalization: running mean and variance over every sample seen; 0.01 added to the std.

    Example:
        >>> # xdoctest: +REQUIRES(module:torch)
        >>> (norm := Normalizer(2)).update(torch.tensor([[1.0, 2.0], [3.0, 6.0]]))
        >>> norm(torch.tensor([[2.0, 4.0]])).tolist()
        [[0.0, 0.0]]
    """

    def __init__(self, dim: int):
        super().__init__()
        for name, value in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
            self.register_buffer(name, torch.full((1, dim), value))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + 0.01)  # pyright: ignore[reportOperatorIssue]

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        self.count += x.shape[0]
        rate, mean = x.shape[0] / self.count, x.mean(0, keepdim=True)
        delta = mean - self._mean
        self._mean += rate * delta
        self._var += rate * (x.var(0, unbiased=False, keepdim=True) - self._var + delta * (mean - self._mean))
        self._std.copy_(self._var.sqrt())  # pyright: ignore[reportCallIssue]


class Model(nn.Module):
    """A normalizer, an ELU MLP and a scalar std per action.

    Args:
        state_std: the MLP also outputs each std, and actions are tanh-squashed (`squash`): `forward` is the tanh mean.
        normalize: an empirical normalizer, else the identity.

    Example:
        >>> # xdoctest: +REQUIRES(module:torch)
        >>> tuple(Model(48, 12, hidden=(64, 64), std=1.0)(torch.zeros(5, 48)).shape)
        (5, 12)
        >>> tuple(Model(48, 12, hidden=(64, 64), std=1.0, state_std=True).dist(torch.zeros(5, 48), (0.0, 9.0))[1].shape)
        (5, 12)
    """

    def __init__(
        self,
        obs_dim: int,
        out_dim: int,
        hidden: Tuple[int, ...],
        std: float = 0.0,
        state_std: bool = False,
        normalize: bool = True,
    ):
        super().__init__()
        dims, self.state_std, self.squash = (obs_dim, *hidden), state_std, state_std
        self.obs_normalizer = Normalizer(obs_dim) if normalize else nn.Identity()
        layers = [layer for a, b in zip(dims, dims[1:]) for layer in (nn.Linear(a, b), nn.ELU())]
        self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], out_dim * (1 + state_std)))
        self.std_shift = math.log(math.expm1(std)) if state_std else 0.0  # softplus(shift) = std initially
        if std and not state_std:  # the actor's
            self.distribution = nn.Module()
            self.distribution.std_param = nn.Parameter(torch.full((out_dim,), std))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.mlp(self.obs_normalizer(obs))
        return out.chunk(2, -1)[0].tanh() if self.state_std else out

    def dist(self, obs: torch.Tensor, std_range: Tuple[float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        """The actor's Gaussian (before any tanh): its mean and std, the std per action or per sample and action."""
        out = self.mlp(self.obs_normalizer(obs))
        if self.state_std:
            mean, raw = out.chunk(2, -1)
            return mean, (F.softplus(raw + self.std_shift) + 1e-3).clamp(*std_range)  # a 0.001 floor
        return out, self.distribution.std_param.clamp(*std_range)  # pyright: ignore[reportCallIssue]


def _log_density(z: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return -0.5 * (z * z).sum(-1) - std.log().sum(-1) - 0.5 * z.shape[-1] * math.log(2 * math.pi)


class _RolloutInference:
    """Replay built-in policy and value inference into separate rows of the rollout; with `capture_env`, the env too."""

    def __init__(self, actor: Model, critic: Model, config: PPOConfig, obs_a: torch.Tensor, obs_c: torch.Tensor):
        self.actor, self.critic, self.config = actor, critic, config
        self.obs_a, self.obs_c = obs_a.clone(), obs_c.clone()
        self.index = torch.zeros(1, dtype=torch.long, device=obs_a.device)
        mean, std = actor.dist(obs_a, config.std_range)
        val = critic(obs_c).squeeze(-1)
        fields = {"mean": mean, "std": std.expand_as(mean), "val": val, "act": mean, "logp": val}
        self.rows = {name: x.new_empty((config.horizon, *x.shape)) for name, x in fields.items()}
        self.env_step: Optional[Callable[[], None]] = None
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(obs_a.device), torch.cuda.graph(self.graph):
            self._policy()
            self.index.add_(1)

    def _policy(self, obs_rows: bool = False) -> torch.Tensor:
        """Sample the action at the fixed observations; write it, its log density, mean, std and value (and the obs)."""
        mean, std = self.actor.dist(self.obs_a, self.config.std_range)
        val = self.critic(self.obs_c).squeeze(-1)
        z = torch.randn_like(mean)
        act = mean + std * z
        fields = {"mean": mean, "std": std.expand_as(mean), "val": val, "act": act, "logp": _log_density(z, std)}
        for name, value in (fields | {"obs_a": self.obs_a, "obs_c": self.obs_c} if obs_rows else fields).items():
            self.rows[name].index_copy_(0, self.index, value.unsqueeze(0))
        return act

    def capture_env(self, env: Env):
        """Also capture `env`'s step (`Env.rollout_graph`): `env_step()` runs a whole rollout step into the rows."""
        H, rows = self.config.horizon, self.rows
        for name, x, dtype in (("obs_a", self.obs_a, None), ("obs_c", self.obs_c, None), ("rew", rows["val"][0], None),
                               ("done", rows["val"][0], torch.bool), ("timeout", rows["val"][0], torch.bool)):  # fmt: skip
            rows[name] = x.new_empty((H, *x.shape), dtype=dtype or x.dtype)

        def policy() -> torch.Tensor:
            act = self._policy(obs_rows=True)
            return act.tanh() if self.actor.squash else act

        def record(obs: dict, reward: torch.Tensor, done: torch.Tensor, timeout: torch.Tensor):
            for name, value in (("rew", reward), ("done", done), ("timeout", timeout)):
                rows[name].index_copy_(0, self.index, value.unsqueeze(0).to(rows[name].dtype))
            self.obs_a.copy_(obs["policy"])
            self.obs_c.copy_(obs["critic"])
            self.index.add_(1)

        self.env_step = env.rollout_graph(policy, record)

    def matches(self, actor: Model, critic: Model, config: PPOConfig, obs_a: torch.Tensor, obs_c: torch.Tensor) -> bool:
        return (
            self.actor is actor
            and self.critic is critic
            and self.config is config
            and all(
                a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                for a, b in ((self.obs_a, obs_a), (self.obs_c, obs_c))
            )
        )

    def step(self, index: int, obs_a: torch.Tensor, obs_c: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        self.obs_a.copy_(obs_a)
        self.obs_c.copy_(obs_c)
        self.graph.replay()
        return tuple(self.rows[name][index] for name in ("mean", "std", "val", "act", "logp"))


def _policy_terms(
    mean: torch.Tensor,
    std: torch.Tensor,
    batch: dict,
    lr: torch.Tensor,
    config: PPOConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Tanh-squashed actions use their pre-tanh samples: the squash's Jacobian cancels in the ratio and the KL.
    std0 = batch["std"]
    logp = _log_density((batch["act"] - mean) / std, std)
    ratio, adv = (logp - batch["logp"]).exp(), batch["adv"]
    surrogate = torch.max(-adv * ratio, -adv * ratio.clamp(0.8, 1.2)).mean()  # the ratio clipped at 1 +- 0.2
    entropy = (0.5 + 0.5 * math.log(2 * math.pi) + std.log()).sum(-1).mean()
    if config.squash_entropy:  # at the rollout's sample, moved with the new mean and std: log(1 - tanh(x) ** 2)
        x = mean + std * (batch["act"] - batch["mean"]) / std0
        entropy = entropy + (2 * (math.log(2) - x - F.softplus(-2 * x))).sum(-1).mean()
    kl = ((std / std0).log() + (std0**2 + (batch["mean"] - mean) ** 2) / (2 * std**2) - 0.5).sum(-1).mean()
    down, up = kl > 2 * config.kl, (kl < config.kl / 2) & (kl > 0)
    lower = (lr / 1.5).clamp(min=config.lr_range[0])
    upper = (lr * 1.5).clamp(max=config.lr_range[1])
    lr.copy_(torch.where(down, lower, torch.where(up, upper, lr)))
    return surrogate, entropy


def _value_loss(value: torch.Tensor, batch: dict) -> torch.Tensor:
    clipped = batch["val"] + (value - batch["val"]).clamp(-0.2, 0.2)  # the value's change clipped at 0.2
    return torch.max((value - batch["ret"]) ** 2, (clipped - batch["ret"]) ** 2).mean()


@torch.compile
def _actor_terms(actor: Model, batch: dict, lr: torch.Tensor, config: PPOConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    mean, std = actor.dist(batch["obs_a"], config.std_range)
    return _policy_terms(mean, std, batch, lr, config)


@torch.compile
def _critic_loss(critic: Model, batch: dict, config: PPOConfig) -> torch.Tensor:
    return _value_loss(critic(batch["obs_c"]).squeeze(-1), batch)


@torch.compile
def _loss(
    actor: nn.Module,
    critic: nn.Module,
    batch: dict,
    lr: torch.Tensor,
    config: PPOConfig,
    extra_loss: Optional[Callable[[torch.Tensor, dict], torch.Tensor]] = None,
) -> torch.Tensor:
    """The PPO loss (clipped surrogate, clipped value loss, entropy bonus, `extra_loss`); adapts `lr` from the KL."""
    mean, std = actor.dist(batch["obs_a"], config.std_range)  # pyright: ignore[reportCallIssue]
    value = critic(batch["obs_c"]).squeeze(-1)
    surrogate, entropy = _policy_terms(mean, std, batch, lr, config)
    loss = surrogate + config.value_coef * _value_loss(value, batch) - config.entropy * entropy
    return loss if extra_loss is None else loss + extra_loss(mean, batch)


def _update(
    actor: nn.Module,
    critic: nn.Module,
    opt: Optimizer,
    params: List[List[nn.Parameter]],
    batch: dict,
    last: torch.Tensor,
    config: PPOConfig,
    extra_loss: Optional[Callable[[torch.Tensor, dict], torch.Tensor]] = None,
    critic_stream: Optional[torch.cuda.Stream] = None,
):
    """GAE, PPO epochs at a KL-adaptive learning rate and the normalizers' update; `params`: per network."""
    vals, done, adv, carry = batch["val"], batch["done"].float(), torch.zeros_like(batch["val"]), 0.0
    gamma, lam = config.gamma, 0.95  # lam: GAE's lambda
    for t in reversed(range(len(vals))):
        nxt = last if t == len(vals) - 1 else vals[t + 1]
        carry = batch["rew"][t] + (1 - done[t]) * gamma * nxt - vals[t] + (1 - done[t]) * gamma * lam * carry
        adv[t] = carry
    batch["ret"] = adv + vals
    batch["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    flat = {k: v.flatten(0, 1) for k, v in batch.items()}
    lr, size = opt.param_groups[0]["lr"], len(flat["val"]) // config.minibatches  # lr is a GPU tensor
    normalizers = []
    if config.normalize:  # a normalizer the two share once, with the actor's observations
        normalizers = [(actor.obs_normalizer, flat["obs_a"])]
        if critic.obs_normalizer is not actor.obs_normalizer:
            normalizers.append((critic.obs_normalizer, flat["obs_c"]))
    for norm, x in normalizers[1:] if config.normalize_rollout else []:  # the actor's took each step already
        norm.update(x)  # pyright: ignore[reportCallIssue]
    for epoch in range(config.epochs):
        if epoch == 0 or config.reshuffle:
            perm = torch.randperm(size * config.minibatches, device=last.device)
        for i in range(config.minibatches):
            idx = perm[i * size : (i + 1) * size]
            minibatch = {k: v[idx] for k, v in flat.items()}
            if critic_stream is None or type(actor) is not Model or type(critic) is not Model:
                loss = _loss(actor, critic, minibatch, lr, config, extra_loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                for group in [params[0] + params[1]] if config.grad_clip == "joint" else params:
                    nn.utils.clip_grad_norm_(group, 1.0)
            else:
                opt.zero_grad(set_to_none=True)
                main_stream = torch.cuda.current_stream(last.device)
                critic_stream.wait_stream(main_stream)
                with torch.cuda.stream(critic_stream):
                    (config.value_coef * _critic_loss(critic, minibatch, config)).backward()
                    nn.utils.clip_grad_norm_(params[1], 1.0)
                surrogate, entropy = _actor_terms(actor, minibatch, lr, config)
                (surrogate - config.entropy * entropy).backward()
                nn.utils.clip_grad_norm_(params[0], 1.0)
                main_stream.wait_stream(critic_stream)
            opt.step()
    for norm, x in [] if config.normalize_rollout else normalizers:
        norm.update(x)  # pyright: ignore[reportCallIssue]


class ActorPolicy(Policy):
    """An actor network as a `Policy`: its action for `obs["policy"]`, a chunk of one step."""

    def __init__(self, actor: nn.Module):
        self.actor = actor

    @torch.no_grad()
    def get_action(self, obs: Dict[str, Any]) -> torch.Tensor:
        return self.actor(obs["policy"])[None]


class PPO:
    """An actor and critic sized by `env`'s `"policy"` and `"critic"` observation spaces and its actions; see `update`.

    Args:
        actor: Replaces the actor `Model`: a graph-safe module with `dist`, `forward` (the mean action) and `squash`.
        critic: Likewise replaces the critic `Model`; with `config.normalize`, both need `obs_normalizer`, maybe shared.
        extra_loss: `extra_loss(mean, minibatch)` adds to the loss, `mean` the actor's; observations' `"label"` join it.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
        >>> o, f = torch.zeros(64, 3, device="cuda"), torch.zeros(64, dtype=torch.bool, device="cuda")
        >>> class Bandit(Env):  # actions near 0 pay
        ...     num_envs, device, dt, action_names = 64, "cuda", 0.02, ("a", "b")
        ...
        ...     def reset_worlds(self, mask):
        ...         pass
        ...
        ...     def get_observation(self):
        ...         return dict(policy=o, critic=o)
        ...
        ...     def send_action(self, a):
        ...         return dict(reward=-(a**2).sum(1), terminated=f, truncated=f, rewards=dict(a2=(a**2).mean()))
        >>> env = Bandit()
        >>> learner = PPO(env)
        >>> for _ in range(10):
        ...     learner.update(env)
        >>> tuple(learner.actor(o).shape)
        (64, 2)
    """

    def __init__(
        self,
        env: Env,
        config: PPOConfig = PPOConfig(),
        actor: Optional[nn.Module] = None,
        critic: Optional[nn.Module] = None,
        extra_loss: Optional[Callable[[torch.Tensor, Dict[str, torch.Tensor]], torch.Tensor]] = None,
    ):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # faster matmuls
        spaces, device = env.single_observation_space, env.device
        obs_dims = (gym.spaces.flatdim(spaces["policy"]), gym.spaces.flatdim(spaces["critic"]))
        actions = env.single_action_space.shape[-1]
        cuda = torch.device(device).type == "cuda"
        self.config, self.env, self.it = config, None, 0
        self._batch: Dict[str, torch.Tensor] = {}  # also when a caller sets `env` and `obs` itself (staggered starts)
        self._inference = None
        self.graph = torch.cuda.CUDAGraph() if cuda else None
        self._capture_rollout = cuda and actor is None and critic is None
        self._critic_stream = (
            cast(torch.cuda.Stream, torch.cuda.Stream(device=device))
            if self._capture_rollout and extra_loss is None and config.grad_clip == "network"
            else None
        )
        self._inference: Optional[_RolloutInference] = None
        self._batch: Dict[str, torch.Tensor] = {}  # the rollout's buffers, made on first use
        self._capture_at, self._env_capture_at = 3, 1
        self.extra_loss = extra_loss
        state_std, normalize = config.std == "state", config.normalize
        if actor is None:
            actor = Model(obs_dims[0], actions, config.hidden, config.init_std, state_std, normalize)
        if critic is None:
            critic = Model(obs_dims[1], 1, config.hidden, normalize=normalize)
        self.actor, self.critic = actor.to(device), critic.to(device)
        shared = {id(p) for p in self.actor.parameters()}  # the critic's own: a shared parameter is the actor's
        self.params = [list(self.actor.parameters()), [p for p in self.critic.parameters() if id(p) not in shared]]
        lr = torch.tensor(config.lr, device=device)  # a tensor rate lets fused Adam adapt it without a host sync
        groups = [{"params": self.params[0] + self.params[1]}]
        if config.critic_lr is not None:
            groups = [
                {"params": self.params[0]},
                {"params": self.params[1], "lr": torch.tensor(config.critic_lr, device=device)},
            ]
        self.opt = Adam(groups, lr=lr, fused=cuda, capturable=cuda)

    def update(self, env: Env):
        """Set `env`'s curriculum (if any) to this update's env step, roll out `horizon` steps from there, then update.

        Args:
            env: This update's env; one other than the last is reset first. The caller owns the loop.
        """
        actor, critic, config = self.actor, self.critic, self.config
        if env is not self.env:  # a new env: start its episodes
            self.env, self.obs = env, env.reset()[0]
            self._batch, self._inference = {}, None
        curriculum = env.curriculum
        if curriculum is not None:
            curriculum(self.it * config.horizon)
        obs_a, obs_c, steps = self.obs["policy"], self.obs["critic"], []
        with torch.no_grad():  # rollout
            inference = None
            if (
                self._capture_rollout
                and type(actor) is Model
                and type(critic) is Model
                and not config.normalize_rollout
                and obs_a.is_contiguous()
                and obs_c.is_contiguous()
                and not torch.cuda.is_current_stream_capturing()
            ):
                if self._inference is None or not self._inference.matches(actor, critic, config, obs_a, obs_c):
                    self._inference = _RolloutInference(actor, critic, config, obs_a, obs_c)
                    self._env_capture_at = self.it + 1  # after a rollout has warmed up the env's functions
                inference = self._inference
                if inference.env_step is None and self.it == self._env_capture_at and "label" not in self.obs:
                    inference.index.zero_()
                    inference.capture_env(env)
                inference.index.zero_()
            # every step resets its ended worlds before the env's capture, so that it compiles nothing
            reset_after = 0 if self.it + 1 == self._env_capture_at else env._rollout_reset_after()
            if inference is not None and inference.env_step is not None:  # the whole step as CUDA graphs
                inference.obs_a.copy_(obs_a)
                inference.obs_c.copy_(obs_c)
                for _ in range(config.horizon):
                    inference.env_step()
                self.obs, obs_c = {"policy": inference.obs_a, "critic": inference.obs_c}, inference.obs_c
                if self._batch is not inference.rows:
                    self._batch = inference.rows
                    if self.graph is not None and self.it > 0:
                        self.graph = torch.cuda.CUDAGraph()
                        self._capture_at = self.it + 3
            for t in range(0 if inference is not None and inference.env_step is not None else config.horizon):
                if config.normalize and config.normalize_rollout:
                    actor.obs_normalizer.update(obs_a)  # pyright: ignore[reportCallIssue]
                if inference is None:
                    (mean, std), val = actor.dist(obs_a, config.std_range), critic(obs_c).squeeze(-1)  # pyright: ignore[reportCallIssue]
                    z = torch.randn_like(mean)
                    act = mean + std * z
                    logp, std = _log_density(z, std), std.expand_as(mean)
                else:
                    mean, std, val, act, logp = inference.step(t, obs_a, obs_c)
                next_obs, reward, done, timeout = env._rollout_step(
                    act.tanh() if actor.squash else act, reset=t >= reset_after
                )
                steps.append(
                    {"obs_a": obs_a, "obs_c": obs_c, "act": act, "logp": logp, "mean": mean, "std": std, "val": val}
                )
                if "label" in self.obs:  # a target for `extra_loss`
                    steps[-1]["label"] = self.obs["label"]
                steps[-1].update(
                    rew=reward.to(torch.promote_types(reward.dtype, val.dtype)), done=done, timeout=timeout
                )
                self.obs = next_obs
                obs_a, obs_c = self.obs["policy"], self.obs["critic"]
            if steps:
                sample = steps[0]
                same_layout = self._batch.keys() == sample.keys() and all(
                    out.shape == (config.horizon, *sample[name].shape)
                    and out.dtype == sample[name].dtype
                    and out.device == sample[name].device
                    for name, out in self._batch.items()
                )
                if same_layout:
                    for name, out in self._batch.items():
                        torch.stack([step[name] for step in steps], out=out)
                else:
                    self._batch = {name: torch.stack([step[name] for step in steps]) for name in sample}
                    if self.graph is not None and self.it > 0:
                        self.graph = torch.cuda.CUDAGraph()
                        self._capture_at = self.it + 3
            batch, last = dict(self._batch), critic(obs_c).squeeze(-1)
            self.reward = batch["rew"].mean()
            batch["rew"].add_(config.gamma * batch["val"] * batch.pop("timeout"))  # bootstrap: V(s_t)
        # eager while torch.compile warms up, then the whole update is one CUDA graph over fixed inputs
        critic_stream = self._critic_stream if self.extra_loss is None and config.grad_clip == "network" else None
        if self.graph is not None and self.it == self._capture_at:
            self.static = (*batch.values(), last)
            with torch.cuda.graph(self.graph):
                _update(actor, critic, self.opt, self.params, batch, last, config, self.extra_loss, critic_stream)
        if self.graph is None or self.it < self._capture_at:
            _update(actor, critic, self.opt, self.params, batch, last, config, self.extra_loss, critic_stream)
        else:
            self.static[-1].copy_(last)
            self.graph.replay()
        self.it += 1

    def train(self, env: Env, minutes: float) -> ActorPolicy:
        """Update on `env` for `minutes` of wall time, then return the actor as a `Policy`.

        Example:
            >>> # xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
            >>> o, f = torch.zeros(64, 3, device="cuda"), torch.zeros(64, dtype=torch.bool, device="cuda")
            >>> class Bandit(Env):  # actions near 0 pay
            ...     num_envs, device, dt, action_names = 64, "cuda", 0.02, ("a", "b")
            ...
            ...     def reset_worlds(self, mask):
            ...         pass
            ...
            ...     def get_observation(self):
            ...         return dict(policy=o, critic=o)
            ...
            ...     def send_action(self, a):
            ...         return dict(reward=-(a**2).sum(1), terminated=f, truncated=f, rewards=dict(a2=(a**2).mean()))
            >>> env = Bandit()
            >>> policy = PPO(env).train(env, minutes=0.01)  # a few updates
            >>> tuple(policy.get_action({"policy": o}).shape)
            (1, 64, 2)
        """
        start = time.perf_counter()
        while time.perf_counter() - start < minutes * 60:
            self.update(env)
        return ActorPolicy(self.actor)


@torch.no_grad()
def evaluate(env: Env, policy: Policy, metrics: Mapping[str, Callable] = {}, steps: int = 1000) -> Dict[str, float]:
    """Score `policy` (each chunk's first action) over `steps` env steps from a reset with seed 0, at curriculum 0.

    Returns:
        Each reward's and `metrics()`'s mean per step (metrics read after resets), and terminations per world.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
        >>> o, f = torch.zeros(64, 3, device="cuda"), torch.zeros(64, dtype=torch.bool, device="cuda")
        >>> class Bandit(Env):  # actions near 0 pay
        ...     num_envs, device, dt, action_names = 64, "cuda", 0.02, ("a", "b")
        ...
        ...     def reset_worlds(self, mask):
        ...         pass
        ...
        ...     def get_observation(self):
        ...         return dict(policy=o, critic=o)
        ...
        ...     def send_action(self, a):
        ...         return dict(reward=-(a**2).sum(1), terminated=f, truncated=f, rewards=dict(a2=(a**2).mean()))
        >>> class Zero(Policy):
        ...     def get_action(self, obs):
        ...         return obs["policy"][None, :, :2]
        >>> env = Bandit()
        >>> evaluate(env, Zero(), dict(ones=lambda: o[:, 0] + 1), steps=10)
        {'a2': 0.0, 'ones': 1.0, 'terminations': 0.0}
    """
    curriculum = env.curriculum
    if curriculum is not None:
        curriculum(0)
    (obs, _), sums, ends, names = env.reset(seed=0), 0.0, 0.0, []
    for _ in range(steps):
        _, _, terminated, truncated, info = env.step(policy.get_action(obs)[0])
        ends = ends + terminated.float().mean()
        obs = env.reset(options={"reset_mask": terminated | truncated})[0]
        names = [*info["rewards"], *metrics]
        sums = sums + torch.stack([*info["rewards"].values(), *(f().mean() for f in metrics.values())])
    score = dict(zip(names, (sums / steps).tolist()), terminations=float(ends))
    return {k: round(v, 4) for k, v in score.items()}
