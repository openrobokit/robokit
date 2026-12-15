"""SuperMimic: a policy learned by backpropagating through a learned world model's imagined rollouts."""

import copy
import dataclasses
import glob
import json
import logging
import math
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import warp as wp

from robokit.assets import RUNS_DIR
from robokit.env import Component, Env, EnvConfig, Observation, Use
from robokit.sim import NeuralConfig, NeuralDynamics
from robokit.utils.torch_utils import RunningNorm
from robokit.xform.utils import matmul3, matvec3


BF16 = torch.bfloat16
logger = logging.getLogger("robokit")


@dataclasses.dataclass
class Config:
    """The run's settings; the rest of the recipe is fixed where it is used."""

    num_envs: int = 4096  # simulated worlds (split over the GPUs, as the batches)
    iterations: int = 3000
    buffer_steps: int = 1000  # replay buffer length in control steps
    utd: float = 0.4  # update-to-data ratio: 1 / utd collection steps per iteration on average
    horizon: int = 32  # imagined steps per policy update
    goal_frames: int = 10  # future reference frames in the policy's goal
    hist: int = 10  # observation history of the policy
    wm_batch: int = 2048  # world-model windows per update
    drift_w: float = 0.625  # the world model's semi-implicit drift
    pi_batch: int = 2048  # imagined rollouts per policy update
    lr: float = 4e-4
    gamma: float = 0.99
    log_every: int = 50
    ckpt_every: int = 100
    seed: int = 0
    eval_replicas: int = 4  # after training: the last checkpoint on every clip from its start, this many times; 0: none
    motion_dir: str = ""  # the clips' CSVs (30 fps); empty: the G1 LAFAN1 clips, downloaded once
    log_dir: str = str(RUNS_DIR / "supermimic")


# --- replay ------------------------------------------------------------------
class Replay:
    """`steps` x `worlds` transitions in a ring; `windows` samples consecutive steps of one world for multi-step losses.

    Args:
        steps: The ring's length per world.
        worlds: The parallel worlds, each its own stream of steps.
        fields: Each field's per-step shape and dtype, e.g. `{"s": ((dim,), torch.float32), "cut": ((), torch.bool)}`.
        device: The buffers' device.

    Example:
        >>> replay = Replay(4, 2, {"x": ((1,), torch.float32), "cut": ((), torch.bool)}, device="cpu")
        >>> for t in range(6):  # the first two steps fall out of the ring
        ...     replay.add({"x": torch.full((2, 1), float(t)), "cut": torch.tensor([t == 3, False])})
        >>> w = replay.windows(3, 3)
        >>> w["x"].shape, w["mask"].shape, int(replay.size)
        (torch.Size([3, 3, 1]), torch.Size([3, 3]), 4)
        >>> data = replay.ordered()  # world 0's steps, oldest first: a dataset to save, or to train on as a full ring
        >>> data["x"][:, 0, 0].tolist(), int(Replay.build(data).size)
        ([2.0, 3.0, 4.0, 5.0], 4)
    """

    def __init__(
        self,
        steps: int,
        worlds: int,
        fields: Dict[str, Tuple[Tuple[int, ...], torch.dtype]],
        device: str = "cuda",
    ):
        self.steps, self.worlds, self.device = steps, worlds, torch.device(device)
        self.buf = {k: torch.zeros((steps, worlds, *tuple(s)), dtype=t, device=device) for k, (s, t) in fields.items()}
        self.ptr = torch.zeros((), dtype=torch.long, device=device)  # the next row
        self.size = torch.zeros((), dtype=torch.long, device=device)  # the rows written, at most `steps`

    @torch.no_grad()
    def add(self, row: Dict[str, torch.Tensor]):
        """Write one step of every world, `row[k]` (worlds, ...) per field, without host syncs."""
        for k, x in self.buf.items():
            x.index_copy_(0, self.ptr.view(1), row[k][None].to(x.dtype))
        self.ptr.copy_((self.ptr + 1) % self.steps)
        self.size.copy_(torch.clamp(self.size + 1, max=self.steps))

    def windows(
        self,
        batch: int,
        length: int,
        keys: Optional[Sequence[str]] = None,
        cut: Optional[str] = "cut",
        ptr: Optional[torch.Tensor] = None,
        size: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """`batch` windows (batch, length, ...) of `keys` (None: all); `mask`: 0 from the step after a `cut` on.

        Args:
            batch: The windows.
            length: Consecutive steps per window, at most the rows written.
            keys: The fields to gather.
            cut: The bool field that ends an episode (its step is the episode's last); None: no `mask`.
            ptr: The ring's end to sample before (default: `self.ptr`), e.g. a snapshot while another stream adds.
            size: The rows before `ptr` to sample from (default: `self.size`).
        """
        ptr, size = self.ptr if ptr is None else ptr, self.size if size is None else size
        t0 = torch.minimum((torch.rand(batch, device=self.device) * (size - length + 1)).long(), size - length)
        env = torch.randint(0, self.worlds, (batch, 1), device=self.device)
        rows = (ptr - size + t0[:, None] + torch.arange(length, device=self.device)) % self.steps
        out = {k: self.buf[k][rows, env] for k in (self.buf if keys is None else keys)}
        if cut is not None:
            ended = self.buf[cut][rows, env][:, :-1].float()
            out["mask"] = torch.cumprod(F.pad(1 - ended, (1, 0), value=1.0), -1)
        return out

    def ordered(self) -> Dict[str, torch.Tensor]:
        """Every field's written rows, oldest first (size, worlds, ...): a recorded dataset to save or train on."""
        rows = (self.ptr - self.size + torch.arange(int(self.size), device=self.device)) % self.steps
        return {k: x[rows] for k, x in self.buf.items()}

    @staticmethod
    def build(data: Dict[str, torch.Tensor]) -> "Replay":
        """A full ring of a recorded dataset (`ordered()`'s fields, e.g. loaded from disk), on its device."""
        x = next(iter(data.values()))
        replay = Replay(
            x.shape[0], x.shape[1], {k: (tuple(v.shape[2:]), v.dtype) for k, v in data.items()}, str(x.device)
        )
        for k, v in data.items():
            replay.buf[k].copy_(v)
        replay.size.fill_(x.shape[0])
        return replay


# --- networks, normalizers, world model, optimizer --------------------------
def mlp_init(g: torch.Generator, sizes: List[int], layer_norm: bool = False) -> List[Dict[str, torch.Tensor]]:
    """torch.nn.Linear's default init, weights stored (in, out)."""
    layers = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        bound = 1.0 / math.sqrt(i)
        w = (torch.rand(i, o, generator=g) * 2 - 1) * bound
        layers.append({"w": w, "b": (torch.rand(o, generator=g) * 2 - 1) * bound})
        if layer_norm and len(layers) < len(sizes) - 1:
            layers[-1] |= {"g": torch.ones(o), "beta": torch.zeros(o)}
    return [{k: v.cuda() for k, v in L.items()} for L in layers]


def bf16_layers(layers: List[Dict[str, torch.Tensor]], detach: bool = False, dtype: torch.dtype = BF16) -> list:
    """(bf16 weight, bias[, LayerNorm gain, bias]) per layer: the operands of mlp (autograd flows through the cast)."""
    out = [(L["w"].to(dtype), L["b"], L.get("g"), L.get("beta")) for L in layers]
    return [tuple(None if x is None else x.detach() for x in L) for L in out] if detach else out


def mlp(layers: list, x: torch.Tensor, act: Callable) -> torch.Tensor:
    """bf16 matmul (bf16 output, as torch autocast) -> fp32 bias -> [LayerNorm] -> activation (not the last layer)."""
    for i, (w, b, g, beta) in enumerate(layers):
        x = torch.matmul(x.to(w.dtype), w).float() + b
        if i < len(layers) - 1:
            x = act(F.layer_norm(x, (x.shape[-1],), g, beta, 1e-5) if g is not None else x)
    return x


pi_encode = lambda enc, bufs, goal: torch.tanh(mlp(enc, bufs["goal_norm"](goal), F.elu))
critic_loss = lambda layers, X, Y, idx: ((mlp(layers, X[idx], F.elu)[..., 0] - Y[idx]) ** 2).mean()
leaves = lambda layers: [L[k] for L in layers for k in sorted(L)]
muon_mask = lambda layers: [k == "w" and 0 < i < len(layers) - 1 for i, L in enumerate(layers) for k in sorted(L)]


def pi_apply(pw: dict, bufs: dict, obs_hist: torch.Tensor, goal: torch.Tensor, ref: tuple) -> torch.Tensor:
    """a = dec(enc(g), o_{t-9..t}) + (q_ref(f+1) - q0) / alpha; ``pw`` = {"enc", "dec"} as bf16_layers."""
    off, q0, alpha = ref
    o = bufs["obs_norm"](obs_hist).reshape((*obs_hist.shape[:-2], -1))
    a = mlp(pw["dec"], torch.cat((pi_encode(pw["enc"], bufs, goal), o), -1), F.elu)
    return a + (goal[..., off : off + a.shape[-1]] - q0) / alpha


def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz in bf16 on the wide orientation, batched over a stack of same-shape matrices."""
    a, b, c = 3.4445, -4.775, 2.0315  # the quintic's coefficients
    tall = G.shape[-2] > G.shape[-1]
    X = G.to(BF16).transpose(-1, -2) if tall else G.to(BF16)
    X = X / torch.linalg.vector_norm(X.float(), dim=(-2, -1), keepdim=True).clamp_min(1e-7).to(BF16)
    for _ in range(steps):
        A = X @ X.transpose(-1, -2)
        X = (a * X.float() + ((b * A.float() + c * (A @ A).float()).to(BF16) @ X).float()).to(BF16)
    return X.transpose(-1, -2) if tall else X


class MuonAdam:
    """Muon (match_rms_adamw, Nesterov momentum 0.95) on the hidden weight matrices, Adam on the rest; ``ok`` gates."""

    def __init__(self, params: list, muon: List[bool], betas: tuple, eps: float = 1e-8, momentum: float = 0.95):
        self.params, self.muon, self.betas, self.eps, self.momentum = params, muon, betas, eps, momentum
        self.state = [tuple(torch.zeros_like(p) for _ in range(1 if m else 2)) for p, m in zip(params, muon)]
        self.t, self.groups = torch.zeros((), device=params[0].device), {}  # same-shape Muon matrices: one batch
        for i in [i for i, m in enumerate(muon) if m]:
            self.groups.setdefault(tuple(params[i].shape), []).append(i)

    @torch.no_grad()
    def step(self, grads: list, lr: torch.Tensor, ok: Optional[torch.Tensor] = None):
        (b1, b2), mom, t, new = self.betas, self.momentum, self.t + 1, list(self.state)  # (every entry replaced)
        for shape, idx in self.groups.items():
            bufs = [mom * self.state[i][0] + (1 - mom) * grads[i] for i in idx]
            upd = newton_schulz(torch.stack([grads[i] + mom * (b - grads[i]) for i, b in zip(idx, bufs)])).float()
            for k, i in enumerate(idx):
                new[i] = (self.params[i] - lr * 0.2 * max(shape) ** 0.5 * upd[k], bufs[k])
        for i, (p, g, m) in enumerate(zip(self.params, grads, self.muon)):
            if not m:
                mm, vv = b1 * self.state[i][0] + (1 - b1) * g, b2 * self.state[i][1] + (1 - b2) * g * g
                new[i] = (p - (lr / (1 - b1**t)) * mm / (torch.sqrt(vv) / torch.sqrt(1 - b2**t) + self.eps), mm, vv)
        for p, s, n in zip(self.params, self.state, new):
            for old, x in zip((p, *s), n):
                old.copy_(x if ok is None else torch.where(ok, x, old))
        self.t.copy_(t if ok is None else torch.where(ok, t, self.t))


def ema_update(avg: list, live: list, first: torch.Tensor, decay: float):
    for x, y in zip(avg, live):
        x.copy_(torch.where(first, y, x + (1 - decay) * (y - x)))


def clip_global(grads: list, max_norm: float) -> tuple:
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads]))
    return [g * torch.clamp(max_norm / (norm + 1e-6), max=1.0) for g in grads], norm


# --- the trainer ------------------------------------------------------------
def make_env(
    config: EnvConfig, n: int, cfg: Config, seed: int, task: Any = None, eval_mode: bool = False, **kw: Any
) -> Env:
    """`n` worlds of a task like `G1_LAFAN1`: a `Clips` as `"clips"`, its `task` (None: its own) from `motion_dir`."""
    stream, spec = torch.cuda.current_stream(), config.components["clips"]
    clips: Any = spec if isinstance(spec, Use) else Use(spec)  # the task's class (helpers import no task), params
    params = clips.params | {"gamma": cfg.gamma, "eval_mode": eval_mode, "seed": seed}
    params |= {"motion_dir": cfg.motion_dir, "task": task}  # one `task` (its clips) for every env of a run
    observations = {"policy": [Observation(clips.cls.proprio)]}  # (the learner adds the rest)
    components = {**config.components, "clips": Use(clips.cls, **params)}
    env = Env(dataclasses.replace(config, num_envs=n, observations=observations, components=components, **kw))
    torch.cuda.set_stream(stream)  # (the env runs torch on the sim's stream; the trainer orders its own)
    return env


class Trainer:
    """Every phase of the iteration, a method over persistent tensors (a CUDA graph); ``sync`` joins the lanes."""

    def __init__(self, cfg: Config, rank: int, world: int, groups: dict, config: EnvConfig):
        self.rank, self.world, self.groups, up = rank, world, groups, lambda n: -(-n // world)
        share = {k: up(getattr(cfg, k)) for k in ("num_envs", "pi_batch", "wm_batch")}  # this GPU's worlds and batches
        self.cfg = c = dataclasses.replace(cfg, **share)
        self.device = dev = torch.device("cuda")
        torch.manual_seed(c.seed + 1000 * rank)
        # plain cudaMalloc for the simulators: Triton (torch.compile) cannot take pointers from Warp's memory pool
        wp.set_mempool_enabled(wp.get_device(), False)
        self.env = make_env(config, c.num_envs, c, seed=c.seed + 1000 * rank)
        self.clips: Any = self.env.component(Component, "clips")  # the task's `Clips`
        self.task = t = self.clips.task
        J, xi_dim, sdim, N, P = t.J, 1 + t.J + 3, t.layout.dim, c.num_envs, 0
        self.clips.gate = torch.ones((), dtype=torch.bool, device=dev)  # any reset on any GPU (`reduce_bins`)
        self.goal_dim, self.obs_dim = c.goal_frames * (15 + 2 * J), 3 * J + 12
        self.critic_in, self.ref = (
            sdim + t.critic_extra + self.goal_dim,
            (t.K.goal_q_offset, t.default_q, self.clips.alpha),
        )
        self.mir_perm = torch.tensor(t.meta["mirror"], device=dev)  # each joint's mirror image, and its sign
        self.mir_sign = torch.tensor(t.meta["mirror_sign"], device=dev)
        self.mir_M, self.n_mirror = torch.tensor([1.0, -1.0, 1.0], device=dev), c.wm_batch // 2  # half mirrored
        torch._dynamo.config.recompile_limit, torch._dynamo.config.accumulated_recompile_limit = 64, 4096
        cc = lambda f: torch.compile(f, fullgraph=True, dynamic=False)
        self._wm_loss, self._imag_body, self._encode = cc(self.wm_loss), cc(self.imag_body), cc(pi_encode)
        self._critic_loss, self._critic_inputs = cc(critic_loss), cc(self.critic_inputs)
        self._clip, self._ema = cc(clip_global), cc(ema_update)
        for name in (
            "sample_windows",
            "sample_policy_batch",
            "collect_act",
            "collect_label",
            "probe_act",
            "probe_label",
        ):
            setattr(self, name, cc(getattr(self, name)))  # (the env's own calls stay eager in the CUDA graphs)
        self.tally = cc(self.clips.tally)
        # networks (one seeded CPU generator), optimizers
        g = torch.Generator().manual_seed(c.seed)
        enc = mlp_init(g, [self.goal_dim, 2048, 1024, 512, 256, 32])
        dec = mlp_init(g, [32 + self.obs_dim * c.hist, 2048, 1024, 512, 256, J])
        dec[-1]["w"].mul_(0.01), dec[-1]["b"].zero_()
        self.mm, self.ls = torch.float16, 2.0**12  # GEMMs in fp16 (twice bf16's rate on RTX 30 GeForce), losses scaled
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        wm_args = (t.layout, J, xi_dim, [1024] * 3, self.env.dt, c.drift_w)
        self.wm = NeuralDynamics(*wm_args, dtype=self.mm, generator=g).to(dev)
        self.critic, self.pi = mlp_init(g, [self.critic_in, 256, 128, 1]), {"enc": enc, "dec": dec}
        self.wm_c = copy.deepcopy(self.wm).requires_grad_(False)  # collection: the last sync's weights, own normalizers
        self.pi_leaves, wm_leaves = leaves(enc) + leaves(dec), list(self.wm.parameters())
        self.params = self.pi_leaves + wm_leaves + leaves(self.critic)
        self.init_params = [x.detach().clone() for x in self.params]
        for x in self.params:
            x.requires_grad_(True)
        self.opt_pi = MuonAdam(self.pi_leaves, muon_mask(enc) + muon_mask(dec), betas=(0.9, 0.95))
        hidden_w = {id(w) for w in self.wm.w[1:-1]}
        self.opt_wm = MuonAdam(wm_leaves, [id(x) in hidden_w for x in wm_leaves], betas=(0.9, 0.999))
        self.opt_v = MuonAdam(leaves(self.critic), [False] * len(leaves(self.critic)), betas=(0.9, 0.999))
        for o in (self.opt_pi, self.opt_wm, self.opt_v):
            o.step = cc(o.step)
        # the collection lane's policy copy, both lanes' normalizers; the policy's average (deployed), its lane copies
        cp = lambda Ls: [(L["w"].detach().to(self.mm), L["b"].detach().clone(), None, None) for L in Ls]
        self.pi_c = {k: cp(Ls) for k, Ls in self.pi.items()}
        nrm = lambda: {"obs_norm": RunningNorm(self.obs_dim).to(dev), "goal_norm": RunningNorm(self.goal_dim).to(dev)}
        self.pi_b_c, self.pi_b, self.avg_b, self.avg_b_c, self.p_snap_b = nrm(), nrm(), nrm(), nrm(), nrm()
        self.critic_b = {"norm": RunningNorm(self.critic_in).to(dev)}
        self.wm_norms = lambda m: (m.in_norm, m.out_norm, m.inc_norm)
        self.avg, self.avg_c, self.p_snap = ([x.detach().clone() for x in self.pi_leaves] for _ in range(3))
        # replay buffer (time, world) and collection state
        z = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=dev)
        T, L_, f32 = c.buffer_steps, torch.long, torch.float32
        fields = {"s": ((sdim,), f32), "s1": ((sdim,), f32), "a": ((J,), f32), "a_prev": ((J,), f32)}
        fields |= {"xi": ((xi_dim,), f32), "f": ((), L_), "ep_step": ((), L_), "cut": ((), torch.bool)}
        self.replay = Replay(T, N, fields)
        self.obs_hist, self.a_c, self.s_c, self.t_r = z(N, c.hist, self.obs_dim), z(N, J), z(N, sdim), z()
        self.t_done, self.t_term, self.bin_red = z(N, dt=torch.bool), z(N, dt=torch.bool), z(4 * t.num_bins + 1)
        self.ptr_l, self.size_l = z(dt=L_), z(dt=L_)  # the replay ring at the last sync
        self.decay_at_c, self.decay_at = torch.full((), -1.0, device=dev), torch.full((), -1.0, device=dev)
        self.counters = [z() for _ in range(9)]
        self.it_l, self.it_c, self.it_w, self.dec_done, self.dec_rs, self.sim_steps = self.counters[:6]
        self.nonfinite, self.avg_n, self.n_fail = self.counters[6:]
        # logs: (r, n_done, len, ret, term, n), (wm, wm8), (pi, v, ir, gn, surv)
        self.log_c, self.log_w, self.log_l = z(6), z(2), z(5)
        # probe sweeps: one eval-mode world per tile of every clip (the tiles split over the GPUs)
        cl = zip(t.clip_start.tolist(), t.clip_end.tolist())
        tiles = np.concatenate([np.arange(s, e - 1, 300) for s, e in cl])  # one probe per 300 frames
        self.ep_tile = torch.as_tensor(tiles[rank::world], device=dev)
        self.P = P = int(self.ep_tile.shape[0])
        nxt = (torch.arange(t.num_bins, device=dev) + 1).clamp_max(t.num_bins - 1)
        self.ep_next = torch.where(t.bin_clip[nxt] == t.bin_clip, nxt, torch.arange(t.num_bins, device=dev))
        self.wm_p = copy.deepcopy(self.wm).requires_grad_(False)  # the sweeps' world model, a snapshot per sweep
        ctx = lambda: self.pclips.xi_norm(self.pclips.xi)
        physics = NeuralConfig(self.wm_p, lambda: self.p_a, ctx)  # the sweeps step the world model
        self.penv = make_env(config, P, c, seed=c.seed + 1 + 1000 * rank, task=t, eval_mode=True, physics=physics)
        self.pclips: Any = self.penv.component(Component, "clips")
        self.p_hist, self.p_fail_f, self.ep_fail = z(P, c.hist, self.obs_dim), z(P, dt=L_), z(t.num_bins)
        self.p_stop, self.p_fcap, self.p_lead, self.p_fnow = z(P, dt=L_), z(P, dt=L_), z(dt=L_), z(P, dt=L_)
        self.p_a, self.p_alive, self.p_frames = z(P, J), z(P, dt=torch.bool), z(P, dt=L_)
        self.pclips.frames = self.p_frames  # a sweep's resets: these start frames
        wp.set_mempool_enabled(wp.get_device(), True)

    def allreduce(self, xs: list, lane: str, mean: bool = True) -> list:
        """xs summed (or averaged) over the GPUs in one collective on the lane's process group (gradients in bf16)."""
        if self.world == 1:
            return list(xs)
        flat = torch.cat([x.reshape(-1).to(BF16 if lane in ("l", "w") else torch.float32) for x in xs])
        dist.all_reduce(flat, group=self.groups[lane])
        flat, out, i = flat.float() / (self.world if mean else 1), [], 0
        for x in xs:
            out.append(flat[i : i + x.numel()].view(x.shape).to(x.dtype))
            i += x.numel()
        return out

    def gather(self, lane: str) -> Optional[Callable]:  # x -> every GPU's x stacked (world, ...); None on one GPU
        def g(x):
            out = torch.empty((self.world, *x.shape), device=x.device, dtype=x.dtype)
            dist.all_gather_into_tensor(out, x.contiguous(), group=self.groups[lane])
            return out

        return g if self.world > 1 else None

    @torch.no_grad()
    def init_state(self):
        """Everything back to its initial value: before graph capture and again after it (capture runs the phases)."""
        for x, x0 in zip(self.params, self.init_params):
            x.copy_(x0)
        for x in [x for o in (self.opt_pi, self.opt_wm, self.opt_v) for s in [*o.state, (o.t,)] for x in s]:
            x.zero_()
        norms = [m for d in (self.pi_b_c, self.pi_b, self.critic_b, self.avg_b) for m in d.values()]
        for m in [*norms, *self.wm_norms(self.wm), *self.wm_norms(self.wm_c)]:
            m.mean.zero_(), m.var.fill_(1.0), m.count.zero_()
        for x, y in zip(self.avg, self.pi_leaves):
            x.copy_(y)
        self.sync()
        rp = self.replay
        for x in [*rp.buf.values(), rp.ptr, rp.size, self.ptr_l, self.size_l, self.obs_hist, *self.counters]:
            x.zero_()
        self.log_c.zero_(), self.log_w.zero_(), self.log_l.zero_(), self.p_fail_f.fill_(-1), self.ep_fail.zero_()
        self.decay_at_c.fill_(-1.0), self.decay_at.fill_(-1.0), self.clips.gate.fill_(True)
        for env, clips in ((self.env, self.clips), (self.penv, self.pclips)):  # every world reset onto the reference
            frames, clips.frames = clips.frames, None  # (the probes too: sampled frames)
            clips.init_state()
            env.reset_worlds(torch.ones(env.num_envs, dtype=torch.bool, device=self.device))
            clips.frames = frames

    @torch.no_grad()
    def sync(self):
        """The policy to collection; normalizers (every GPU's), replay fill, LR-decay trigger to the learner lanes."""
        k = 0
        for name in ("enc", "dec"):
            for wc, bc, _, _ in self.pi_c[name]:
                wc.copy_(self.pi_leaves[k + 1]), bc.copy_(self.pi_leaves[k])  # leaves per layer, sorted: b, w
                k += 2
        g = self.gather("c")
        pairs = [(self.pi_b[n], self.pi_b_c[n]) for n in self.pi_b] + list(
            zip(self.wm_norms(self.wm), self.wm_norms(self.wm_c))
        )
        for dst, src in pairs:
            if g is not None:
                mv = g(torch.stack((src.mean, src.var)))
                m = mv[:, 0].mean(0)
                src.var.copy_(mv[:, 1].mean(0) + ((mv[:, 0] - m) ** 2).mean(0)), src.mean.copy_(m)
            for x, y in zip(dst.buffers(), src.buffers()):
                x.copy_(y)
        self.ptr_l.copy_(self.replay.ptr), self.size_l.copy_(self.replay.size), self.decay_at.copy_(self.decay_at_c)
        for x, y in zip(list(self.wm_c.parameters()) + self.avg_c, list(self.wm.parameters()) + self.avg):
            x.copy_(y)
        for n in self.avg_b:
            for x, y in zip(self.avg_b_c[n].buffers(), self.avg_b[n].buffers()):
                x.copy_(y)
        self.it_c.add_(1)

    # --- collection lane ---
    @torch.no_grad()
    def collect_act(self):
        """Observation, goal, normalizer updates and the noisy action of every world; the state before the step."""
        c, env, clips, oh = self.cfg, self.env, self.clips, self.obs_hist
        o = self.task.add_noise(clips.proprio(env))
        oh.copy_(torch.where((env.steps == 0)[:, None, None], o[:, None], torch.cat((oh[:, 1:], o[:, None]), 1)))
        g = self.task.goal(clips.f, c.goal_frames)
        self.pi_b_c["obs_norm"].update(o), self.pi_b_c["goal_norm"].update(g)
        a = pi_apply(self.pi_c, self.pi_b_c, oh, g, self.ref)
        self.a_c.copy_((a + 0.1 * torch.randn_like(a)).clamp(-20, 20))
        self.s_c.copy_(self.task.layout.flatten(clips.state()))

    @torch.no_grad()
    def collect_pre(self):
        """The noisy action of every world (`collect_act`) to the env: the simulator's PD targets."""
        self.collect_act()
        self.env.act(self.a_c)

    @torch.no_grad()
    def collect_label(self):
        """Label the transitions, write them to the replay buffer, update the world-model normalizers."""
        env, clips, L = self.env, self.clips, self.task.layout
        out = {"s": self.s_c, "a": env.action, "a_prev": env.last_action, "f": clips.f_step, "xi": clips.xi}
        out |= {"s1": L.flatten(clips.state()), "ep_step": env.steps - 1, "cut": clips.done}
        self.replay.add(out)
        self.wm_c.update_norms(L.unflatten(out["s"]), L.unflatten(out["s1"]), out["a"], clips.xi_norm(out["xi"]))
        self.t_done.copy_(clips.done), self.t_r.copy_(clips.r.mean()), self.bin_red.copy_(clips.bin_sums())

    def collect_post(self):
        """Score the step (the env), then label it (`collect_label`)."""
        self.env.score()
        self.collect_label()

    def reduce_bins(self):
        if self.world > 1:  # every GPU's ended episodes: one population of worlds
            self.bin_red.copy_(self.allreduce([self.bin_red], "c", mean=False)[0])

    @torch.no_grad()
    def collect_tail(self):
        """The reset bins' statistics and the resets of the ended episodes."""
        st = self.tally(self.bin_red)
        self.env.reset_worlds(self.t_done)
        self.log_c.add_(torch.cat(((self.t_r / 0.1)[None], st, torch.ones(1, device=st.device))))
        self.dec_done.add_(st[0]), self.dec_rs.add_(st[2]), self.sim_steps.add_(self.env.num_envs)

    @torch.no_grad()
    def decay_end(self):
        """End of a log interval: decay the LR once the mean normalized episode return reaches 0.75 (or at 1400)."""
        it1 = self.it_c + 1
        n_done, rs = self.allreduce([self.dec_done, self.dec_rs], "c", mean=False)
        hit = ((n_done > 0) & (rs / n_done.clamp_min(1.0) >= 0.75)) | (it1 >= 1400)
        self.decay_at_c.copy_(torch.where((self.decay_at_c < 0) & hit, it1, self.decay_at_c))
        self.dec_done.zero_(), self.dec_rs.zero_()

    # --- probe sweeps (host-scheduled) ---
    @torch.no_grad()
    def probe_burst(self):
        """Start a sweep: snapshot the averaged policy, reset each probe p_lead reference frames before its tile."""
        t, pc = self.task, self.pclips
        cid = t.clip_id[self.ep_tile]
        self.p_stop.copy_(torch.minimum(self.ep_tile + 300, t.clip_end[cid]))
        self.p_fcap.copy_(torch.minimum(self.p_stop, t.clip_end[cid] - 1)), pc.done_eval.zero_(), pc.failed_eval.zero_()
        self.p_frames.copy_(torch.maximum(self.ep_tile - self.p_lead, t.clip_start[cid]))
        self.penv.reset_worlds(torch.ones(self.P, dtype=torch.bool, device=cid.device))
        self.p_hist.copy_(pc.proprio(self.penv)[:, None].expand_as(self.p_hist)), self.p_fail_f.fill_(-1)
        for x, y in zip(self.p_snap, self.avg_c):
            x.copy_(y)
        for x, y in zip([*self.wm_p.parameters(), *self.wm_p.buffers()], [*self.wm_c.parameters(), *self.wm.buffers()]):
            x.copy_(y)
        for n in self.p_snap_b:
            for x, y in zip(self.p_snap_b[n].buffers(), self.avg_b_c[n].buffers()):
                x.copy_(y)

    @torch.no_grad()
    def probe_act(self):
        pc, n, ps = self.pclips, len(self.pi["enc"]), self.p_snap
        self.p_hist.copy_(torch.cat((self.p_hist[:, 1:], pc.proprio(self.penv)[:, None]), 1))
        L = [(ps[2 * i + 1].to(self.mm), ps[2 * i], None, None) for i in range(len(ps) // 2)]
        g = self.task.goal(pc.f, self.cfg.goal_frames)
        self.p_a.copy_(pi_apply({"enc": L[:n], "dec": L[n:]}, self.p_snap_b, self.p_hist, g, self.ref))
        self.p_alive.copy_(~pc.done_eval), self.p_fnow.copy_(pc.f)

    def probe_pre(self):
        self.probe_act()
        self.penv.act(self.p_a)

    @torch.no_grad()
    def probe_label(self):
        pc = self.pclips
        failed = self.p_alive & (pc.term | ~torch.isfinite(self.p_a).all(-1))
        self.p_fail_f.copy_(torch.where(failed, self.p_fnow, self.p_fail_f))
        pc.done_eval.logical_or_(pc.f >= self.p_stop), pc.f.copy_(torch.minimum(pc.f, self.p_fcap))

    def probe_post(self):
        self.penv.score()
        self.probe_label()

    @torch.no_grad()
    def probe_finish(self):
        """A finished sweep's first failures -> decayed per-bin counts, spread over 10 bins before -> 15 % of resets."""
        t, clips, ff = self.task, self.clips, self.p_fail_f
        new = torch.zeros_like(self.ep_fail).index_add_(0, t.frame_bin[ff.clamp_min(0)], (ff >= 0).float())
        new = self.allreduce([new], "c", mean=False)[0]
        ep_fail = self.ep_fail * 0.7 + new
        w, q, ar = ep_fail, ep_fail, torch.arange(t.num_bins, device=ff.device)
        for _ in range(10):
            w = w[self.ep_next] * (self.ep_next != ar).float()
            q = q + w
        has = ep_fail.sum() > 0
        clips.focus_q.copy_(torch.where(has, q / q.sum().clamp_min(1e-12), clips.focus_q))
        clips.focus_share.copy_(torch.where(has, 0.15, clips.focus_share))
        self.ep_fail.copy_(ep_fail), self.n_fail.copy_(new.sum())

    # --- learner lanes ---
    def sample_windows(self):
        """World-model windows of the last sync's replay (less rows a collection may write), a share mirrored."""
        c, n, M, J, L = self.cfg, self.n_mirror, self.mir_M, self.task.J, self.task.layout
        size = torch.clamp(self.size_l, max=c.buffer_steps - 3)
        keys = ("s", "s1", "a", "a_prev", "xi", "cut")
        w = self.replay.windows(c.wm_batch, 8, keys, ptr=self.ptr_l, size=size)
        mj = lambda x: x[..., self.mir_perm] * self.mir_sign
        for key in ("s", "s1"):
            p, R, v, wv, q, qd = L.unflatten(w[key][:n])
            mirrored = L.flatten((p * M, R * M[:, None] * M[None, :], v * M, -(wv * M), mj(q), mj(qd)))
            w[key] = torch.cat((mirrored, w[key][n:]))
        xi = w["xi"][:n]
        xi = torch.cat((xi[..., :1], mj(xi[..., 1 : 1 + J]), xi[..., 1 + J : 3 + J] * M[:2], xi[..., 3 + J :]), -1)
        w["xi"] = torch.cat((xi, w["xi"][n:]))
        for key in ("a", "a_prev"):
            w[key] = torch.cat((mj(w[key][:n]), w[key][n:]))
        return w

    def wm_loss(self, w: dict) -> tuple:
        """The world model's open-loop loss on windows ``w``."""
        L, xi_n = self.task.layout, self.clips.xi_norm(w["xi"])
        return self.wm.window_loss(L.unflatten(w["s"][:, 0]), w["a"], xi_n, L.unflatten(w["s1"]), w["mask"])

    def learn_wm(self):
        """The iteration's 5 world-model updates on 8-step windows."""
        with torch.no_grad():
            lr = self.lrs(self.it_w)[0]
        for _ in range(5):
            w = self.sample_windows()
            loss, e_last = self._wm_loss(w)
            self.update(self.opt_wm, loss, list(self.wm.parameters()), "w", lr)
        with torch.no_grad():
            m = w["mask"][:, -1]
            self.log_w[0].add_(loss / 8), self.log_w[1].add_((e_last * m).sum() / m.sum().clamp_min(1))
            self.it_w.add_(1)

    def sample_policy_batch(self):
        """Imagination starts whose horizon stays in their clip, and their noisy observation histories from replay."""
        c, buf, t, T = self.cfg, self.replay.buf, self.task, self.cfg.buffer_steps
        size = torch.clamp(self.size_l, max=T - 3)
        age = torch.minimum((torch.rand(2 * c.pi_batch, device=self.device) * size).long(), size - 1)
        env = torch.randint(0, c.num_envs, (2 * c.pi_batch,), device=self.device)
        f = buf["f"][(self.ptr_l - size + age) % T, env]
        idx = torch.argsort((f + c.horizon > t.clip_end[t.clip_id[f]]).int(), stable=True)[: c.pi_batch]
        age, env = age[idx], env[idx]
        row, back = (self.ptr_l - size + age) % T, torch.arange(c.hist - 1, -1, -1, device=self.device)
        back = torch.minimum(torch.minimum(back[None, :], buf["ep_step"][row, env][:, None]), age[:, None])
        hrows = (self.ptr_l - size + age[:, None] - back) % T
        start = {k: buf[k][row, env] for k in ("s", "a_prev", "xi", "f")}
        h = {k: buf[k][hrows, env[:, None]] for k in ("s", "a_prev", "xi", "f")}
        return start, t.add_noise(t.obs(t.layout.unflatten(h["s"]), h["a_prev"], h["xi"], h["f"]))

    def imag_body(self, dec, wml, on, S0, hn, a_prev, Z, GR, RR, NZ, xi_n, dq0, F1f, f_H, g_H, cl):
        """The imagined horizon (one compiled graph): steps, rewards, soft terminations, bootstrap -> each return."""
        c, t, S, S_all, A, Ap = self.cfg, self.task, S0, [], [], []
        for i in range(Z.shape[0]):
            a = mlp(dec, torch.cat((Z[i], hn), -1), F.elu) + GR[i]
            S1 = self.wm(S, a, xi_n, wml)
            _p, R, _v, w, q, qd = S1
            rel = matmul3(R.mT, RR[i])[..., :, :2].reshape(a.shape[0], 6)
            o1 = torch.cat((q - t.default_q - dq0, qd, matvec3(R.mT, w), -R[..., 2, :], a, rel), -1)
            hn = torch.cat((hn[:, o1.shape[-1] :], on(o1 + NZ[i])), -1)
            S_all.append(S1), A.append(a), Ap.append(a_prev)
            S, a_prev = S1, a
        H, B = c.horizon, S[0].shape[0]
        Sf = tuple(torch.cat([s[i] for s in S_all]) for i in range(6))
        fk = t.fk(*Sf)
        r, anch = t.reward(Sf, F1f, torch.cat(A), torch.cat(Ap), w_contact=0.25, fk=fk)
        r, d = r.reshape(H, B), t.termination(Sf, F1f, soft=True).reshape(H, B)
        feat_H = t.critic_features(S, f_H, xi_n, bp=fk[0][-B:], anch=tuple(x[-B:] for x in anch))
        v_boot = mlp(cl, self.critic_b["norm"](torch.cat((feat_H, g_H), -1)), F.elu)[..., 0]
        alive, x = [], 1.0  # cumprod over the horizon (torch's cumprod backward checks for zeros on the host)
        for i in range(H):
            x = x * (1 - d[i])
            alive.append(x)
        alive = torch.stack(alive)
        c_t = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), 0)
        disc = c.gamma ** torch.arange(H, device=self.device, dtype=torch.float32)[:, None]
        return (disc * c_t * r).sum(0) + c.gamma**H * alive[-1] * v_boot, Sf, fk, anch, r, d, c_t, alive[-1]

    def critic_inputs(self, S0, Sf, bp, anch, F_all, G_all, xi_n):
        """The critic inputs of the H+1 states (start and imagined), from the imagination's kinematics."""
        H, B = F_all.shape[0] - 1, F_all.shape[1]
        hb = lambda x: x.reshape((H, B, *x.shape[1:]))
        feat0 = self.task.critic_features(S0, F_all[0], xi_n)
        xi_hb, anch_hb = xi_n[None].expand(H, B, -1), tuple(hb(x) for x in anch)
        Sf_hb, bp_hb = tuple(hb(x) for x in Sf), bp.reshape(H, B, -1, 3)
        feat = self.task.critic_features(Sf_hb, F_all[1:], xi_hb, bp=bp_hb, anch=anch_hb)
        return torch.cat((torch.cat((feat0[None], feat), 0), G_all), -1)

    def learn_pi(self):
        """The BPTT policy update (MuonAdam, the policy's EMA), then the critic on GAE(lambda) imagined targets."""
        c, t, H, J = self.cfg, self.task, self.cfg.horizon, self.task.J
        with torch.no_grad():
            lr, pi_lr = self.lrs(self.it_l)
            start, o_hist0 = self.sample_policy_batch()
            NZ = (2 * torch.rand((H, *o_hist0.shape[:1], *o_hist0.shape[2:]), device=self.device) - 1) * t.obs_noise
            S0, xi, f0 = t.layout.unflatten(start["s"]), start["xi"], start["f"]
            xi_n, B, off, q0, alpha = self.clips.xi_norm(xi), f0.shape[0], *self.ref
            F_all = f0[None] + torch.arange(H + 1, device=self.device)[:, None]
            G_all = t.goal(F_all, c.goal_frames)
            GR, RR = (G_all[:H, :, off : off + J] - q0) / alpha, t.root_R[F_all[1:]]
            hn = self.pi_b["obs_norm"](o_hist0).reshape(B, -1)
            wml, cl = self.wm_c.layers(detach=True), bf16_layers(self.critic, True, self.mm)
        enc, dec = bf16_layers(self.pi["enc"], dtype=self.mm), bf16_layers(self.pi["dec"], dtype=self.mm)
        Z = self._encode(enc, self.pi_b, G_all[:H])
        args = (S0, hn, start["a_prev"], Z, GR, RR, NZ, xi_n, xi[..., 1 : 1 + J], F_all[1:].reshape(-1), F_all[H])
        out = self._imag_body(dec, wml, self.pi_b["obs_norm"], *args, G_all[H], cl)
        Jr, Sf, fk, anch, r, d, c_t, surv = out
        loss = -Jr.mean()
        grads = [g / self.ls for g in torch.autograd.grad(loss * self.ls, self.pi_leaves)]
        with torch.no_grad():
            grads, det = self.allreduce(grads, "l"), lambda xs: tuple(x.detach() for x in xs)
            X = self._critic_inputs(S0, det(Sf), fk[0].detach(), det(anch), F_all, G_all, xi_n)
            rews, dones = r.detach(), d.detach()
            grads, gn = self._clip(grads, 1.0)
            grads = [g.clamp(-0.1, 0.1) for g in grads]  # elementwise
            finite = torch.isfinite(gn)
            self.opt_pi.step([torch.where(finite, g, 0.0) for g in grads], pi_lr, ok=finite)
            norms = [(a, b) for n in self.avg_b for a, b in zip(self.avg_b[n].buffers(), self.pi_b[n].buffers())]
            avg, live = self.avg + [a for a, _ in norms], [x.detach() for x in self.pi_leaves] + [b for _, b in norms]
            self._ema(avg, live, self.avg_n == 0, 0.995), self.avg_n.add_(1), self.nonfinite.add_((~finite).float())
            # the critic
            self.critic_b["norm"].update(X, gather=self.gather("l"))
            Xn = self.critic_b["norm"](X).to(self.mm)  # cast once for all steps
            V, tg = mlp(bf16_layers(self.critic, True, self.mm), Xn, F.elu)[..., 0], [Xn[0, :, 0]] * H
            R = V[-1]
            for i in range(H - 1, -1, -1):
                R = rews[i] + c.gamma * (1 - dones[i]) * (0.05 * V[i + 1] + 0.95 * R)
                tg[i] = R
            Xf, Yf = Xn[:-1].reshape(-1, Xn.shape[-1]), torch.stack(tg).reshape(-1)
            mb = Yf.shape[0] // 4  # 5 epochs of 4 minibatches
            perms = torch.argsort(torch.rand(5, Yf.shape[0], device=self.device), dim=1)[:, : mb * 4].reshape(20, mb)
        for idx in perms:
            v_loss = self._critic_loss(bf16_layers(self.critic, dtype=self.mm), Xf, Yf, idx)
            self.update(self.opt_v, v_loss, leaves(self.critic), "l", lr)
        with torch.no_grad():
            ir = ((c_t.detach() * rews).sum(0) / H / 0.1).mean()
            self.log_l.add_(torch.stack((loss.detach(), v_loss.detach(), ir, gn, surv.detach().mean())))
            self.it_l.add_(1)

    def update(self, opt: MuonAdam, loss: torch.Tensor, params: list, lane: str, lr: torch.Tensor):
        """An optimizer step on loss (gradients averaged over the GPUs, clipped), skipped if one is not finite."""
        grads = self.allreduce([g / self.ls for g in torch.autograd.grad(loss * self.ls, params)], lane)
        with torch.no_grad():
            grads, gn = self._clip(grads, 1.0)
            opt.step([torch.where(torch.isfinite(gn), g, 0.0) for g in grads], lr, ok=torch.isfinite(gn))

    def lrs(self, it: torch.Tensor) -> tuple:
        """Cosine LR over 250k iterations; the policy's x4 until the decay trigger, then ramped down to x1 over 300."""
        c, da = self.cfg, self.decay_at
        lr = c.lr * (0.03 + 0.97 * 0.5 * (1 + torch.cos(math.pi * it / 250_000)))
        lr = torch.where(it >= 250_000, c.lr * 0.03, lr)
        ramp = 4.0 - 3.0 * torch.clamp((it - da) / 300, 0.0, 1.0)
        return lr, lr * torch.where((da >= 0) & (it >= da), ramp, torch.full_like(ramp, 4.0))


# --- training ---------------------------------------------------------------
def capture(fn: Callable, pool, stream: torch.cuda.Stream) -> torch.cuda.CUDAGraph:
    """Warm fn up on a side stream, then capture it as a CUDA graph (memory from ``pool``) to replay on ``stream``."""
    s = cast(torch.cuda.Stream, torch.cuda.Stream())
    s.wait_stream(stream)
    with torch.cuda.stream(s):
        fn()
    stream.wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool, stream=s):
        fn()
    torch.cuda.synchronize()
    return g


def train(cfg: Config, config: EnvConfig) -> None:
    """Train on `config` (`make_env`) on every GPU torchrun starts, checkpointing the policy's average to `cfg.log_dir`.

    >>> from robokit.tasks.locomotion.g1_lafan1 import G1_LAFAN1
    >>> train(Config(iterations=100, log_dir="runs/sm"), G1_LAFAN1)  # doctest: +SKIP
    """
    world, rank, groups = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0")), {}
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))  # torchrun: this process's GPU
    torch.cuda.set_device(dev)
    wp.set_device(f"cuda:{dev.index}")
    if world > 1:  # data parallel: a process group per lane, warmed up before any capture
        dist.init_process_group("nccl", device_id=dev)
        groups |= {k: dist.new_group() for k in ("c", "l", "w")}
        for g in groups.values():
            dist.all_reduce(torch.ones(1, device="cuda"), group=g)
    os.makedirs(cfg.log_dir, exist_ok=True)
    args, t_setup = dataclasses.asdict(cfg) | {"gpus": world, "impl": "robokit"}, time.time()
    wp.init()
    tr = Trainer(cfg, rank, world, groups, config)
    c, env, main_s, wstreams = tr.cfg, tr.env, cast(torch.cuda.Stream, torch.cuda.Stream()), {}
    torch.cuda.set_stream(main_s)
    # collection, policy, probe sweeps, world model; physics at high priority (its small kernels get freed SMs first)
    sC, sL, sP, sW = (cast(torch.cuda.Stream, torch.cuda.Stream(priority=-1 if k in "CP" else 0)) for k in "CLPW")
    logger.info(
        f"setup {time.time() - t_setup:.1f} s | {tr.task.num_frames} frames, {tr.task.num_bins} bins, {tr.P} probes"
    )

    def physics(e):
        s = torch.cuda.current_stream()
        if s.cuda_stream not in wstreams:
            wstreams[s.cuda_stream] = wp.stream_from_torch(s)
        with wp.ScopedStream(wstreams[s.cuda_stream]):
            e.sim.step()

    # capture (the training clock starts after it; init_state undoes what the warm-up runs changed)
    t_c, G = time.time(), {}
    tr.init_state()
    pool_c, pool_l, pool_p, pool_w = (torch.cuda.graph_pool_handle() for _ in range(4))
    with wp.ScopedStream(wp.stream_from_torch(main_s)):
        G["pre"] = capture(tr.collect_pre, pool_c, main_s)
        physics(env)
        G["post"] = capture(lambda: (tr.collect_post(), tr.reduce_bins(), tr.collect_tail()), pool_c, main_s)
        for _ in range(64):  # replay rows for the learner's warm-up
            G["pre"].replay(), physics(env), G["post"].replay()
        G["decay"], G["sync"] = capture(tr.decay_end, pool_c, main_s), capture(tr.sync, pool_c, main_s)
        G["learn_wm"], G["learn_pi"] = capture(tr.learn_wm, pool_w, main_s), capture(tr.learn_pi, pool_l, main_s)
        tr.p_lead.fill_(200)
        G["pburst"], G["ppre"] = capture(tr.probe_burst, pool_c, main_s), capture(tr.probe_pre, pool_p, main_s)
        physics(tr.penv)
        G["ppost"], G["pfinish"] = capture(tr.probe_post, pool_p, main_s), capture(tr.probe_finish, pool_c, main_s)
    torch.cuda.synchronize(), tr.init_state(), torch.cuda.synchronize()
    logger.info(
        f"graph capture {time.time() - t_c:.1f} s (not timed), {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
    )

    # background readback: log lines and checkpoints (rank 0), timed when the GPU reaches them
    q, enc_n, t_log = queue.Queue(), len(tr.pi["enc"]), [0.0, 0]

    def reader():
        while (item := q.get()) is not None:
            kind, it, ev, data = item
            ev.synchronize()
            now = time.time()
            if kind == "log":
                lc, (wm, wm8), (pi, v, ir, _gn, surv), n_fail = map(torch.Tensor.tolist, data)
                r, n_done, ep_len, ep_ret, term, n_coll = lc
                n, ips, n_done = it - t_log[1], (it - t_log[1]) / (now - t_log[0]), max(n_done, 1)
                t_log[:] = now, it
                logger.info(f"it {it} | {(now - t0) / 60:.2f} min | wm {wm / n:.4f} e8 {wm8 / n:.4f} | pi {pi / n:.3f} "
                      f"v {v / n:.4f} imag_r {ir / n:.3f} surv {surv / n:.3f} | sim_r {r / n_coll:.3f} "
                      f"ep_len {ep_len / n_done:.1f} ep_ret {ep_ret / n_done:.3f} term {term / n_done:.2f} | {ips:.2f} it/s | "
                      f"probe fails {n_fail:.0f}")  # fmt: skip
            else:
                avg, bufs, sim_steps = data
                name = lambda i: f"enc.{i}" if i < enc_n else f"dec.{i - enc_n}"
                flat = {f"{name(i // 2)}.{'bw'[i % 2]}": x.numpy() for i, x in enumerate(avg)}
                flat |= {f"{n_}.{k}": v.numpy() for n_, d in bufs.items() for k, v in d.items()}
                path = os.path.join(cfg.log_dir, f"ckpt_{it:06d}.npz")
                meta = {"iteration": it, "wall_time": now - t0, "sim_steps": float(sim_steps) * world, "args": args}
                np.savez(path + ".tmp.npz", **flat, meta=json.dumps(meta))
                os.replace(path + ".tmp.npz", path)

    (th := threading.Thread(target=reader, daemon=True)).start()
    pinned = lambda x: torch.empty(x.shape, dtype=x.dtype, pin_memory=True).copy_(x, non_blocking=True)

    def put(kind, it, data):  # to the reader once the policy lane has reached this point
        ev = cast(torch.cuda.Event, torch.cuda.Event())
        ev.record(sL)
        q.put((kind, it, ev, data))

    # training
    rng, acc, left, pending, wsC = np.random.default_rng(c.seed + 7), 0.0, 0, False, wp.stream_from_torch(sC)
    evL, evS, evB, evP, evW = (cast(torch.cuda.Event, torch.cuda.Event()) for _ in range(5))
    evL.record(sL), evB.record(sC), evP.record(sP), evW.record(sW)
    torch.cuda.synchronize()
    if world > 1:
        dist.barrier()
    t0 = t_log[0] = time.time()
    with torch.cuda.stream(sC), wp.ScopedStream(wsC):
        for _ in range(64):  # collection steps before the first update
            G["pre"].replay(), physics(env), G["post"].replay()
    for it in range(c.iterations):
        end, logs = (it + 1) % c.log_every == 0 or it + 1 == c.iterations, []
        with torch.cuda.stream(sC), wp.ScopedStream(wsC):
            if pending:  # the sweep ran its last steps: its failures apply after them (stream order)
                evP.wait(sC), G["pfinish"].replay()
                pending = False
            if it >= 1000 and it % 125 == 0 and left == 0:  # a sweep, its probes a random lead before their tiles
                lead_steps = int(rng.integers(200, 451))
                tr.p_lead.fill_(lead_steps), G["pburst"].replay(), evB.record(sC)
                left = lead_steps + 300
            if left > 0:  # the sweep's next steps on their own stream (they touch only the probe state)
                k = min(100, left)
                with torch.cuda.stream(sP):
                    evB.wait(sP)
                    for _ in range(k):
                        G["ppre"].replay(), physics(tr.penv), G["ppost"].replay()
                    evP.record(sP)
                left, pending = left - k, left == k
            acc += 1.0 / c.utd
            for _ in range(int(acc)):
                G["pre"].replay(), physics(env), G["post"].replay()
            acc -= int(acc)
            if end:
                G["decay"].replay()
                logs.append(pinned(tr.log_c))
                tr.log_c.zero_()
            evL.wait(sC), evW.wait(sC), G["sync"].replay(), evS.record(sC)
        with torch.cuda.stream(sW):
            evS.wait(sW), G["learn_wm"].replay()
            if end:
                logs.append(pinned(tr.log_w))
                tr.log_w.zero_()
            evW.record(sW)
        with torch.cuda.stream(sL):
            evS.wait(sL), G["learn_pi"].replay()
            if end:
                evW.wait(sL)
                logs += [pinned(tr.log_l), pinned(tr.n_fail)]
                tr.log_l.zero_()
                put("log", it + 1, logs) if rank == 0 else None
            if rank == 0 and ((it + 1) % c.ckpt_every == 0 or it + 1 == c.iterations):
                bufs = {k: {f: pinned(v) for f, v in m.named_buffers()} for k, m in tr.avg_b.items()}
                put("ckpt", it + 1, ([pinned(x) for x in tr.avg], bufs, pinned(tr.sim_steps)))
            evL.record(sL)
    torch.cuda.synchronize()
    q.put(None)
    th.join()
    logger.info(f"done: {it + 1} iterations in {(time.time() - t0) / 60:.2f} min")
    if rank == 0:  # the world model, e.g. for the "neural" backend; then the last checkpoint in MuJoCo Warp
        torch.save(tr.wm.state_dict(), os.path.join(cfg.log_dir, "wm.pt"))
        if cfg.eval_replicas > 0:
            evaluate(cfg.log_dir, config, replicas=cfg.eval_replicas)
    if world > 1:  # (destroying the process groups can hang on the NCCL communicators the CUDA graphs captured)
        dist.barrier()
        os._exit(0)


@torch.no_grad()
def evaluate(
    log_dir: str,
    config: EnvConfig,
    ckpt: str = "",
    replicas: int = 4,
    world_model: bool = False,
    motion_dir: str = "",
    save: str = "",
) -> dict:
    """A checkpoint (the last by default) tracking every clip from its first frame, closed loop.

    Args:
        log_dir: A run's directory: its `ckpt_*.npz` and, for `world_model`, its `wm.pt`.
        config: The run's task (`make_env`), e.g. `G1_LAFAN1`.
        ckpt: The checkpoint, or the run's last.
        replicas: Runs of each clip.
        world_model: Step the run's world model ("neural" backend) in place of MuJoCo Warp.
        motion_dir: The clips to track (30 fps CSVs); empty: the run's.
        save: An `.npz` of every world's `qpos`, to the longest clip's end; empty: none.

    Returns:
        metrics: Clips, normalized return, failed share of clip runs, clips with a failure, steps and ms a step.
    """
    ckpt = ckpt or sorted(glob.glob(os.path.join(log_dir, "ckpt_*.npz")))[-1]
    z, dev = np.load(ckpt), torch.device("cuda")
    args = json.loads(str(z["meta"]))["args"]
    cfg = Config(**{f.name: args[f.name] for f in dataclasses.fields(Config) if f.name in args})
    cfg = dataclasses.replace(cfg, motion_dir=motion_dir or cfg.motion_dir)
    n = {k: len([f for f in z.files if f.startswith(k + ".") and f.endswith(".w")]) for k in ("enc", "dec")}
    layer = lambda name: (torch.tensor(z[f"{name}.w"], device=dev).to(BF16), torch.tensor(z[f"{name}.b"], device=dev))
    pw = {k: [(*layer(f"{k}.{i}"), None, None) for i in range(n[k])] for k in n}
    bufs = {}
    for k in ("obs_norm", "goal_norm"):
        bufs[k] = RunningNorm(z[f"{k}.mean"].shape[0]).to(dev)
        for f in ("mean", "var", "count"):
            getattr(bufs[k], f).copy_(torch.tensor(z[f"{k}.{f}"], device=dev).reshape(getattr(bufs[k], f).shape))
    wp.init()
    t = cast(Any, make_env(config, 1, cfg, seed=0, eval_mode=True).component(Component, "clips")).task  # the clips
    J, n_clips = t.J, int(t.clip_start.shape[0])
    N = n_clips * replicas
    frames = t.clip_start[torch.arange(N, device=dev) % n_clips]
    last = t.clip_end[t.clip_id[frames]]
    a_now, physics = torch.zeros(N, J, device=dev), "mjwarp"
    if world_model:  # the world model's inputs: the action and the normalized sim context
        wm = NeuralDynamics(t.layout, J, 1 + J + 3, [1024] * 3, config.dt, cfg.drift_w).to(dev)
        wm.load_state_dict(torch.load(os.path.join(log_dir, "wm.pt"), map_location=dev))
        physics = NeuralConfig(wm, control=lambda: a_now, context=lambda: clips.xi_norm(clips.xi))
    env = make_env(config, N, cfg, seed=0, task=t, eval_mode=True, physics=physics)
    clips: Any = env.component(Component, "clips")
    clips.init_state()
    clips.frames = frames
    env.reset_worlds(torch.ones(N, dtype=torch.bool, device=dev))
    ref = (t.K.goal_q_offset, t.default_q, clips.alpha)
    hist = clips.proprio(env)[:, None].repeat(1, cfg.hist, 1)
    ret, steps, t_sim = torch.zeros(N, device=dev), 0, 0.0
    qpos = [clips.qpos.clone()]
    while (save or not bool(clips.done_eval.all())) and steps < int((last - frames).max()) + 1:
        hist = torch.cat((hist[:, 1:], clips.proprio(env)[:, None]), 1)
        a = pi_apply(pw, bufs, hist, t.goal(clips.f, cfg.goal_frames), ref)
        alive = ~clips.done_eval
        env.act(a), a_now.copy_(a)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        env.sim.step()
        torch.cuda.synchronize()
        t_sim += time.perf_counter() - t0
        env.score()
        if save:
            qpos.append(clips.qpos.clone())
        ret += torch.where(alive, clips.r, 0.0)
        clips.done_eval.logical_or_(clips.f >= last)
        clips.f.copy_(torch.minimum(clips.f, last - 1))
        steps += 1
    norm = (ret / ((last - frames).float() * t.K.max_step_reward)).view(replicas, n_clips).mean(0)
    failed = clips.failed_eval.view(replicas, n_clips).float().mean(0)
    out = {"clips": n_clips, "norm_return": float(norm.mean()), "failed": float(failed.mean())}
    out |= {"clips_failed": int((failed > 0).sum()), "steps": steps, "sim_ms_per_step": 1e3 * t_sim / steps}
    if save:
        arrays = {"qpos": torch.stack(qpos), "frames": frames, "last": last}
        np.savez(save, **{k: v.cpu().numpy() for k, v in arrays.items()}, failed=clips.failed_eval.cpu().numpy())
    logger.info(f"{os.path.basename(ckpt)} in {'its world model' if world_model else 'MuJoCo Warp'}: {out}")
    return out
