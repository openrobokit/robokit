"""The neural backend: `NeuralDynamics`, a learned control step of a `Sim` robot, and `NeuralSim`, a `Sim` it steps."""

import contextlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import warp as wp
from torch import nn

from robokit.sim.backends.engine import EngineSim
from robokit.utils.torch_utils import RunningNorm
from robokit.xform.utils import (
    axis_angle_to_matrix,
    matmul3,
    matrix_to_axis_angle,
    matrix_to_quaternion,
    matvec3,
    quaternion_to_matrix,
    yaw_matrix,
)


if TYPE_CHECKING:
    import mujoco  # pyright: ignore[reportMissingImports]

State = Tuple[torch.Tensor, ...]  # (p, R, v, w) per free body (position, rotation, linear and angular velocity), q, qd
Layers = List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]

# columns at addresses `a`: a slice when contiguous (no index tensor to copy, e.g. inside a CUDA graph capture)
cols = lambda a: slice(a[0], a[-1] + 1) if a and a == tuple(range(a[0], a[-1] + 1)) else list(a)


@dataclass(frozen=True)
class Layout:
    """The joints a `NeuralDynamics` evolves, as `MjModel` addresses: free joints (bodies), then hinges and slides.

    Attributes:
        free_qpos: Each free joint's `qpos` address.
        free_dof: Each free joint's `qvel` address.
        qpos: Each hinge's or slide's `qpos` address.
        dof: Each hinge's or slide's `qvel` address.
        base: The first free body is a floating base: the model sees every body in its heading frame.
        frame: The body (a fixed or mocap mount) whose frame the states' free bodies are in; -1: the world.
        wrap: Per hinge or slide: it is a hinge without limits (a model sees its angle as sine and cosine).

    Example:
        >>> import mujoco
        >>> xml = '<mujoco><worldbody><body name="cube"><freejoint/><geom size=".1"/></body>'
        >>> xml += '<body><joint type="slide"/><geom size=".1"/><body><joint/><geom size=".1"/></body></body>'
        >>> layout = Layout.build(mujoco.MjModel.from_xml_string(xml + "</worldbody></mujoco>"))
        >>> layout.free_qpos, layout.qpos, layout.dof, layout.dim
        ((0,), (7, 8), (6, 7), 17)
        >>> qpos, qvel = torch.zeros(2, 9), torch.zeros(2, 8)
        >>> qpos[:, 3] = 1.0  # the identity quaternion
        >>> S = layout.state(qpos, qvel)
        >>> [tuple(x.shape) for x in S]
        [(2, 3), (2, 3, 3), (2, 3), (2, 3), (2, 2), (2, 2)]
        >>> bool((layout.unflatten(layout.flatten(S))[1] == S[1]).all()), layout.wrap, layout.features(S).shape[-1]
        (True, (False, True), 20)
    """

    free_qpos: Tuple[int, ...] = ()
    free_dof: Tuple[int, ...] = ()
    qpos: Tuple[int, ...] = ()
    dof: Tuple[int, ...] = ()
    base: bool = False
    frame: int = -1
    wrap: Tuple[bool, ...] = ()

    @staticmethod
    def build(
        mjm: "mujoco.MjModel", joints: Optional[Sequence[str]] = None, base: bool = False, frame: Optional[str] = None
    ) -> "Layout":
        """The layout of `joints` (names; None: every joint) of `mjm`, free joints first; `frame`: a body's name."""
        free, scalar, wrap = [], [], []
        for j in range(mjm.njnt):
            if joints is not None and mjm.joint(j).name not in joints:
                continue
            if mjm.jnt_type[j] == 1:
                raise ValueError(f"ball joint {mjm.joint(j).name!r}: only free, slide and hinge joints are supported")
            (free if mjm.jnt_type[j] == 0 else scalar).append((int(mjm.jnt_qposadr[j]), int(mjm.jnt_dofadr[j])))
            if mjm.jnt_type[j] > 1:
                wrap.append(bool(mjm.jnt_type[j] == 3 and not mjm.jnt_limited[j]))
        if base and not free:
            raise ValueError("base=True needs a free joint")
        first, second = lambda pairs: tuple(a for a, _ in pairs), lambda pairs: tuple(b for _, b in pairs)
        frame_id = -1 if frame is None else mjm.body(frame).id
        return Layout(first(free), second(free), first(scalar), second(scalar), base, frame_id, tuple(wrap))

    @property
    def dim(self) -> int:
        """A flat state's size: per free body its position, quaternion and velocities (13), then `q` and `qd`."""
        return 13 * len(self.free_qpos) + 2 * len(self.qpos)

    @property
    def increment_dim(self) -> int:
        """An increment's size: per free body 12 (position, rotation vector, velocities), then `q` and `qd`."""
        return 12 * len(self.free_qpos) + 2 * len(self.qpos)

    @property
    def feature_dim(self) -> int:
        """The model's state features: per free body 15 (13 for a base: its height only), then `q` and `qd`."""
        return 15 * len(self.free_qpos) - 2 * self.base + 2 * len(self.qpos) + sum(self.wrap)

    def state(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        xpos: Optional[torch.Tensor] = None,
        xquat: Optional[torch.Tensor] = None,
    ) -> State:
        """The state of MuJoCo's `qpos`, `qvel` (nworld, ...); `xpos`, `xquat`: the frame body's, when it has one."""
        if self.frame >= 0:
            if xpos is None or xquat is None:
                raise ValueError("a layout with a frame needs `xpos` and `xquat`")
            t_w_f, R_w_f = xpos[:, self.frame], quaternion_to_matrix(xquat[:, self.frame])
        S = []
        for a, d in zip(self.free_qpos, self.free_dof):
            p, R, v = (
                qpos[:, a : a + 3].clone(),
                quaternion_to_matrix(qpos[:, a + 3 : a + 7]),
                qvel[:, d : d + 3].clone(),
            )
            w = matvec3(R, qvel[:, d + 3 : d + 6])  # MuJoCo's free angular velocity is in the body frame
            if self.frame >= 0:
                Rt = R_w_f.mT
                p, R, v, w = matvec3(Rt, p - t_w_f), matmul3(Rt, R), matvec3(Rt, v), matvec3(Rt, w)
            S += [p, R, v, w]
        return (*S, qpos[:, cols(self.qpos)].clone(), qvel[:, cols(self.dof)].clone())  # copies: sim steps change qpos

    def set_state(
        self,
        S: State,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        xpos: Optional[torch.Tensor] = None,
        xquat: Optional[torch.Tensor] = None,
    ):
        """Write state `S` into MuJoCo's `qpos`, `qvel` in place, the inverse of `state`."""
        if self.frame >= 0:
            if xpos is None or xquat is None:
                raise ValueError("a layout with a frame needs `xpos` and `xquat`")
            t_w_f, R_w_f = xpos[:, self.frame], quaternion_to_matrix(xquat[:, self.frame])
        for k, (a, d) in enumerate(zip(self.free_qpos, self.free_dof)):
            p, R, v, w = S[4 * k : 4 * k + 4]
            if self.frame >= 0:
                p, R, v, w = t_w_f + matvec3(R_w_f, p), matmul3(R_w_f, R), matvec3(R_w_f, v), matvec3(R_w_f, w)
            qpos[:, a : a + 3], qpos[:, a + 3 : a + 7] = p, matrix_to_quaternion(R)
            qvel[:, d : d + 3], qvel[:, d + 3 : d + 6] = v, matvec3(R.mT, w)
        qpos[:, cols(self.qpos)], qvel[:, cols(self.dof)] = S[-2], S[-1]

    def features(self, S: State) -> torch.Tensor:
        """A model's view of `S`: positions, rotations (6D) in the heading (or state) frame, velocities in bodies'."""
        n, out = len(self.free_qpos), []
        H = yaw_matrix(S[1]).mT if self.base else None
        for k in range(n):
            p, R, v, w = S[4 * k : 4 * k + 4]
            if H is None:
                pos, rot = p, R
            else:
                pos, rot = p[..., 2:3] if k == 0 else matvec3(H, p - S[0]), matmul3(H, R)
            out += [pos, rot[..., :, :2].flatten(-2), matvec3(R.mT, v), matvec3(R.mT, w)]
        q = S[-2]
        if any(self.wrap):  # angles without limits: their sines and cosines
            keep, turn = [i for i, w in enumerate(self.wrap) if not w], [i for i, w in enumerate(self.wrap) if w]
            q = torch.cat((q[..., keep], torch.sin(q[..., turn]), torch.cos(q[..., turn])), -1)
        return torch.cat([*out, q, S[-1]], -1)

    def difference(self, S1: State, S: State) -> torch.Tensor:
        """S1 - S in S's frames: positions in the heading (or state) frame, rotations and velocities in the body's."""
        out = []
        H = yaw_matrix(S[1]).mT if self.base else None
        for k in range(len(self.free_qpos)):
            (p, R, v, w), (p1, R1, v1, w1) = S[4 * k : 4 * k + 4], S1[4 * k : 4 * k + 4]
            Rt = R.mT
            out += [
                p1 - p if H is None else matvec3(H, p1 - p),
                matrix_to_axis_angle(matmul3(Rt, R1)),
                matvec3(Rt, v1 - v),
                matvec3(Rt, w1 - w),
            ]
        return torch.cat([*out, S1[-2] - S[-2], S1[-1] - S[-1]], -1)

    def flatten(self, S: State) -> torch.Tensor:
        """`S` as one (..., dim) tensor, rotations as quaternions (MuJoCo's free-joint order, then `q`, `qd`)."""
        parts = [x if i % 4 != 1 else matrix_to_quaternion(x) for i, x in enumerate(S[:-2])]
        return torch.cat(parts + list(S[-2:]), -1)

    def unflatten(self, x: torch.Tensor) -> State:
        """The inverse of `flatten`."""
        S, J = [], len(self.qpos)
        for k in range(len(self.free_qpos)):
            b = x[..., 13 * k : 13 * k + 13]
            S += [b[..., 0:3], quaternion_to_matrix(b[..., 3:7]), b[..., 7:10], b[..., 10:13]]
        n = 13 * len(self.free_qpos)
        return (*S, x[..., n : n + J], x[..., n + J : n + 2 * J])


class NeuralDynamics(nn.Module):
    """One control step of a `Layout`'s joints, (state, control, context) -> next state, as an MLP of increments.

    Args:
        layout: The joints; with a floating base the network sees every body in the base's heading frame.
        control: The control input's size (actuator `ctrl`, actions, ...).
        context: The context input's size (contacts, randomized parameters, gravity in the state's frame; 0: none).
        hidden: The hidden layers' widths (LayerNorm, SiLU); it predicts normalized increments of the state.
        dt: The control step (s).
        drift: Positions also move `dt` times the velocities mixed this much toward the next ones; None: not.
        floor: Lower bounds of the loss's increment scales: position, rotation, velocity, angular velocity, q, qd.
        dtype: The matmuls' operand type.
        generator: The initial weights' random numbers (CPU).

    Example:
        >>> import mujoco
        >>> xml = '<mujoco><worldbody><body><freejoint/><geom size=".1"/><body><joint/><geom size=".1"/></body></body>'
        >>> layout = Layout.build(mujoco.MjModel.from_xml_string(xml + "</worldbody></mujoco>"), base=True)
        >>> model = NeuralDynamics(layout, control=1, hidden=(32, 32), dtype=torch.float32)
        >>> S = layout.unflatten(torch.cat([torch.zeros(4, 3), torch.ones(4, 1), torch.zeros(4, 11)], -1))
        >>> S1 = model(S, torch.zeros(4, 1))  # untrained: zero increments
        >>> torch.testing.assert_close(layout.flatten(S1), layout.flatten(S))
        >>> U = torch.zeros(4, 3, 1)
        >>> target = tuple(x[:, None].expand(x.shape[:1] + (3,) + x.shape[1:]) for x in S)
        >>> loss, last = model.window_loss(S, U, None, target, torch.ones(4, 3))
        >>> float(loss.detach()), tuple(last.shape)
        (0.0, (4,))
    """

    floor: torch.Tensor

    def __init__(
        self,
        layout: Layout,
        control: int,
        context: int = 0,
        hidden: Sequence[int] = (1024, 1024, 1024),
        dt: float = 0.02,
        drift: Optional[float] = None,
        floor: Sequence[float] = (3e-3, 5e-3, 2e-2, 5e-2, 3e-3, 5e-2),
        dtype: torch.dtype = torch.bfloat16,
        generator: Optional[torch.Generator] = None,
    ):
        super().__init__()
        self.layout, self.dt, self.drift, self.dtype = layout, dt, drift, dtype
        K, J = len(layout.free_qpos), len(layout.qpos)
        sizes = [layout.feature_dim + control + context, *hidden, layout.increment_dim]
        self.w, self.b, self.ln_g, self.ln_b = (nn.ParameterList() for _ in range(4))
        for i, o in zip(sizes[:-1], sizes[1:]):  # torch.nn.Linear's initialization, weights stored (in, out)
            bound = 1.0 / math.sqrt(i)
            self.w.append(nn.Parameter((torch.rand(i, o, generator=generator) * 2 - 1) * bound))
            self.b.append(nn.Parameter((torch.rand(o, generator=generator) * 2 - 1) * bound))
            if len(self.w) < len(sizes) - 1:
                self.ln_g.append(nn.Parameter(torch.ones(o)))
                self.ln_b.append(nn.Parameter(torch.zeros(o)))
        with torch.no_grad():  # an untrained model predicts the mean increment
            self.w[-1].zero_()
            self.b[-1].zero_()
        self.in_norm = RunningNorm(sizes[0])
        self.out_norm, self.inc_norm = RunningNorm(sizes[-1], eps=1e-4), RunningNorm(sizes[-1], eps=1e-4)
        per_body = [x for x in floor[:4] for _ in range(3)]
        self.register_buffer("floor", torch.tensor(per_body * K + [floor[4]] * J + [floor[5]] * J))

    def layers(self, detach: bool = False) -> Layers:
        """The network's operands per layer: (weight as `dtype`, bias, LayerNorm gain, bias); autograd flows through."""
        out, n = [], len(self.ln_g)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            g, beta = (self.ln_g[i], self.ln_b[i]) if i < n else (None, None)
            if detach:
                w, b, g, beta = (None if x is None else x.detach() for x in (w, b, g, beta))
            out.append((w.to(self.dtype), b, g, beta))
        return out

    def _drift(self, S: State, S1: State) -> List[torch.Tensor]:
        """The semi-implicit position, rotation and `q` changes of S's velocities mixed with S1's, in S's frames."""
        mix = 0.0 if self.drift is None else self.drift
        a, b, out = self.dt * (1 - mix), self.dt * mix, []
        H = yaw_matrix(S[1]).mT if self.layout.base else None
        for k in range(len(self.layout.free_qpos)):
            (_, R, v, w), (_, _, v1, w1) = S[4 * k : 4 * k + 4], S1[4 * k : 4 * k + 4]
            dp = a * v + b * v1
            out += [dp if H is None else matvec3(H, dp), matvec3(R.mT, a * w + b * w1)]
        return [*out, a * S[-1] + b * S1[-1]]

    def targets(self, S: State, S1: State) -> torch.Tensor:
        """The network's normalized-output targets of S -> S1: the increments less the drift."""
        inc = self.layout.difference(S1, S)
        if self.drift is None:
            return inc
        n, J, g = len(self.layout.free_qpos), len(self.layout.qpos), self._drift(S, S1)
        out = []
        for k in range(n):
            b = inc[..., 12 * k : 12 * k + 12]
            out += [b[..., 0:3] - g[2 * k], b[..., 3:6] - g[2 * k + 1], b[..., 6:12]]
        return torch.cat([*out, inc[..., 12 * n : 12 * n + J] - g[-1], inc[..., 12 * n + J :]], -1)

    def forward(
        self, S: State, u: torch.Tensor, ctx: Optional[torch.Tensor] = None, layers: Optional[Layers] = None
    ) -> State:
        """The next state of `S` under control `u` and context `ctx`; `layers`: other operands (a snapshot, cast)."""
        L, n, J = self.layers() if layers is None else layers, len(self.layout.free_qpos), len(self.layout.qpos)
        x = self.in_norm(torch.cat([self.layout.features(S), u] + ([] if ctx is None else [ctx]), -1))
        for i, (w, b, g, beta) in enumerate(L):
            x = torch.matmul(x.to(w.dtype), w).float() + b
            if i < len(L) - 1:
                x = F.silu(F.layer_norm(x, (x.shape[-1],), g, beta, 1e-5))
        d = x * self.out_norm.std() + self.out_norm.mean
        H = yaw_matrix(S[1]) if self.layout.base else None
        moved = []  # velocities first: the drift reads the next ones
        for k in range(n):
            (p, R, v, w), dk = S[4 * k : 4 * k + 4], d[..., 12 * k : 12 * k + 12]
            moved += [p, R, v + matvec3(R, dk[..., 6:9]), w + matvec3(R, dk[..., 9:12])]
        qd1 = S[-1] + d[..., 12 * n + J :]
        g = self._drift(S, (*moved, S[-2], qd1)) if self.drift is not None else None
        out = []
        for k in range(n):
            p, R, v1, w1 = moved[4 * k : 4 * k + 4]
            dp, dth = d[..., 12 * k : 12 * k + 3], d[..., 12 * k + 3 : 12 * k + 6]
            if g is not None:
                dp, dth = dp + g[2 * k], dth + g[2 * k + 1]
            out += [p + (dp if H is None else matvec3(H, dp)), matmul3(R, axis_angle_to_matrix(dth)), v1, w1]
        dq = d[..., 12 * n : 12 * n + J] + (0 if g is None else g[-1])
        return (*out, S[-2] + dq, qd1)

    @torch.no_grad()
    def update_norms(
        self,
        S: State,
        S1: State,
        u: torch.Tensor,
        ctx: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        """Add the transitions S -> S1 under `u`, `ctx` to the input, output and increment statistics."""
        self.in_norm.update(torch.cat([self.layout.features(S), u] + ([] if ctx is None else [ctx]), -1), valid, gather)
        self.out_norm.update(self.targets(S, S1), valid, gather)
        self.inc_norm.update(self.layout.difference(S1, S), valid, gather)

    def window_loss(
        self,
        S0: State,
        U: torch.Tensor,
        ctx: Optional[torch.Tensor],
        target: State,
        mask: torch.Tensor,
        layers: Optional[Layers] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Open-loop from S0 under U (B, T, ...): the error to `target` (B, T, ...) per increment spread, mask-summed.

        Returns:
            loss: The batch's loss.
            last: Each window's error at its last step.
        """
        L, S, preds = self.layers() if layers is None else layers, S0, []
        for j in range(U.shape[1]):
            S = self(S, U[:, j], None if ctx is None else ctx[:, j], L)
            preds.append(S)
        P = tuple(torch.stack([s[i] for s in preds], 1) for i in range(len(S0)))
        with torch.no_grad():
            std = torch.maximum(self.inc_norm.std(), self.floor)
        e = ((self.layout.difference(P, target) / std) ** 2).mean(-1)
        return (e * mask).sum() / mask.shape[0], e[:, -1]


class NeuralSim(EngineSim):
    """`Sim`'s worlds advanced by `dynamics`; contacts, sensors and body poses from MuJoCo's `forward()`.

    Args:
        model: A `mujoco.MjModel` or `mujoco.MjSpec`, as `Sim` takes.
        nworld: The worlds.
        dynamics: The trained model, or its checkpoint (`torch.save(dynamics, path)`), loaded onto the sim's device.
        control: The model's control input, e.g. the actions; None: `ctrl`.
        context: The model's context input, e.g. randomized parameters (the network reads no model rows); None: none.
        kwargs: `Sim`'s other arguments (`dt`, `substeps`, `key`, ...).

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> import mujoco
        >>> from robokit.sim import Layout, NeuralConfig, NeuralDynamics, build_sim
        >>> xml = '<mujoco><worldbody><body><joint name="h"/><geom type="capsule" size=".1" fromto="0 0 0 0 0 .5"/>'
        >>> xml += '</body></worldbody><actuator><motor joint="h"/></actuator></mujoco>'
        >>> mjm = mujoco.MjModel.from_xml_string(xml)
        >>> model = NeuralDynamics(Layout.build(mjm), control=1, hidden=(16,), dt=0.004, dtype=torch.float32)
        >>> model.out_norm.mean[1] = 1.0  # qd grows by 1 rad/s per step
        >>> sim = build_sim(mjm, NeuralConfig(model), 4, substeps=2, device="cpu")
        >>> sim.step()
        >>> sim.data.torch.qvel[:, 0].tolist(), round(float(sim.data.torch.time[0]), 3)
        ([1.0, 1.0, 1.0, 1.0], 0.004)
    """

    physics: str = "neural"

    def __init__(
        self,
        model: Any,
        nworld: Any,
        dynamics: Union[NeuralDynamics, str, None] = None,
        control: Optional[Callable[[], torch.Tensor]] = None,
        context: Optional[Callable[[], torch.Tensor]] = None,
        **kwargs: Any,
    ):
        if dynamics is None:
            raise ValueError(
                "the neural backend needs a trained model: NeuralConfig(dynamics=<NeuralDynamics or path>)"
            )
        super().__init__(model, nworld, **kwargs)
        device = wp.device_to_torch(self.device)
        if not isinstance(dynamics, NeuralDynamics):  # a checkpoint's path
            dynamics = torch.load(dynamics, map_location=device, weights_only=False)
        self.dynamics: NeuralDynamics = dynamics.to(device)
        self.control, self.context = control, context
        self._args.update(dynamics=self.dynamics, control=control, context=context)  # for `resized`
        dt, model_dt = self.substeps * float(self.mjm.opt.timestep), self.dynamics.dt
        self.calls = round(dt / model_dt)
        if self.calls < 1 or abs(self.calls * model_dt - dt) > 1e-6:
            raise ValueError(f"the model's step {model_dt} s does not divide the control step {dt} s")
        self.streams: Dict[int, Any] = {}  # Warp's handle on each torch stream the step ran on

    @torch.no_grad()
    def step(self, refresh: Union[bool, Literal["kinematics"]] = False, *, rollout: bool = False):
        """Advance every world one control step; `substep_sensordata[k]`: the final `sensordata`, for every `k`."""
        scope: Any = contextlib.nullcontext()
        if self.device.is_cuda:  # Warp on torch's current stream: in order with the model, no syncs
            s = torch.cuda.current_stream(wp.device_to_torch(self.device))
            if s.cuda_stream == 0 and self.stream is not None:  # torch's legacy default stream takes no graph: Warp's
                own: Any = wp.stream_to_torch(self.stream)  # a torch.cuda.Stream
                own.wait_stream(s)
                with torch.cuda.stream(own):
                    self.step(refresh, rollout=rollout)
                s.wait_stream(own)
                return
            if s.cuda_stream not in self.streams:  # Warp's own stream as is: a second wrapper unregisters it when freed
                own = self.stream is not None and self.stream.cuda_stream == s.cuda_stream
                self.streams[s.cuda_stream] = self.stream if own else wp.stream_from_torch(s)
            scope = wp.ScopedStream(self.streams[s.cuda_stream], sync_enter=False)
        with scope:
            for _ in range(self.calls):
                self._push()
                self._advance(self.dynamics.dt)
                self._pull()
            self.data.torch.time.add_(self.substeps * float(self.mjm.opt.timestep))
            self.forward()
            for k in range(self.substeps):
                wp.copy(self.data.substep_sensordata, self._d.sensordata, dest_offset=k * self._d.sensordata.size)

    def _push(self):
        d = self.data.torch
        self._S = self.dynamics.layout.state(d.qpos, d.qvel, d.xpos, d.xquat)
        self._u = d.ctrl if self.control is None else self.control()
        self._ctx = None if self.context is None else self.context()

    def _advance(self, dt: float):
        self._S = self.dynamics(self._S, self._u, self._ctx)

    def _pull(self):
        d = self.data.torch
        self.dynamics.layout.set_state(self._S, d.qpos, d.qvel, d.xpos, d.xquat)
