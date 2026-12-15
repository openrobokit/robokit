"""Resets: fn(env, mask)."""

import functools
import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch
import warp as wp

from robokit.env import Component, Env


class SampleJointState(Component):
    """Reset from the model's joint ranges, or the task's samplers: `Use(mdp.SampleJointState, velocity=0.01)`.

    Args:
        positions: `positions(env, q, rng)`, the reset worlds' joint positions from the model's default `q`.
        randomize: `randomize(env, sim, ids, q, rows, rng)`, edits of the reset worlds' `targets` model rows.
        targets: The model rows `randomize` edits, as (field, name) pairs: `("geom_pos", "target")`.
        velocity: The joint velocities' standard deviation.
        reject_contacts: Resample positions until no contact.
        settle_steps: Sim steps after the reset.
        unlimited_hinges: Sample unlimited hinges on a full circle.
        seed: The first reset's random generator seed; None: torch's global one.
    """

    def __init__(
        self,
        env: Env,
        positions: Optional[Callable[..., torch.Tensor]] = None,
        randomize: Optional[Callable[..., Any]] = None,
        targets: Sequence[Tuple[str, str]] = (),
        velocity: float = 0.0,
        reject_contacts: bool = False,
        settle_steps: int = 0,
        unlimited_hinges: bool = True,
        seed: Optional[int] = None,
    ):
        import mujoco  # pyright: ignore[reportMissingImports]

        sim = env.sim
        qpos, model = sim.data.torch.qpos, sim.mjm
        self.default_q = qpos.new_tensor(model.qpos0)
        self.position_sampler, self.model_edits, self.velocity = positions, randomize, velocity
        self.model_indices = {field: getattr(model, field.split("_")[0])(name).id for field, name in targets}
        self.reject_contacts, self.settle_steps = reject_contacts, settle_steps
        self.refresh = sim.step_refresh
        self.first_rng = None if seed is None else torch.Generator(device=qpos.device).manual_seed(seed)
        self.scalar_indices, low, high = [], [], []
        self.free_quats = []
        for kind, limited, adr, bounds in zip(model.jnt_type, model.jnt_limited, model.jnt_qposadr, model.jnt_range):
            kind, adr = int(kind), int(adr)
            if limited and kind in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                self.scalar_indices.append(adr)
                low.append(float(bounds[0]))
                high.append(float(bounds[1]))
            elif not limited and kind == mujoco.mjtJoint.mjJNT_HINGE and unlimited_hinges:
                self.scalar_indices.append(adr)
                low.append(-math.pi)
                high.append(math.pi)
            elif kind == mujoco.mjtJoint.mjJNT_FREE:
                self.free_quats.append(adr + 3)
        self.low = qpos.new_tensor(low)
        self.span = qpos.new_tensor(high) - self.low

    def positions(self, env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
        """Sample the task's joint positions or use the model's joint limits."""
        candidate = self.default_q.expand_as(q).clone()
        if self.position_sampler is not None:
            return self.position_sampler(env, candidate, rng)
        kw = {"device": q.device, "dtype": q.dtype, "generator": rng}
        n = q.shape[0]
        candidate[:, self.scalar_indices] = self.low + self.span * torch.rand((n, len(self.scalar_indices)), **kw)
        for adr in self.free_quats:
            quat = torch.rand((n, 4), **kw)
            candidate[:, adr : adr + 4] = quat / quat.norm(dim=1, keepdim=True)
        return candidate

    def model_rows(self, sim: Any) -> Dict[str, torch.Tensor]:
        """Views of the per-world model parameters edited by the task."""
        return {field: wp.to_torch(getattr(sim.model, field))[:, index] for field, index in self.model_indices.items()}

    def sample(self, env: Env, mask: torch.Tensor):
        """Reset the worlds `mask` marks: `Reset(mdp.SampleJointState.sample)`."""
        ids = mask.nonzero(as_tuple=True)[0]
        n = ids.numel()
        if not n:
            return
        rng, self.first_rng = self.first_rng, None
        self.model_rows(env.sim)  # materialize the rows before any reset graph reads them

        def edit(sim: Any, ids: torch.Tensor):
            data = sim.data.torch
            q = data.qpos[:n]
            q.copy_(self.positions(env, q, rng))
            if self.velocity:
                data.qvel[:n].normal_(std=self.velocity, generator=rng)
            if self.reject_contacts:
                for _ in range(1000):
                    rejected = sim.contact_mask()[:n]
                    if not rejected.any():
                        break
                    q.copy_(torch.where(rejected[:, None], self.positions(env, q, rng), q))
                else:
                    raise RuntimeError("Could not find collision-free starting states")
            if self.model_edits is not None:
                self.model_edits(env, sim, ids, q, self.model_rows(sim), rng)

        env.sim.reset_batch(edit, ids, tuple(self.model_indices), self.settle_steps, self.refresh)


def uniform_angles(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """Randomize all joint angles on a full circle."""
    return q.uniform_(-math.pi, math.pi, generator=rng)


def reset_sim(env: Env, mask: torch.Tensor):
    """The simulator's initial state (its keyframe's) in the worlds `mask` marks."""
    env.sim.reset(wp.from_torch(mask))


@functools.lru_cache
def _on_device(values: Tuple[float, ...], device: str) -> torch.Tensor:
    """`values` on `device`, made once: a CUDA graph cannot copy from the host."""
    return torch.tensor(values, device=device)


def reset_joints(
    env: Env,
    mask: torch.Tensor,
    entity: str = "robot",
    home: Optional[Sequence[float]] = None,
    offset: Optional[Sequence[float]] = None,
    velocity: float = 0.0,
    clamp: bool = False,
    ctrl: bool = False,
    soft: float = 1.0,
):
    """The joints of entity `entity` at home plus U(-`offset`, `offset`), at U(-`velocity`, `velocity`); masked.

    Args:
        env: The env.
        mask: The worlds to reset.
        entity: The robot's name in the scene.
        home: The joint angles; None: the keyframe's.
        offset: Each joint's offset range.
        velocity: The joint velocities' range.
        clamp: Home clamped into the soft joint limits, `soft` of each range.
        ctrl: Each actuator's target at its joint, too.
        soft: The fraction of each joint's range inside its soft limits.
    """
    robot, n, device = env.sim.entity(entity, soft), env.num_envs, env.device
    q = robot.data.default_joint_pos if home is None else _on_device(tuple(home), str(device))
    if clamp:
        q = q.clamp(*robot.data.soft_joint_pos_limits.T)
    if offset is not None:
        q = q + _on_device(tuple(offset), str(device)) * (2 * torch.rand(n, len(q), device=device) - 1)
    qd = velocity * (2 * torch.rand(n, q.shape[-1], device=device) - 1) if velocity else torch.zeros_like(q)
    robot.write_joint_state_to_sim(q, qd, mask)
    if ctrl:
        target = env.sim.data.torch.ctrl
        ids = robot.actuator_ids
        target[:, ids] = torch.where(mask[:, None], q[..., robot.actuated_ids], target[:, ids])
    warmstart = env.sim.data.torch.qacc_warmstart
    warmstart.copy_(torch.where(mask[:, None], 0.0, warmstart))


def reset_base(
    env: Env,
    mask: torch.Tensor,
    entity: str = "robot",
    xy: float = 0.0,
    z: Tuple[float, float] = (0.0, 0.0),
    yaw: float = 0.0,
    velocity: float = 0.0,
    origin: Any = None,
) -> torch.Tensor:
    """The base at home (+ `origin`) moved U(-`xy`, `xy`) m and up U(*`z`), turned U(-`yaw`, `yaw`); masked.

    Args:
        env: The env.
        mask: The worlds to reset.
        entity: The robot's name in the scene.
        xy: The x and y offsets' range (m).
        z: The height offset's range (m).
        yaw: The yaw's range (rad), about home's orientation, the identity.
        velocity: Each linear (m/s) and angular (rad/s) velocity's range, in the world frame.
        origin: Each world's origin `(num_envs, 3)` m, or None.

    Returns:
        The bases' positions `(num_envs, 3)`.
    """
    robot, n, device = env.sim.entity(entity), env.num_envs, env.device
    home = robot.data.default_root_state
    t_world_base = (home[:3] if origin is None else home[:3] + origin).expand(n, 3)
    q_wxyz_world_base = home[3:7].expand(n, 4)
    if xy or yaw or z != (0.0, 0.0):  # no draws for none
        u = torch.rand(n, 4, device=device)
        offset = torch.stack([xy * (2 * u[:, 0] - 1), xy * (2 * u[:, 1] - 1), z[0] + (z[1] - z[0]) * u[:, 2]], 1)
        t_world_base = t_world_base + offset
        turn, zero = yaw * (2 * u[:, 3] - 1), torch.zeros(n, device=device)
        q_wxyz_world_base = torch.stack([(turn / 2).cos(), zero, zero, (turn / 2).sin()], 1)
    robot.write_root_link_pose_to_sim(torch.cat([t_world_base, q_wxyz_world_base], 1), mask)
    twist = velocity * (2 * torch.rand(n, 6, device=device) - 1) if velocity else torch.zeros(n, 6, device=device)
    robot.write_root_link_velocity_to_sim(twist, mask)
    return t_world_base
