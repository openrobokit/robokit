"""Actions: fn(env, action) -> the driver's targets, and the driver of the actuated joints."""

from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np
import torch
import warp as wp

from robokit.env import Component, Env


if TYPE_CHECKING:
    from robokit.sim import Sim, SimDriver


def joint_driver(sim: "Sim") -> "SimDriver":
    """A driver of the actuated joints in joint order, not `ctrl`'s: a device builder."""
    from robokit.sim import SimDriver  # MuJoCo Warp needs Python >= 3.10

    return SimDriver(sim, [sim.mjm.joint(int(j)).name for j in sorted(sim.mjm.actuator_trnid[:, 0])])


def raw_action(env: Env, action: Any) -> torch.Tensor:
    """The action itself as the driver's targets."""
    return action


def relative_target(env: Env, action: torch.Tensor, scale: float = 0.5, entity: str = "robot") -> torch.Tensor:
    """The joint angles + `scale` x the action (`env.action`, clipped if the config's `Action` clips it)."""
    return env.sim.entity(entity).data.joint_pos + scale * env.action


class DeltaTarget(Component):
    """Each step moves every actuator's target (`ctrl`) by `scale` x the action, clamped to [-1, 1], within range."""

    def __init__(self, env: Env, scale: float = 0.04):
        ctrl_range = torch.tensor(env.sim.mjm.actuator_ctrlrange, device=env.device, dtype=torch.float32)
        self.scale, self.low, self.high = scale, ctrl_range[:, 0], ctrl_range[:, 1]

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action's targets: `Action(mdp.DeltaTarget.targets, device=...)`."""
        return (env.sim.data.torch.ctrl + self.scale * action.clamp(-1, 1)).clamp(self.low, self.high)


class JointTarget(Component):
    """Joint targets: home + `scale` x each joint's effort / stiffness (rad) per unit of action.

    Args:
        scale: The targets' offset per unit of action, as a fraction of each joint's effort / stiffness.
        entity: The robot's name in the scene.
        biased: As the biased encoders read the joints (`encoder_bias`).
        soft: The fraction of each joint's range the action bound reaches (`Entity`'s soft joint limits).
    """

    def __init__(self, env: Env, scale: float = 0.25, entity: str = "robot", biased: bool = False, soft: float = 1.0):
        robot, mjm = env.sim.entity(entity, soft), env.sim.mjm
        ids = robot.actuator_ids.tolist()
        effort = mjm.actuator_forcerange[ids, 1] / mjm.actuator_gainprm[ids, 0]
        self.scale = torch.tensor(scale * effort, device=env.device, dtype=torch.float32)
        self.offset = robot.data.default_joint_pos[robot.actuated_ids]
        self.robot, self.biased = robot, biased
        lo, hi = robot.data.soft_joint_pos_limits[robot.actuated_ids].T
        env.action_bound = torch.maximum(self.offset - lo, hi - self.offset) / self.scale  # to the soft limits

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action's targets: `Action(mdp.JointTarget.targets, device=...)`."""
        if self.biased:
            return action * self.scale + self.offset - self.robot.data.encoder_bias[:, self.robot.actuated_ids]
        return action * self.scale + self.offset


@wp.kernel
def _reference_target_kernel(
    ref: wp.array3d(dtype=float),
    rows: wp.array(dtype=wp.int64),
    steps: wp.array(dtype=wp.int64),
    action: wp.array2d(dtype=float),
    bounds: wp.array2d(dtype=float),
    limits: wp.array2d(dtype=float),
    out: wp.array2d(dtype=float),
):
    """Each world's reference at its step plus its action, within `bounds`, then within `limits`."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    t = wp.min(int(steps[w]), ref.shape[1] - 1)
    value = wp.clamp(ref[int(rows[w]), t, i] + action[w, i], bounds[i, 0], bounds[i, 1])
    out[w, i] = wp.clamp(value, limits[i, 0], limits[i, 1])


@wp.kernel
def _clamp_kernel(limits: wp.array2d(dtype=float), x: wp.array2d(dtype=float)):
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    x[w, i] = wp.clamp(x[w, i], limits[i, 0], limits[i, 1])


class ReferenceTarget(Component):
    """The driver's targets: the reference at each world's step plus the action, clamped, then `control`, clamped.

    Args:
        ref: The reference `(T, n)` or `(K, T, n)`, its last row held: an array, `"<component>.<attribute>"` or None.
        bounds: The commands' bounds `(n, 2)`; default: the actuators' `ctrlrange` (MuJoCo's clamp always follows).
        control: `control(sim)` turns the commands in `sim.data.ctrl` into actuator controls, e.g. `CartesianControl`.
    """

    def __init__(self, env: Env, ref: Any = None, bounds: Any = None, control: Optional[Callable] = None):
        import mujoco  # pyright: ignore[reportMissingImports]

        mjm, device = env.sim.mjm, env.device
        if isinstance(ref, str):
            name, attribute = ref.split(".")
            ref = getattr(env.component(Component, name), attribute)
        ref_ = np.zeros((1, mjm.nu)) if ref is None else ref
        ref_ = (
            wp.to_torch(ref_)
            if isinstance(ref_, wp.array)
            else torch.tensor(np.asarray(ref_), dtype=torch.float32, device=device)
        )
        self.ref = ref_ if ref_.ndim == 3 else ref_[None]
        """The reference `(K, T, n)`."""
        self.rows = torch.arange(env.num_envs, device=device) * len(self.ref) // env.num_envs  # each world's instance
        clamped = not mjm.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL
        limits = np.where(mjm.actuator_ctrllimited[:, None] * clamped, mjm.actuator_ctrlrange, [-np.inf, np.inf])
        self.bounds = torch.as_tensor(
            limits if bounds is None else np.asarray(bounds), dtype=torch.float32, device=device
        )
        """The commands' bounds `(n, 2)`."""
        self.limits, self.control = torch.as_tensor(limits, dtype=torch.float32, device=device), control
        if self.ref.shape[-1] != mjm.nu or self.bounds.shape != (mjm.nu, 2):
            raise ValueError(f"{ref} needs {mjm.nu} commands per row and bounds ({mjm.nu}, 2)")
        self.out = torch.zeros(env.num_envs, len(limits), device=device)
        self._kernel_args = [wp.from_torch(x.contiguous()) for x in (self.ref, self.rows, env.steps, self.bounds)]
        self._limits = [wp.from_torch(self.limits), wp.from_torch(self.bounds if control is not None else self.limits)]

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action's targets: `Action(mdp.ReferenceTarget.targets, device=...)`."""
        out = env.sim.data.ctrl if self.control is not None else wp.from_torch(self.out)
        self.write(env, wp.from_torch(action.contiguous()), out)
        return wp.to_torch(out) if self.control is None else wp.to_torch(out).clone()  # the driver writes `ctrl`

    def write(self, env: Env, action: wp.array, out: wp.array):
        """Write the targets of `action` `(num_envs, n)` into `out` by Warp launches; with a control, into `ctrl`."""
        ref, rows, steps, bounds = self._kernel_args  # with a control: its commands' bounds only, then the limits
        inputs = [ref, rows, steps, action, bounds, self._limits[1]]
        wp.launch(_reference_target_kernel, out.shape, inputs, [out], device=out.device)
        if self.control is not None:
            self.control(env.sim)
            wp.launch(_clamp_kernel, out.shape, [self._limits[0]], [out], device=out.device)
