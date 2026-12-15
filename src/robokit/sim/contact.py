"""`fit_contacts`: joints that put geoms on others where asked, by damped least squares on MuJoCo's geom distance."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Mapping, Sequence, Tuple

import numpy as np

from robokit.opt.lstsq import lstsq_numpy


if TYPE_CHECKING:
    import mujoco  # pyright: ignore[reportMissingImports]


@dataclass(frozen=True)
class ContactTarget:
    """A geom touching another: the joints that move it, where on the other and on itself, and the gap between."""

    joints: Sequence[str]
    """The joints fitted for this contact."""
    geom: str
    """The moving geom, e.g. a fingertip."""
    other: str
    """The geom it touches."""
    point: np.ndarray
    """The touched point on `other`, in `frame` (m)."""
    frame: np.ndarray = field(default_factory=lambda: np.eye(4))
    """World from the frame of `point`, 4x4."""
    gap: float = 0.0
    """The geoms' distance (m)."""
    pad: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """The touching point on `geom`, in its body's frame (m)."""


def fit_contacts(
    model: "mujoco.MjModel", qpos: np.ndarray, targets: Mapping[str, ContactTarget], iters: int = 60
) -> Tuple[np.ndarray, Dict[str, Tuple[float, np.ndarray, np.ndarray]]]:
    """`qpos` with each target's joints fitted in turn, finite-difference Gauss-Newton steps within the joint ranges.

    Args:
        model: The MuJoCo model, whose `qpos` the targets' joints index.
        qpos: The starting joint positions `(nq,)`.
        targets: The contacts, fitted in order, each from the joints the previous ones left.
        iters: Damped least-squares steps per contact, each at most 0.2 rad.

    Returns:
        The joint positions and, per contact, its residual norm, normal (`geom` to `other`) and Jacobian `(3, nv)`.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco)
        >>> import mujoco
        >>> xml = '''<mujoco><compiler angle="radian"/><worldbody>
        ...   <body name="arm"><joint name="hinge" axis="0 0 1" range="-3 3"/>
        ...   <geom name="tip" size="0.02" pos="0.5 0 0"/></body>
        ...   <geom name="ball" size="0.05" pos="0 0.6 0"/></worldbody></mujoco>'''
        >>> model = mujoco.MjModel.from_xml_string(xml)
        >>> touch = ContactTarget(
        ...     ["hinge"], "tip", "ball", np.array([0.0, 0.55, 0.0]), gap=0.03, pad=np.array([0.52, 0, 0])
        ... )
        >>> qpos, fits = fit_contacts(model, np.array([1.0]), {"tip": touch})
        >>> round(float(qpos[0]), 3), round(fits["tip"][0], 6), (np.round(fits["tip"][1], 3) + 0.0).tolist()
        (1.571, 0.0, [0.0, 1.0, 0.0])
    """
    import mujoco  # pyright: ignore[reportMissingImports]

    data, q, out = mujoco.MjData(model), np.array(qpos, float), {}

    def miss(target: ContactTarget, x: np.ndarray) -> tuple:
        """The contact's residual at joints `x`: the touched point off target (in its frame), the gap, the pad point."""
        data.qpos[:] = x
        mujoco.mj_kinematics(model, data)
        geom, ft = model.geom(target.geom), np.zeros(6)
        gap = mujoco.mj_geomDistance(model, data, geom.id, model.geom(target.other).id, 1.0, ft)
        frame, body = target.frame, model.geom_bodyid[geom.id]
        on_other = frame[:3, :3].T @ (ft[3:] - frame[:3, 3])
        on_pad = data.xmat[body].reshape(3, 3).T @ (ft[:3] - data.xpos[body])
        return np.r_[on_other - target.point, gap - target.gap, on_pad - target.pad], ft

    for name, target in targets.items():
        idx = [model.joint(j).qposadr[0] for j in target.joints]
        lo, hi = model.jnt_range[[model.joint(j).id for j in target.joints]].T
        for _ in range(iters):
            e = miss(target, q)[0]
            J = np.zeros((len(e), len(idx)))
            for k, j in enumerate(idx):
                x = q.copy()
                x[j] += 1e-5
                J[:, k] = (miss(target, x)[0] - e) / 1e-5
            dq = lstsq_numpy(np.r_[J, 1e-3 * np.eye(len(idx))], np.r_[e, np.zeros(len(idx))])  # damped by 1e-6
            q[idx] = np.clip(q[idx] - dq * min(1.0, 0.2 / (np.abs(dq).max() + 1e-12)), lo, hi)
        e, ft = miss(target, q)
        jac = np.zeros((3, model.nv))
        mujoco.mj_comPos(model, data)
        mujoco.mj_jac(model, data, jac, None, ft[:3], model.geom_bodyid[model.geom(target.geom).id])
        out[name] = (float(np.linalg.norm(e)), (ft[3:] - ft[:3]) / np.linalg.norm(ft[3:] - ft[:3]), jac)
    return q, out


__all__ = ["ContactTarget", "fit_contacts"]
