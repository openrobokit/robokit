"""G1 flip: a torque-driven Unitree G1 backflips, tracking a mocap flip; `G1_FLIP`."""

import functools
import urllib.request
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import warp as wp

from robokit import mdp
from robokit.assets import ROBOKIT_HOME
from robokit.costs import ControlCost, SensorCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.opt.optimizer import ResidualCost
from robokit.opt.qp.optimizer import QPOptimizer, QPOptimizerConfig
from robokit.opt.var_values import VarValues, VectorVar
from robokit.sim import SimDriver, build_sim
from robokit.xform.numpy import normalize_quaternion, quaternion_apply, quaternion_invert


@dataclass(frozen=True)
class Track:
    """How the clip is tracked, and the revision of the G1 on torque motors and the clip."""

    frames: int = 200  # clip frames tracked (50 Hz; the ankles roll after 200)
    sub: int = 2  # sim steps a frame
    lift: float = 0.001  # feet up, m
    revision: str = "4cba7799b0e5265cdb96f6d520a491ace4dad9ae"


TRACK = Track()
BODIES = (  # bodies the cost tracks
    "pelvis", "torso_link", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
    "right_knee_link", "right_ankle_roll_link", "left_shoulder_roll_link", "left_elbow_link",
    "right_shoulder_roll_link", "right_elbow_link",
)  # fmt: skip


class _Key(Enum):
    FORCE = 0


class _LeastSquares(ResidualCost):
    """Each element's `A x - b`."""

    var_key = _Key.FORCE

    def __init__(self, A: np.ndarray, b: np.ndarray):
        self.A, self.b = A.astype(np.float32), b.astype(np.float32)

    @property
    def residual_dim(self) -> int:
        return self.b.shape[1]

    def compute_weighted_residual(
        self, var_values: VarValues, *, out_residual: wp.array, row_offset: int = 0
    ) -> wp.array:
        r = out_residual.numpy()
        x = var_values.get(_Key.FORCE).x.numpy()
        r[:, row_offset : row_offset + self.residual_dim] = np.einsum("ijk,ik->ij", self.A, x) - self.b
        out_residual.assign(r)
        return out_residual

    def compute_weighted_jacobian(
        self, var_values: VarValues, *, out_jacobian: wp.array, row_offset: int = 0
    ) -> wp.array:
        J = out_jacobian.numpy()
        J[:, row_offset : row_offset + self.residual_dim] = self.A
        out_jacobian.assign(J)
        return out_jacobian


def build_spec() -> mujoco.MjSpec:
    """The G1 on torque motors (downloaded once), with world frame sensors on the tracked bodies."""
    from robot_descriptions import g1_mj_description

    root = ROBOKIT_HOME / "mjbatch" / TRACK.revision
    root.mkdir(parents=True, exist_ok=True)
    for name in ("g1.xml", "theme.xml", "flip.npz"):
        if not (root / name).exists():
            url = f"https://raw.githubusercontent.com/kevinzakka/mjbatch/{TRACK.revision}/examples/assets/{name}"
            urllib.request.urlretrieve(url, root / name)
    scene = mujoco.MjSpec.from_file(str(root / "g1.xml"))
    scene.meshdir = str(Path(g1_mj_description.PACKAGE_PATH) / "assets")
    for body in BODIES:  # position, orientation and velocities
        for kind in ("POS", "QUAT", "LINVEL", "ANGVEL"):
            kind_type, xbody = getattr(mujoco.mjtSensor, f"mjSENS_FRAME{kind}"), mujoco.mjtObj.mjOBJ_XBODY
            scene.add_sensor(name=f"{body}_{kind}", type=kind_type, objtype=xbody, objname=body)
    return scene


@functools.cache
def _load() -> Dict[str, np.ndarray]:
    """The clip plus its `qpos` and `qvel` per frame, `sensor_ref` per sim step and torques `torque` per frame."""
    model = build_spec().compile()
    clip = {k: v.astype(float) for k, v in np.load(ROBOKIT_HOME / "mjbatch" / TRACK.revision / "flip.npz").items()}
    keep, sim = model.jnt_bodyid[1:] - 2, build_sim(model, "mujoco", 1, cpu_state=True)  # the clip's hinge columns
    qpos = np.c_[clip["body_pos_w"][:, 0] + [0, 0, TRACK.lift], clip["body_quat_w"][:, 0], clip["joint_pos"][:, keep]]
    qvel = np.c_[clip["body_lin_vel_w"][:, 0], clip["body_ang_vel_w"][:, 0], clip["joint_vel"][:, keep]]
    qpos[:, 3:7] = normalize_quaternion(qpos[:, 3:7])
    qvel[:, 3:6] = quaternion_apply(quaternion_invert(qpos[:, 3:7]), qvel[:, 3:6])  # in the pelvis's frame
    sensor_ref, rows, limit = [], [], model.actuator_ctrlrange[:, 1]
    for t in range(TRACK.frames + 1):
        # take states halfway between frames, since a knot's costs read the state one sim step in
        q = (qpos[t] + qpos[t + 1]) / 2
        q[3:7] = normalize_quaternion(q[3:7])
        sim.data.qpos.assign(q[None])
        sim.data.qvel.assign((qvel[t] + qvel[t + 1])[None] / 2)
        sim.data.qacc.assign((qvel[t + 1] - qvel[t])[None] * clip["fps"][0])
        # warm-start from inverse-dynamics torques
        sim.inverse()
        contact = sim.data.efc_type.numpy()[0] == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
        # MuJoCo's own contact forces come from the clip's foot penetration and are far too large
        force = sim.data.qfrc_inverse.numpy()[0] + sim.data.qfrc_constraint.numpy()[0]  # without the contacts
        rows.append((sim.data.efc_J.numpy()[0].reshape(-1, model.nv)[: len(contact)][contact], force))
        sensor_ref.append(sim.data.sensordata.numpy()[0].copy())
    # fit the contact forces that best explain the pelvis's rows, every frame's at once, as forces >= 0
    n = max(len(J) for J, _ in rows)  # padded to the most contacts
    A, b = np.zeros((len(rows), model.nv + n, n)), np.zeros((len(rows), model.nv + n))
    for k, (J, force) in enumerate(rows):
        A[k, :6, : len(J)], A[k, 6 : model.nv, : len(J)] = J[:, :6].T, J[:, 6:].T / limit[:, None]
        A[k, model.nv :] = 1e-3 * np.eye(n)
        b[k, : model.nv] = np.r_[force[:6], force[6:] / limit]
    # forces >= 0 as a hard term, -f <= 0; on the CPU, as each frame's QP runs on one thread
    nonnegative = _LeastSquares(-np.tile(np.eye(n), (len(rows), 1, 1)), np.zeros((len(rows), n)))
    nonnegative.hard = True
    forces = VectorVar(wp.zeros((len(rows), n), dtype=float, device="cpu"))
    config = QPOptimizerConfig(max_iter=20, lm_lambda=1e-9, lambda_min=1e-12)
    fit = QPOptimizer([_LeastSquares(A, b), nonnegative], config, device="cpu")
    f = fit.solve(VarValues({_Key.FORCE: forces}))[0].get(_Key.FORCE).x.numpy()
    torque = [np.clip(force[6:] - J[:, 6:].T @ f[k, : len(J)], -limit, limit) for k, (J, force) in enumerate(rows)]
    clip.update(qpos=qpos, qvel=qvel, sensor_ref=np.repeat(sensor_ref, TRACK.sub, axis=0), torque=np.array(torque))
    return clip


def build_scene() -> Scene:
    """The G1 at the clip's start."""
    clip = _load()
    start = {"qpos": clip["qpos"][0], "qvel": clip["qvel"][0]}
    return Scene(build_spec().compile(), data=start, nconmax=64, njmax=256)


class Reference(Component):
    """The clip and the costs of tracking it, body poses doubled and the pelvis tight in z, per m and rad."""

    def __init__(self, env: Env):
        self.clip = _load()
        """The clip plus its `qpos` and `qvel` per frame, `sensor_ref` per sim step and torques `torque` per frame."""
        sensor_ref = self.clip["sensor_ref"]
        velocities = {f"{b}_{k}": w for b in BODIES for k, w in (("LINVEL", 5.0), ("ANGVEL", 1.0))}
        self.pos = SensorCost(sensor_ref, {f"{b}_POS": 200.0 for b in BODIES[1:]}, relative="pelvis_POS")
        """The cost of the bodies' positions relative to the pelvis (`mdp.CostReward`)."""
        self.vel = SensorCost(sensor_ref, {"pelvis_POS": [1.0, 1.0, 1000.0], **velocities})
        """The cost of the pelvis's position (tight in z) and the bodies' velocities (`mdp.CostReward`)."""
        self.quat = SensorCost(sensor_ref, {f"{b}_QUAT": 200.0 for b in BODIES}, residual="quaternion")
        """The cost of the bodies' orientations (`mdp.CostReward`)."""


CTRL = ControlCost(1e-2)
"""The cost of the torques, per N m (`mdp.CostReward`)."""


G1_FLIP = EnvConfig(
    num_envs=1,
    dt=0.01,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(mdp.raw_action, device="robot"),  # the motors' torques
    observations={"policy": [Observation(mdp.measurement, device="robot")]},
    components={  # the reference, then each reward's `CostReward`, named like it
        "reference": Reference,
        **{name: Use(mdp.CostReward, term=f"reference.{name}") for name in ("pos", "vel", "quat")},
        "ctrl": Use(mdp.CostReward, term=CTRL),
    },
    rewards={  # body positions relative to the pelvis, the pelvis and velocities, orientations, and torques
        "pos": Reward(mdp.CostReward.cost, weight=-1.0),
        "vel": Reward(mdp.CostReward.cost, weight=-1.0),
        "quat": Reward(mdp.CostReward.cost, weight=-1.0),
        "ctrl": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
