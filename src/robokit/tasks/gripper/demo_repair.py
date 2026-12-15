"""Demo repair: a Panda tracks a noisy MimicGen Square demo, fitting a square nut onto its peg; `DEMO_REPAIR`."""

import functools
import re
import zlib
from typing import Any, Dict

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np

from robokit import mdp
from robokit.assets import fetch
from robokit.costs import ControlCost, GraspCost, StateCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Use
from robokit.sim import SimDriver, build_sim


# demo 0 of MimicGen's robot/square_d0_panda.hdf5 (its MuJoCo XML, 20 Hz sim states and actions) and robosuite's meshes
DEMO = "datasets/mimicgen/square_d0_panda_demo0"
DT, N = 0.002, 25  # sim step; sim steps per 20 Hz demo step


def _upsample(x: np.ndarray) -> np.ndarray:
    """`x` `(T, k)`, one row per demo step, linearly interpolated at every sim step: `((T - 1) * N + 1, k)`."""
    return np.stack([np.interp(np.arange((len(x) - 1) * N + 1) / N, np.arange(len(x)), c) for c in x.T], 1)


@functools.cache
def _load_demo() -> Dict[str, Any]:
    """The demo's scene, its start and its references: the observed (noisy) arm targets and the recorded motion.

    Returns:
        xml: The demo's MuJoCo XML, for a viewer.
        model: Its model, the arm on joint position servos.
        state: The demo's first state: `qpos`, `qvel` and `ctrl`, for `build_sim`'s `data`.
        ctrl_ref: The observed commands `(T, nu)`: recorded joints plus noise, the recorded gripper command.
        qpos_ref: The recorded motion `(T + 1, nq)`, at every sim step.
        nut: The nut's position's address in `qpos`.
        terms: The costs: near the observed commands and joints, the nut on its recorded path, the gripper on it.
    """
    root = fetch([f"{DEMO}/**"]) / DEMO
    demo = np.load(root / "square_d0_panda_demo0.npz")
    states, actions = demo["states"], demo["actions"]

    # --- scene: the demo's own XML ---
    xml = (root / "square_d0_panda_demo0.xml").read_text().replace('file="', f'file="{root}/')
    # no arm self-collisions
    links = re.findall(r'<body name="(robot0_[^"]*)"', xml)
    pairs = "".join(f'<exclude body1="{a}" body2="{b}"/>' for i, a in enumerate(links) for b in links[i + 1 :])
    xml = xml.replace("</mujoco>", f"<contact>{pairs}</contact></mujoco>")
    scene = mujoco.MjSpec.from_string(xml)
    # no air, which gives NaN forces on MuJoCo Warp
    scene.option.timestep, scene.option.density, scene.option.viscosity = DT, 0.0, 0.0
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # no contacts for the round nut parked under the table
    for geom in scene.geoms:
        if geom.parent.name.startswith("RoundNut"):
            geom.contype = geom.conaffinity = 0
    arm = np.array([a.biastype == mujoco.mjtBias.mjBIAS_NONE for a in scene.actuators])  # the gripper's are servos
    # turn the arm's torque motors into joint position servos
    for actuator in [a for a, is_arm in zip(scene.actuators, arm) if is_arm]:
        actuator.gainprm[0], actuator.biasprm[:3] = 2000.0, [0.0, -2000.0, -200.0]
        actuator.biastype, actuator.ctrllimited = mujoco.mjtBias.mjBIAS_AFFINE, mujoco.mjtLimited.mjLIMITED_FALSE
    model = scene.compile()
    joints = model.actuator_trnid[:, 0]
    nut = model.body("SquareNut_main").id
    adr, dof = model.jnt_qposadr[model.body_jntadr[nut]], model.jnt_dofadr[model.body_jntadr[nut]]
    qpos_demo, qvel_demo = states[:, 1 : 1 + model.nq], states[:, 1 + model.nq :]

    # --- the observed demonstration: recorded joints plus noise as arm targets, the recorded gripper command ---
    q = qpos_demo[:, model.jnt_qposadr[joints]]
    rng = np.random.default_rng(zlib.crc32(b"square_d0_panda_demo0_noise2"))  # the benchmark's draw for this demo
    knots = rng.normal(0.0, 0.05, (int((len(q) - 1) * N * DT / 0.5) + 2, arm.sum()))  # a knot every 0.5 s
    t = np.arange(len(q)) * N * DT / 0.5
    q[:, arm] += np.stack([np.interp(t, np.arange(len(knots)), k) for k in knots.T], 1)
    lo, hi = model.actuator_ctrlrange.T
    closed = np.where(np.abs(hi - q[0]) > np.abs(lo - q[0]), hi, lo)
    command = np.where(actions[:, -1:] > 0, closed, np.where(closed == hi, lo, hi))
    ctrl_ref = np.repeat(np.where(arm, q[1:], command[:-1]), N, axis=0)  # each target held over its demo step
    qpos_ref, qvel_ref = _upsample(qpos_demo), _upsample(qvel_demo)
    qpos_ref[:, adr + 3 : adr + 7] /= np.linalg.norm(qpos_ref[:, adr + 3 : adr + 7], axis=1, keepdims=True)
    observed = qpos_ref.copy()
    observed[:, model.jnt_qposadr[joints[arm]]] = _upsample(q[:, arm])  # what the joint pull follows
    state = {"qpos": qpos_demo[0], "qvel": qvel_demo[0], "ctrl": ctrl_ref[0]}

    # --- costs: track the nut from the first close and the gripper's offset from the nut around the grasp ---
    shut = np.flatnonzero(actions[:, -1] > 0)
    close, release = shut[0] * N, np.flatnonzero((np.arange(len(actions)) > shut[0]) & (actions[:, -1] <= 0))[0] * N
    # pull weakly toward the observed joints
    weight = np.zeros((len(qpos_ref), model.nv))
    weight[:, model.jnt_dofadr[joints[arm]]] = 0.03
    weight[close:, dof : dof + 3], weight[close:, dof + 3 : dof + 6] = 1.0, 0.1  # per m and per rad
    gripper, kin = model.site_bodyid[model.site("gripper0_grip_site").id], build_sim(model, "mujoco", 1, cpu_state=True)
    offset = np.zeros((len(qpos_demo), 3))  # the demo's gripper relative to the nut, in world coordinates
    for i, row in enumerate(qpos_demo):
        kin.data.qpos.assign(row[None])
        kin.kinematics()
        xpos = kin.data.xpos.numpy()[0]
        offset[i] = xpos[gripper] - xpos[nut]
    steps = np.arange(len(qpos_ref))
    on, carrying = (steps >= close - 0.5 / DT) & (steps <= release), (steps >= close) & (steps <= release)
    terms = {
        "ctrl": ControlCost(0.03, ctrl_ref, norm=True),
        "joints": StateCost(observed, qvel_ref, weight, pose_tolerance=0.005),
        "grasp": GraspCost(
            gripper, nut, _upsample(offset), on * 1.0, tolerance=0.005 * (1 + carrying), object_frame=False
        ),
    }
    return {"xml": xml, "model": model, "state": state, "ctrl_ref": ctrl_ref, "qpos_ref": qpos_ref, "nut": adr,
            "terms": terms}  # fmt: skip


def build_scene() -> Scene:
    """The demo's scene at its first state."""
    demo = _load_demo()
    return Scene(demo["model"], data=demo["state"], nconmax=400, njmax=2000)


class Demo(Component):
    """The demo; the observed commands as the action's reference (`ctrl_ref`), and the costs."""

    def __init__(self, env: Env):
        self.demo = _load_demo()
        """The demo: its `xml`, `model`, first `state`, `ctrl_ref`, `qpos_ref`, `nut` address and `terms`."""
        self.ctrl_ref: np.ndarray = self.demo["ctrl_ref"]
        """The observed commands `(T, nu)`, the action's reference."""
        self.ctrl: ControlCost = self.demo["terms"]["ctrl"]
        self.joints: StateCost = self.demo["terms"]["joints"]
        self.grasp: GraspCost = self.demo["terms"]["grasp"]


DEMO_REPAIR = EnvConfig(
    num_envs=1,
    dt=DT,
    scene=build_scene,
    devices={"panda": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="panda"),  # offsets from the observed commands
    observations={"policy": [Observation(mdp.measurement, device="panda")]},
    components={
        "demo": Demo,
        "action": Use(mdp.ReferenceTarget, ref="demo.ctrl_ref"),
        **{name: Use(mdp.CostReward, term=f"demo.{name}") for name in ("ctrl", "joints", "grasp")},
    },
    rewards={name: Reward(mdp.CostReward.cost, weight=-1.0) for name in ("ctrl", "joints", "grasp")},
    resets={"start": Reset(mdp.reset_sim)},  # back to the demo's first state
)
