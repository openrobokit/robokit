"""Keep the floating pelvis of the original 37-joint G1 at standing height."""

from math import cos, sin
from pathlib import Path
from typing import Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import trimesh

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SimDriver, mjcf_scene


JOINTS = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "torso_joint",
    *(
        f"{side}_{part}_joint"
        for part in (
            "hip_roll", "shoulder_pitch", "hip_yaw", "shoulder_roll", "knee", "shoulder_yaw",
            "ankle_pitch", "elbow_pitch", "ankle_roll", "elbow_roll",
        )
        for side in ("left", "right")
    ),
    *(f"{side}_{part}_joint" for side in ("left", "right") for part in ("zero", "three", "five")),
    *(f"{side}_{part}_joint" for side in ("left", "right") for part in ("one", "four", "six")),
    "left_two_joint", "right_two_joint",
)  # fmt: skip
_REST = {
    f"{side}_{part}_joint": angle * (sign if mirrored else 1)
    for side, sign in (("left", 1), ("right", -1))
    for part, angle, mirrored in (
        ("shoulder_roll", 0.2, True), ("elbow_pitch", 0.9, False), ("one", 0.1, True),
        ("two", 0.92, True), ("three", -0.77, True), ("four", -0.92, True),
        ("five", -0.77, True), ("six", -0.92, True),
    )
}  # fmt: skip


def _link(
    spec: mujoco.MjSpec,
    prefix: str,
    mesh_dir: Path,
    parent: mujoco.MjsBody,
    name: str,
    mesh_name: str,
    pos: tuple,
    tilt: Tuple[float, float],
    axis: int,
    limits: tuple,
    mass: float,
    com: tuple,
    inertia: tuple,
) -> mujoco.MjsBody:
    roll, pitch = (0.5 * component for component in tilt)
    q_wxyz = (cos(roll) * cos(pitch), sin(roll) * cos(pitch), cos(roll) * sin(pitch), -sin(roll) * sin(pitch))
    body = parent.add_body(
        name=f"{prefix}{name}_link",
        pos=pos,
        quat=q_wxyz,
        mass=mass,
        ipos=com,
        inertia=inertia,
        explicitinertial=True,
    )
    if axis >= 0:
        body.add_joint(name=f"{prefix}{name}_joint", axis=np.eye(3)[axis], range=limits)
    mesh = spec.add_mesh(name=f"{prefix}{mesh_name}", file=str(mesh_dir / f"{mesh_name}.STL"))
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, contype=0, conaffinity=0, rgba=(0.6, 0.64, 0.68, 1)
    )
    return body


def build_spec(*, prefix: str = "", standing: bool = True) -> mujoco.MjSpec:
    """Assemble the 37-hinge G1, with standing contacts and controls when requested."""
    from robokit.assets.robots.humanoids.unitree_g1 import URDF_PATH

    mesh_dir = URDF_PATH.parent / "meshes"
    spec = mjcf_scene.build_scene_spec(timestep=0.01, floor=standing)
    spec.compiler.degree = False
    if standing:
        spec.geom("floor").friction = (0.3, 0.005, 0.0001)
        spec.worldbody.add_camera(name="overview", pos=(1.25, 1.15, 1.45), xyaxes=(-0.68, 0.74, 0, -0.3, -0.28, 0.9))

    level = (0.0, 0.0)
    origin = (0.0, 0.0, 0.0)
    root = _link(
        spec,
        prefix,
        mesh_dir,
        spec.worldbody,
        "pelvis",
        "pelvis",
        (0, 0, 0.755),
        level,
        -1,
        (),
        2.86,
        (0, 0, -0.07605),
        (0.00791, 0.00698, 0.00594),
    )
    root.add_freejoint(name=f"{prefix}root")
    torso = _link(
        spec,
        prefix,
        mesh_dir,
        root,
        "torso",
        "torso_link",
        origin,
        level,
        2,
        (-2.618, 2.618),
        6.34,
        (0.002, 0.0027, 0.1694),
        (0.0436, 0.0334, 0.0604),
    )
    _link(
        spec,
        prefix,
        mesh_dir,
        torso,
        "head",
        "head_link",
        origin,
        level,
        -1,
        (),
        1.18,
        (0.0014, 0.0003, 0.4203),
        (0.0055, 0.0055, 0.00162),
    )
    for side, sign in (("left", 1), ("right", -1)):
        leg = root
        for part, pos, pitch, axis, limits, mass, com, inertia in (
            (
                "hip_pitch",
                (0, 0.06445, -0.1027),
                -0.34907,
                1,
                (-2.35, 3.05),
                1.299,
                (0.002, 0.0494, -0.0009),
                (0.00139, 0.00087, 0.00096),
            ),
            (
                "hip_roll",
                (0, 0.05230, 0),
                0,
                0,
                ((-0.26, 2.53) if sign > 0 else (-2.53, 0.26)),
                1.446,
                (0.0248, -0.0010, -0.0863),
                (0.00227, 0.00230, 0.00160),
            ),
            (
                "hip_yaw",
                (0.01966, -0.001214, -0.12410),
                0,
                2,
                (-2.75, 2.75),
                2.052,
                (-0.0536, -0.0115, -0.1407),
                (0.00873, 0.01137, 0.00428),
            ),
            (
                "knee",
                (-0.07829, -0.001734, -0.17723),
                0.50960,
                1,
                (-0.33489, 2.5449),
                2.252,
                (0.0055, 0.0065, -0.1166),
                (0.01244, 0.01267, 0.00199),
            ),
            (
                "ankle_pitch",
                (0, 0.004069, -0.30007),
                -0.16053,
                1,
                (-0.68, 0.73),
                0.074,
                (-0.0073, 0, 0.0111),
                (0.0000084, 0.0000189, 0.0000126),
            ),
            (
                "ankle_roll",
                (0, 0, -0.017558),
                0,
                0,
                (-0.2618, 0.2618),
                0.391,
                (0.0248, 0, -0.0125),
                (0.00102, 0.00110, 0.00020),
            ),
        ):
            leg = _link(
                spec,
                prefix,
                mesh_dir,
                leg,
                f"{side}_{part}",
                f"{side}_{part}_link",
                (pos[0], sign * pos[1], pos[2]),
                (0, pitch),
                axis,
                limits,
                mass,
                (com[0], sign * com[1], com[2]),
                inertia,
            )
            if standing and part == "knee":
                leg.add_geom(
                    name=f"{prefix}{side}_shin_contact",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=(0.007, sign * 0.005, -0.15),
                    size=(0.015, 0.075, 0),
                    friction=(0.3, 0.005, 0.0001),
                    rgba=(0.2, 0.2, 0.2, 0),
                )

        if standing:
            source = trimesh.load_mesh(mesh_dir / f"{side}_ankle_roll_link.STL")
            for i, part in enumerate(source.split(only_watertight=False)):
                points = part.vertices * (0.9613, 0.8860, 1.0329) + (-0.00107, 0, 0.00125)
                name = f"{prefix}{side}_foot_contact_{i}"
                spec.add_mesh(name=name, uservert=points.flatten())
                leg.add_geom(
                    name=name,
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=name,
                    friction=(0.3, 0.005, 0.0001),
                    rgba=(0.2, 0.2, 0.2, 0),
                )

        arm = torso
        for part, mesh_part, pos, roll, axis, limits, mass, com, inertia in (
            (
                "shoulder_pitch",
                "shoulder_pitch",
                (-0.0025, 0.10396, 0.25928),
                0.27925,
                1,
                (-2.9671, 2.7925),
                0.713,
                (-0.0014, 0.0488, 0.0013),
                (0.00042, 0.00044, 0.00046),
            ),
            (
                "shoulder_roll",
                "shoulder_roll",
                (0, 0.052, 0),
                -0.27925,
                0,
                ((-1.5882, 2.2515) if sign > 0 else (-2.2515, 1.5882)),
                0.642,
                (-0.0034, 0.0070, -0.0646),
                (0.00061, 0.00068, 0.00038),
            ),
            (
                "shoulder_yaw",
                "shoulder_yaw",
                (-0.00354, 0.0062424, -0.1032),
                0,
                2,
                (-2.618, 2.618),
                0.713,
                (0.0004, -0.0044, -0.0724),
                (0.00096, 0.00098, 0.00038),
            ),
            (
                "elbow_pitch",
                "elbow",
                (0, 0.00189, -0.0855),
                0,
                1,
                (-0.2268, 3.4208),
                0.601,
                (0.0645, 0.0029, 0),
                (0.000254, 0.000471, 0.000495),
            ),
            (
                "elbow_roll",
                "wrist_roll",
                (0.100, 0, 0),
                0,
                0,
                (-2.0943, 2.0943),
                0.227,
                (0.0818, 0.00145, 0.001),
                (0.000108, 0.000968, 0.000978),
            ),
        ):
            arm = _link(
                spec,
                prefix,
                mesh_dir,
                arm,
                f"{side}_{part}",
                f"{side}_{mesh_part}_link",
                (pos[0], sign * pos[1], pos[2]),
                (sign * roll, 0),
                axis,
                limits,
                mass,
                (com[0], sign * com[1], com[2]),
                inertia,
            )
        palm = _link(
            spec,
            prefix,
            mesh_dir,
            arm,
            f"{side}_palm",
            f"{side}_hand_palm_link",
            (0.12, 0, 0),
            level,
            -1,
            (),
            0.2813,
            (0.0558, sign * 0.0015, -0.0003),
            (0.00018, 0.00031, 0.00019),
        )
        fingers = {"palm": palm}
        for part, parent, mesh_part, pos, axis, limits, mass, com, inertia in (
            (
                "zero",
                "palm",
                "thumb_0",
                (0.050, 0, 0),
                1,
                (-0.523598, 0.523598),
                0.051,
                (-0.0260, -0.0088, 0),
                (0.0000046, 0.0000072, 0.0000087),
            ),
            (
                "one",
                "zero",
                "thumb_1",
                (-0.026525, -0.0188, -0.00005),
                2,
                (-1, 1.2),
                0.0478,
                (-0.0018, -0.0327, -0.0002),
                (0.0000078, 0.0000037, 0.0000080),
            ),
            (
                "two",
                "one",
                "thumb_2",
                (0, -0.0431, 0),
                2,
                (0, 1.84),
                0.0139,
                (-0.0014, -0.0238, -0.0001),
                (0.0000020, 0.0000009, 0.0000026),
            ),
            (
                "three",
                "palm",
                "middle_0" if sign > 0 else "index_0",
                (0.085, 0.004, 0.02395),
                2,
                (-1.84, 0.3),
                0.0489,
                (0.0363, -0.0016, 0.0003),
                (0.0000038, 0.0000086, 0.0000089),
            ),
            (
                "four",
                "three",
                "middle_1" if sign > 0 else "index_1",
                (0.0471, -0.0036, 0),
                2,
                (-1.84, 0),
                0.0139,
                (0.0238, 0.0014, 0.0001),
                (0.0000009, 0.0000020, 0.0000026),
            ),
            (
                "five",
                "palm",
                "index_0" if sign > 0 else "middle_0",
                (0.085, 0.004, -0.02395),
                2,
                (-1.84, 0.3),
                0.0489,
                (0.0363, -0.0016, 0.0003),
                (0.0000038, 0.0000086, 0.0000089),
            ),
            (
                "six",
                "five",
                "index_1" if sign > 0 else "middle_1",
                (0.0471, -0.0036, 0),
                2,
                (-1.84, 0),
                0.0139,
                (0.0238, 0.0014, 0.0001),
                (0.0000009, 0.0000020, 0.0000026),
            ),
        ):
            bounds = limits if sign > 0 else (-limits[1], -limits[0])
            fingers[part] = _link(
                spec,
                prefix,
                mesh_dir,
                fingers[parent],
                f"{side}_{part}",
                f"{side}_hand_{mesh_part}_link",
                (pos[0], sign * pos[1], pos[2]),
                level,
                axis,
                bounds,
                mass,
                (com[0], sign * com[1], com[2]),
                inertia,
            )

    if standing:
        for name in JOINTS:
            actuator = spec.add_actuator(
                name=f"{prefix}{name}", target=f"{prefix}{name}", trntype=mujoco.mjtTrn.mjTRN_JOINT
            )
            actuator.set_to_position(kp=50, kv=1)
            actuator.ctrlrange = spec.joint(f"{prefix}{name}").range
            spec.joint(f"{prefix}{name}").armature = 0.005  # kp dt^2: MuJoCo's explicit stiffness stays stable
            actuator.forcerange = (-100, 100)
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build G1 with absolute position drives in breadth-first joint order."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, step_refresh=True, njmax=288)


class Joints(Component):
    """The driven joints' qpos and qvel addresses, in breadth-first order, and their rest angles."""

    def __init__(self, env: Env):
        mjm, q = env.sim.mjm, env.sim.data.torch.qpos
        self.q_adr = torch.tensor([int(mjm.joint(name).qposadr[0]) for name in JOINTS], device=q.device)
        self.qd_adr = torch.tensor([int(mjm.joint(name).dofadr[0]) for name in JOINTS], device=q.device)
        self.home = q.new_tensor([_REST.get(name, 0.0) for name in JOINTS])

    def observe(self, env: Env) -> torch.Tensor:
        """Read joint positions and rates in command order."""
        data = env.sim.data.torch
        return mdp.pack_observation(env.num_envs, data.qpos[:, self.q_adr], data.qvel[:, self.qd_adr])


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    joints = env.component(Joints)
    q[:, joints.q_adr] = joints.home + q[:, 7:].normal_(std=0.05, generator=rng)
    return q


def standing(env: Env) -> torch.Tensor:
    """Check whether the pelvis height is within the standing interval."""
    z = env.sim.data.torch.qpos[:, 2]
    return (z > 0.5) & (z < 1.0)


def fell(env: Env) -> torch.Tensor:
    """The pelvis left the standing interval."""
    return ~standing(env)


G1_STAND = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=build_scene,
    devices={"drives": SimDriver},
    actions=Action(mdp.raw_action, device="drives"),
    observations={
        "policy": [Observation(Joints.observe, pure=True)],
        "critic": [Observation(Joints.observe, pure=True)],
    },
    rewards={"standing": Reward(standing, weight=20)},
    terminations={"timeout": Termination.after_steps(1000), "fell": Termination(fell)},
    components={"joints": Joints, "joint_state": Use(mdp.SampleJointState, positions=_positions)},
    resets={"joint_state": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
)
