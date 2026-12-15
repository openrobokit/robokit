"""Quadrupeds reaching a visible ground target and spinning in place."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import RenderConfig, Sim, SimDriver, mjcf_scene


_LEGS = (("FL", "FR", "RL", "RR"), ("LF", "RF", "LH", "RH"))
_JOINTS = (
    tuple(f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in _LEGS[0]),
    tuple(f"{leg}_{joint}" for joint in ("hip_abduction", "hip_flexion", "knee_flexion") for leg in _LEGS[1]),
)
_CONTACTS = (tuple(f"{leg}_thigh" for leg in _LEGS[0]), tuple(f"{leg}_SHANK" for leg in _LEGS[1]))  # touch sensors


@dataclass(frozen=True)
class AnymalProfile:
    """Neutral joint offsets, mass and collision primitives for one ANYmal chassis."""

    hip: Tuple[float, float, float] = (0.25, 0.115, 0.0)
    thigh: Tuple[float, float, float] = (0.0, 0.08, 0.0)
    shank: Tuple[float, float, float] = (0.0, 0.0, -0.28)
    foot: Tuple[float, float, float] = (0.0, 0.0, -0.29)
    calf: Tuple[float, float, float] = (0.0, 0.0, -0.25)
    trunk_halfsize: Tuple[float, float, float] = (0.32, 0.12, 0.08)
    mass: Tuple[float, float, float, float, float] = (27.0, 1.8, 3.0, 1.25, 0.2)
    abduction: Tuple[float, float] = (-42, 42)
    hip_flexion: Tuple[float, float] = (-120, 120)
    knee_flexion: Tuple[float, float] = (-155, 40)
    foot_radius: float = 0.032
    trunk_z: float = 0.0
    rounded_trunk: bool = False
    leg_shells: bool = True
    knee_collider: Optional[Tuple[float, float, float, float, float]] = None
    shin_collider: Optional[Tuple[float, float, float, float, float]] = None


def build_anymal_spec(legs: Tuple[str, ...] = _LEGS[1], profile: Optional[AnymalProfile] = None) -> mujoco.MjSpec:
    """Construct an ANYmal articulation with primitive links and rubber feet."""
    profile = AnymalProfile() if profile is None else profile
    spec = mjcf_scene.procedural_spec("anymal", 0.01)
    world = spec.worldbody
    world.add_light(pos=(0, 0, 3), dir=(0, 0, -1))
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(10, 10, 0.05), material="grid")
    base = world.add_body(name="base", pos=(0, 0, 0.545))
    base.add_freejoint(name="root")
    mass0, mass_hip, mass_thigh, mass_shank, mass_foot = profile.mass
    geom_capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
    color = (0.2, 0.3, 0.4, 1)
    if profile.rounded_trunk:
        x, radius, _ = profile.trunk_halfsize
        end = x - radius
        base.add_geom(type=geom_capsule, size=(radius, 0, 0), fromto=(-end, 0, 0, end, 0, 0),
                      mass=mass0, group=3, rgba=color)  # fmt: skip
    else:
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, 0, profile.trunk_z), size=profile.trunk_halfsize,
                      mass=mass0, group=3, rgba=color)  # fmt: skip
    for leg in legs:
        side = 1 if leg[0] == "L" else -1
        fore = 1 if leg[1] == "F" else -1
        mirror = np.array((fore, side, 1))  # times a vector: the vector in this leg's quadrant
        hip = base.add_body(name=f"{leg}_HIP", pos=mirror * profile.hip, gravcomp=1)
        thigh = hip.add_body(name=f"{leg}_THIGH", pos=mirror * profile.thigh, gravcomp=1)
        shank = thigh.add_body(name=f"{leg}_SHANK", pos=mirror * profile.shank, gravcomp=1)
        abduction = profile.abduction if side > 0 else (-profile.abduction[1], -profile.abduction[0])
        flexion = profile.knee_flexion if fore > 0 else (-profile.knee_flexion[1], -profile.knee_flexion[0])
        links = (
            (hip, "hip_abduction", (1, 0, 0), abduction, 0.052, profile.thigh, mass_hip),
            (thigh, "hip_flexion", (0, 1, 0), profile.hip_flexion, 0.048, profile.shank, mass_thigh),
            (shank, "knee_flexion", (0, 1, 0), flexion, 0.035, profile.calf, mass_shank),
        )
        for link, suffix, axis, limits, radius, end, mass in links:
            name = f"{leg}_{suffix}"
            link.add_joint(
                name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, range=limits,
                limited=mujoco.mjtLimited.mjLIMITED_TRUE, armature=0.02,
            )  # fmt: skip
            link.add_geom(
                type=geom_capsule, fromto=(0, 0, 0, *(mirror * end)), size=(radius, 0, 0), mass=mass, group=3,
                rgba=(0.37, 0.57, 0.6, 1), contype=int(profile.leg_shells), conaffinity=int(profile.leg_shells),
            )  # fmt: skip
            mjcf_scene.motor(spec, name, name)
        for link, dimensions, axis in (
            (thigh, profile.knee_collider, (0, 1, 0)),
            (shank, profile.shin_collider, (0, 0, 1)),
        ):
            if dimensions is not None:
                x, y, z, radius, half_length = dimensions
                center = mirror * (x, y, z)
                lo = tuple(p - d * half_length for p, d in zip(center, axis))
                hi = tuple(p + d * half_length for p, d in zip(center, axis))
                link.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=(*lo, *hi), size=(radius, 0, 0),
                              mass=0, group=3, rgba=color)  # fmt: skip
        shank.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=mirror * profile.foot, size=(profile.foot_radius, 0, 0),
            mass=mass_foot, group=3, friction=(2, 0.005, 0.0001), rgba=(0.16, 0.16, 0.18, 1),
        )  # fmt: skip
    return spec


def build_scene(*, go2: bool, spin: bool = False) -> Scene:
    """Load the robot, set up position drives and contact readings, and place the floor and optional target."""
    if go2:
        from robot_descriptions import go2_mj_description as description

        path = Path(description.MJCF_PATH).parent / "scene.xml"
        spec = mujoco.MjSpec.from_file(str(path))
        spec.meshdir = str(path.parent / "assets")
        gains, contact_bodies = (1000, 100), _CONTACTS[0]
        leg_site = ((0, 0, -0.09), (0.075, 0.07, 0.14))
        base_halfsize = (0.24, 0.10, 0.06)
    else:
        spec = build_anymal_spec()
        gains, contact_bodies = (80, 2), _CONTACTS[1]
        leg_site = ((0, 0, -0.11), (0.05, 0.05, 0.16))
        base_halfsize = (0.33, 0.13, 0.09)

    geom_box = mujoco.mjtGeom.mjGEOM_BOX
    for name in ("base", *contact_bodies):
        pos, size = ((0, 0, 0), base_halfsize) if name == "base" else leg_site
        spec.body(name).add_site(name=name, type=geom_box, pos=pos, size=size, group=5, rgba=(0, 0, 0, 0))
        spec.add_sensor(
            name=name, type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=name,
        )  # fmt: skip
    if spin:
        spec.worldbody.add_camera(name="policy", pos=(-1, 1, 2), xyaxes=(-1, -1, 0, 1.5, -1.5, 2), fovy=90)
    else:
        goal = spec.worldbody.add_body(name="goal", mocap=True, pos=(2.5, 0, 0))
        goal.add_geom(
            name="goal", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.2, 0, 0),
            rgba=(0, 1, 0, 1), contype=0, conaffinity=0,
        )  # fmt: skip
        spec.body("base").add_camera(name="policy", pos=(0.5, 0, 0.1), xyaxes=(0, -1, 0, 0.1, 0, 0.5), fovy=90)
    spec.add_sensor(
        name="base_angular", type=mujoco.mjtSensor.mjSENS_FRAMEANGVEL,
        objtype=mujoco.mjtObj.mjOBJ_XBODY, objname="base",
    )  # fmt: skip
    model = mjcf_scene.compile_with_lighting(spec)
    model.opt.timestep, model.opt.integrator = 0.01, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.actuator_ctrllimited[:] = False
    model.actuator_gear[:, 0] = 1
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_gainprm[:, 0] = gains[0]
    model.actuator_biasprm[:, :3] = (0, -gains[0], -gains[1])
    model.actuator_forcelimited[:] = not go2
    model.actuator_forcerange[:] = (-100, 100)
    model.dof_damping[6:] = 0
    model.dof_frictionloss[6:] = 0
    if go2:  # kp dt^2, not the Go2's 0.01: MuJoCo's explicit stiffness stays stable
        model.dof_armature[6:] = 0.1
    floor = model.geom("floor").id
    model.geom_contype[floor], model.geom_conaffinity[floor] = 1, 0
    for i in range(model.ngeom):
        if i != floor and model.geom_group[i] == 3:
            model.geom_contype[i], model.geom_conaffinity[i] = 0, 1
    return Scene(model, cpu_state=True, step_refresh=True)


class Drives(Component):
    """The robot's (the Go2's joints, else the ANYmal's) drives: their addresses, home and action scale; its pose.

    Attributes:
        height: The base's standing height (m).
        offset: The action's scale (rad).
        spin: Spinning in place, the scene without a goal.
        contact_sensors: The touch sensors whose contact costs.
    """

    def __init__(self, env: Env):
        mjm, qpos = env.sim.mjm, env.sim.data.torch.qpos
        robot = 0 if _JOINTS[0][0] in [mjm.joint(i).name for i in range(mjm.njnt)] else 1  # the Go2, else the ANYmal
        homes = (
            (0.0,) * 4 + (0.9,) * 4 + (-1.8,) * 4,
            (0.03, -0.03, 0.03, -0.03, 0.4, 0.4, -0.4, -0.4, -0.8, -0.8, 0.8, 0.8),
        )
        self.q_adr = torch.tensor([int(mjm.joint(name).qposadr[0]) for name in _JOINTS[robot]], device=qpos.device)
        self.qd_adr = torch.tensor([int(mjm.joint(name).dofadr[0]) for name in _JOINTS[robot]], device=qpos.device)
        self.home = qpos.new_tensor(homes[robot])
        self.height, self.offset = ((0.29, 0.7), (0.545, 0.225))[robot]
        self.spin, self.contact_sensors = mjm.nmocap == 0, _CONTACTS[robot]

    def target(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Offset the present joint positions by the normalized action."""
        return env.sim.data.torch.qpos[:, self.q_adr] + self.offset * action

    def observe(self, env: Env) -> torch.Tensor:
        """Read the joint positions, velocities, and target location for state policies."""
        sim = env.sim
        data = sim.data.torch
        values = (
            data.qpos[:, self.q_adr],
            data.qvel[:, self.qd_adr],
            data.qvel[:, :3],
            sim.get_sensor("base_angular"),
        )
        if not self.spin:
            goal = data.mocap_pos[:, 0, :2]
            values = (*values, reached(env).float(), goal, goal - data.qpos[:, :2])
        return mdp.pack_observation(env.num_envs, *values)

    def score(self, env: Env) -> torch.Tensor:
        """Reward approaching the target or spinning upright with minimal vertical and lateral motion."""
        sim = env.sim
        data = sim.data.torch
        angular = sim.get_sensor("base_angular")
        bad_contact = torch.cat([sim.get_sensor(name) for name in self.contact_sensors], dim=1).amax(dim=1) > 1
        penalty = (
            2 * data.qvel[:, 2].square() + 0.05 * angular[:, :2].square().sum(1) + bad_contact
            + 0.05 * (data.qpos[:, self.q_adr] - self.home).norm(dim=1)
        )  # fmt: skip
        if self.spin:
            return torch.where(fell(env), -50, angular[:, 2] - 0.5 * penalty).float()
        distance = (data.mocap_pos[:, 0, :2] - data.qpos[:, :2]).norm(dim=1)
        return torch.where(fell(env), 0, (3 - 2 * distance.tanh() - penalty) / 3).float()


def stand(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """The reset's joint positions: the base upright at its standing height, the joints at home."""
    drives = env.component(Drives)
    q[:, 2], q[:, 3], q[:, 6] = drives.height, 1, 0
    q[:, drives.q_adr] = drives.home
    return q


def go2_drives(sim: Sim) -> SimDriver:
    """The Go2's joints, hips first."""
    return SimDriver(sim, _JOINTS[0])


def anymal_drives(sim: Sim) -> SimDriver:
    """The ANYmal's joints, abductions first."""
    return SimDriver(sim, _JOINTS[1])


def reset_goal(env: Env, mask: torch.Tensor):
    """Sample a new target on the ground in front of each selected robot."""
    goal = env.sim.data.torch.mocap_pos[:, 0, :2]
    sample = torch.rand_like(goal)
    sample[:, 0].add_(2)
    sample[:, 1].mul_(2).sub_(1)
    goal.copy_(torch.where(mask[:, None], sample, goal))


def fell(env: Env) -> torch.Tensor:
    """Detect a contact on the robot's base."""
    return env.sim.get_sensor("base")[:, 0] > 1


def reached(env: Env) -> torch.Tensor:
    """Detect that the base is within 35 cm of the target and has not fallen."""
    data = env.sim.data.torch
    return ((data.mocap_pos[:, 0, :2] - data.qpos[:, :2]).norm(dim=1) < 0.35) & ~fell(env)


GO2_REACH = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=Build(build_scene, go2=True),
    devices={"drives": go2_drives},
    actions=Action(Drives.target, device="drives", clip=1.0),
    observations={
        "policy": [Observation(Drives.observe, pure=True)],
        "critic": [Observation(Drives.observe, pure=True)],
    },
    rewards={"task": Reward(Drives.score, weight=20)},
    terminations={"timeout": Termination.after_steps(200), "fell": Termination(fell), "reached": Termination(reached)},
    components={"drives": Drives, "joint_state": Use(mdp.SampleJointState, positions=stand)},
    resets={"joint_state": Reset(mdp.SampleJointState.sample), "goal": Reset(reset_goal)},
    skip_empty_reset=True,
)
ANYMAL_REACH = replace(
    GO2_REACH,
    scene=Build(build_scene, go2=False),
    devices={"drives": anymal_drives},
)
ANYMAL_SPIN = replace(
    ANYMAL_REACH,
    scene=Build(build_scene, go2=False, spin=True),
    terminations={"timeout": GO2_REACH.terminations["timeout"], "fell": Termination(fell)},
    resets={"joint_state": GO2_REACH.resets["joint_state"]},
    reset_kinematics=False,
)

GO2_REACH_RGB = replace(  # the policy sees the camera
    GO2_REACH,
    cameras={"camera": RenderConfig("policy")},
    observations={"policy": [Observation(mdp.rgb)], "critic": [Observation(Drives.observe, pure=True)]},
)
ANYMAL_REACH_RGB = replace(ANYMAL_REACH, cameras=GO2_REACH_RGB.cameras, observations=GO2_REACH_RGB.observations)
ANYMAL_SPIN_RGB = replace(ANYMAL_SPIN, cameras=GO2_REACH_RGB.cameras, observations=GO2_REACH_RGB.observations)
