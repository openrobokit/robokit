"""Turn a physically grasped nut onto a right-hand threaded fixture."""

import math

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.tasks.gripper.peg_insert import (
    DT,
    PANDA_ASSEMBLY_HOME,
    Assembly,
    InsertTarget,
    build_assembly_arm,
    observation,
)
from robokit.tasks.gripper.reach import PoseDriver, PoseTarget


PITCH = 0.002
BOLT_TIP = 0.035
START_HEIGHT = 0.029
SECTORS = 16


def _add_thread(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    name: str,
    turns: int,
    start: float,
    root_radius: float,
    crest_radius: float,
    collision_group: int,
):
    """Build a trapezoidal single-start thread from convex sectors whose lead is one pitch per turn."""
    for i in range(turns * SECTORS):
        vertices = []
        for j in (i, i + 1):
            angle = math.tau * j / SECTORS
            z = start + PITCH * j / SECTORS
            for radius, height in ((root_radius, -0.00062), (crest_radius, -0.00010),
                                   (crest_radius, 0.00010), (root_radius, 0.00062)):  # fmt: skip
                vertices.extend((radius * math.cos(angle), radius * math.sin(angle), z + height))
        mesh = f"{name}_{i}"
        spec.add_mesh(name=mesh, uservert=vertices)
        body.add_geom(name=mesh, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, density=0,
                      contype=collision_group, conaffinity=3-collision_group, friction=(0.1, 0.001, 0.0001),
                      solimp=(0.92, 0.99, 0.0001, 0.5, 2), solref=(0.004, 1))  # fmt: skip


def build_scene(wrist_force: bool = False) -> Scene:
    """A free nut, meshed bolt and Panda fingers; PhysX wants `PhysXConfig(contact_offset=0.0005)` for the thread."""
    spec = build_assembly_arm(wrist_force)
    spec.option.timestep = 1 / 960
    spec.option.iterations, spec.option.ls_iterations = 20, 8
    bolt = spec.worldbody.add_body(name="bolt", mocap=True, pos=(0.6, 0, 0.08))
    bolt.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.005), size=(0.014, 0.005, 0),
                  contype=1, conaffinity=2)  # fmt: skip
    bolt.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.0225), size=(0.00695, 0.0125, 0),
                  contype=1, conaffinity=2)  # fmt: skip
    _add_thread(spec, bolt, "external", 6, 0.023, 0.00690, 0.0078, 1)
    nut = spec.worldbody.add_body(
        name="nut", pos=(0.6, 0, 0.11), mass=0.03, ipos=(0, 0, 0.005),
        inertia=(1.8e-6, 1.8e-6, 2.2e-6), explicitinertial=True,
    )  # fmt: skip
    nut.add_freejoint(name="nut")
    _add_thread(spec, nut, "internal", 5, 0.001, 0.0082, 0.00718, 2)
    for i in range(SECTORS):
        vertices = []
        for j in (i, i + 1):
            angle = math.tau * j / SECTORS
            face = (angle - math.pi / 2 + math.pi / 6) % (math.pi / 3) - math.pi / 6
            edge = 0.012 / math.cos(face)
            for radius in (0.0081, edge):
                for height in (0.0, 0.01):
                    vertices.extend((radius * math.cos(angle), radius * math.sin(angle), height))
        mesh = f"nut_wall_{i}"
        spec.add_mesh(name=mesh, uservert=vertices)
        nut.add_geom(name=mesh, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, density=0, contype=2,
                     conaffinity=1, friction=(0.9, 0.01, 0.001), rgba=(0.72, 0.55, 0.32, 1))  # fmt: skip
    spec.add_key(
        name="home", qpos=[*PANDA_ASSEMBLY_HOME, 0.012, 0.012, 0.6, 0, 0.11, 1, 0, 0, 0], ctrl=PANDA_ASSEMBLY_HOME
    )
    return Scene(spec, key="home", njmax=1200, nconmax=384, step_refresh=True)


def reset(env: Env, mask: torch.Tensor, wrist_start: float = 0.0):
    """Start the held nut with six millimeters of bolt overlap and interleaved thread crests."""
    mdp.reset_sim(env, mask)
    parts, data = env.component(Assembly), env.sim.data.torch
    arm, nut, socket = parts.robot, parts.part, parts.socket
    q = arm.data.default_joint_pos.expand_as(arm.data.joint_pos)
    jitter = 0.002 * (2 * torch.rand_like(q[:, :7]) - 1)
    jitter[:, 6] -= wrist_start
    q = torch.cat((q[:, :7] + jitter, q[:, 7:]), dim=1)
    arm.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
    data.ctrl.copy_(torch.where(mask[:, None], q[:, :7], data.ctrl))
    env.sim.kinematics()
    tcp = arm.data.site_pos_w[:, parts.tcp]
    R_world_tip = data.xmat[:, parts.tip]
    angle = torch.atan2(R_world_tip[:, 1, 0], R_world_tip[:, 0, 0]) / 2
    z = torch.zeros_like(angle)
    q_wxyz = torch.stack((angle.cos(), z, z, angle.sin()), dim=1)
    lower_face = tcp + tcp.new_tensor((0.0, 0.0, -0.0024))
    nut.write_root_link_pose_to_sim(torch.cat((lower_face, q_wxyz), dim=1), mask)
    nut.write_root_link_velocity_to_sim(q.new_zeros((env.num_envs, 6)), mask)
    bolt = lower_face - lower_face.new_tensor((0.0, 0.0, START_HEIGHT))
    data.mocap_pos[:, socket] = torch.where(mask[:, None], bolt, data.mocap_pos[:, socket])
    data.mocap_quat[:, socket] = torch.where(mask[:, None], q_wxyz, data.mocap_quat[:, socket])


def threading(env: Env, success_only: bool = False) -> torch.Tensor:
    """Measure downward advance while the free nut remains upright and coaxial."""
    parts, data = env.component(Assembly), env.sim.data.torch
    part = parts.part.root_body
    offset = data.xpos[:, part] - data.mocap_pos[:, parts.socket]
    upright = data.xmat[:, part, 2, 2] > 0.995
    radial = offset[:, :2].norm(dim=1)
    travel = START_HEIGHT - offset[:, 2]
    engaged = upright & (radial < 0.001) & (offset[:, 2] > 0.01)
    success = engaged & (travel >= 0.0011)
    if success_only:
        return success
    return (1 + (200 * radial).square()).reciprocal() + engaged * (travel / PITCH).clamp(0, 2) + success


PANDA_NUT_THREAD = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arm": PoseDriver},
    actions=Action(InsertTarget.targets, device="arm", clip=1),
    components={
        "assembly": Use(Assembly, part="nut", socket="bolt"),
        "ik": PoseTarget,
        "action": Use(InsertTarget, height=BOLT_TIP, clockwise=True),
    },
    observations={
        group: [Observation(observation, critic=group == "critic", height=BOLT_TIP)] for group in ("policy", "critic")
    },
    rewards={"threading": Reward(threading, weight=1 / DT)},
    terminations={"timeout": Termination.after_steps(450)},
    resets={"parts": Reset(reset)},
)
