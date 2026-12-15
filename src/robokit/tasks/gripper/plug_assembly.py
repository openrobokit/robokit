"""Assemble or extract a pregrasped stepped plug using the Panda arm."""

import math
from dataclasses import replace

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
from robokit.xform.warp.torch_wrappers import quaternion_multiply


SOCKET_TOP = 0.0254
CLEAR_HEIGHT = 0.027


def build_scene() -> Scene:
    """Build a chamfered bore and a free plug with a hexagonal grasping cap."""
    spec = build_assembly_arm()
    plug = spec.worldbody.add_body(name="plug", pos=(0.6, 0, 0.085), gravcomp=1)
    plug.add_freejoint(name="plug")
    grip_color = (0.73, 0.58, 0.31, 1)
    plug.add_geom(
        name="shaft", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.018), size=(0.00312, 0.018, 0),
        mass=0.013, contype=2, conaffinity=1, friction=(1.2, 0.01, 0.001), rgba=grip_color,
    )  # fmt: skip
    cap_radius = 0.00520 / math.cos(math.pi / 6)
    cap = [
        coordinate for z in (0.036, 0.043) for angle in (math.pi * i / 3 for i in range(6))
        for coordinate in (cap_radius * math.cos(angle), cap_radius * math.sin(angle), z)
    ]  # fmt: skip
    spec.add_mesh(name="plug_cap", uservert=cap)
    plug.add_geom(
        name="cap", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="plug_cap",
        mass=0.006, contype=2, conaffinity=1, friction=(1.2, 0.01, 0.001), rgba=grip_color,
    )  # fmt: skip
    socket = spec.worldbody.add_body(name="socket", mocap=True, pos=(0.6, 0, 0.045))
    socket.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.001), size=(0.012, 0.001, 0),
                    contype=1, conaffinity=2, rgba=(0.24, 0.34, 0.48, 1))  # fmt: skip
    segments = 20
    for i in range(segments):
        vertices = []
        for j in (i, i + 1):
            angle = math.tau * j / segments
            for z, bore in ((0.002, 0.00364), (0.019, 0.00364), (SOCKET_TOP, 0.0062)):
                for radius in (bore, 0.0128):
                    vertices.extend((radius * math.cos(angle), radius * math.sin(angle), z))
        name = f"socket_wall_{i}"
        spec.add_mesh(name=name, uservert=vertices)
        socket.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
            contype=1, conaffinity=2, friction=(0.24, 0.005, 0.001), rgba=(0.24, 0.34, 0.48, 1),
        )  # fmt: skip
    spec.add_key(name="home", qpos=[*PANDA_ASSEMBLY_HOME, 0.0052, 0.0052, 0.6, 0, 0.085, 1, 0, 0, 0],
                 ctrl=PANDA_ASSEMBLY_HOME)  # fmt: skip
    return Scene(spec, key="home", njmax=192, nconmax=64, step_refresh=True)


def reset(env: Env, mask: torch.Tensor, extract: bool = False):
    """Hold the plug in the fingers either seated or just clear of the bore."""
    mdp.reset_sim(env, mask)
    parts, data = env.component(Assembly), env.sim.data.torch
    robot = parts.robot
    home = robot.data.default_joint_pos.expand_as(robot.data.joint_pos)
    jitter = 0.012 * (2 * torch.rand_like(home[:, :7]) - 1)
    q = torch.cat((home[:, :7] + jitter, home[:, 7:]), dim=1)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
    data.ctrl.copy_(torch.where(mask[:, None], q[:, :7], data.ctrl))
    env.sim.kinematics()
    tcp = robot.data.site_pos_w[:, parts.tcp]
    tip = tcp + 0.039 * data.xmat[:, parts.tip, :, 2]
    q_wxyz = quaternion_multiply(
        data.xquat[:, parts.tip].contiguous(), q.new_tensor((0, -1, 0, 0)).expand(env.num_envs, 4).contiguous()
    )
    parts.part.write_root_link_pose_to_sim(torch.cat((tip, q_wxyz), dim=1), mask)
    parts.part.write_root_link_velocity_to_sim(q.new_zeros((env.num_envs, 6)), mask)
    height = 0.0025 if extract else CLEAR_HEIGHT + 0.004
    offset = 0.006 * (2 * torch.rand_like(tip) - 1)
    offset[:, 2] = -height
    if extract:
        offset[:, :2] = -0.011 * data.xmat[:, parts.tip, :2, 2]
    data.mocap_pos[:, parts.socket] = torch.where(mask[:, None], tip + offset, data.mocap_pos[:, parts.socket])
    parts.noise.copy_(torch.where(mask[:, None], 0.001 * torch.randn_like(tip), parts.noise))


def seated(env: Env, success_only: bool = False) -> torch.Tensor:
    """Reward approach and penetration of the coaxial plug into the socket."""
    parts, data = env.component(Assembly), env.sim.data.torch
    position = data.xpos[:, parts.part.root_body] - data.mocap_pos[:, parts.socket]
    radial = position[:, :2].norm(dim=1)
    height = position[:, 2]
    upright = data.xmat[:, parts.part.root_body, 2, 2] > 0.996
    engaged = (radial < 0.001) & upright
    success = engaged & (height > 0) & (height < 0.006)
    if success_only:
        return success
    return (1 + (150 * radial).square()).reciprocal() + engaged * (1 - height / CLEAR_HEIGHT).clamp(0, 1) + success


PANDA_ASSEMBLE_PLUG = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arm": PoseDriver},
    actions=Action(InsertTarget.targets, device="arm", clip=1),
    components={
        "assembly": Use(Assembly, part="plug"),
        "ik": PoseTarget,
        "action": Use(InsertTarget, height=SOCKET_TOP),
    },
    observations={
        group: [Observation(observation, critic=group == "critic", height=SOCKET_TOP)] for group in ("policy", "critic")
    },
    rewards={"seat": Reward(seated, weight=1 / DT)},
    terminations={"timeout": Termination.after_steps(75)},
    resets={"parts": Reset(reset)},
)
PANDA_EXTRACT_PLUG = replace(PANDA_ASSEMBLE_PLUG, rewards={}, resets={"parts": Reset(reset, extract=True)})
