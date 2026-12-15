"""Tabletop cube lift with procedural arm models and optional wrist-camera observations."""

from dataclasses import dataclass, replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import (
    Action,
    Build,
    Component,
    Env,
    EnvConfig,
    Event,
    Observation,
    Reset,
    Reward,
    Scene,
    Termination,
    Use,
)
from robokit.sim import RenderConfig, SimDriver, mjcf_scene
from robokit.tasks.gripper.lift import Target
from robokit.xform.utils import quaternion_to_matrix


@dataclass(frozen=True)
class Arm:
    """A table-mounted position-controlled arm with capsule link masses and a physical gripper."""

    segments: Tuple[Tuple[float, float, float], ...]
    home: Tuple[float, ...]
    scale: Tuple[float, ...]
    limits: Tuple[Tuple[float, float], ...]
    height: float
    cube_half_size: float
    hinged_gripper: bool


ARMS = {
    "so101": Arm(
        segments=((0, 0, 0.07), (0.08, 0, 0.06), (0.11, 0, -0.005), (0.052, 0, -0.03), (0.035, 0, -0.02)),
        home=(-0.192, -0.262, 0.253, 1.13, 0.0793, 0.8),
        scale=(0.146, 0.139, 0.151, 0.165, 0.168, 0.33),
        limits=((-3.14, 3.14), (-1.74, 1.74), (-0.17, 2.79), (-1.65, 1.65), (-2.79, 2.79), (-0.17, 1.65)),
        height=0.0,
        cube_half_size=0.018,
        hinged_gripper=True,
    ),
    "trossen": Arm(
        segments=(
            (0, 0, 0.075),
            (0.09, 0, 0.085),
            (0.047, 0, -0.025),
            (0.033, 0, -0.05),
            (0.02, 0, -0.02),
            (0.024, 0, -0.012),
        ),
        home=(0.0, 0.785, 1.25, -1.25, 0.0, 0.0, 0.044),
        scale=(0.5, 0.85, 0.5, 0.5, 0.8, 0.8, 0.022),
        limits=((-3.05, 3.05), (0, 3.14), (0, 2.35), (-1.57, 1.57), (-1.57, 1.57), (-3.14, 3.14), (0, 0.044)),
        height=0.75,
        cube_half_size=0.025,
        hinged_gripper=False,
    ),
}


def build_scene(arm: str, camera: bool = False) -> Scene:
    """Arm `ARMS[arm]` (entity `arm`, named in custom text `arm`), a table, a free cube, an optional wrist camera."""
    spec = mjcf_scene.build_scene_spec(floor=False)
    spec.add_text(name="arm", data=arm)
    cfg = ARMS[arm]
    spec.compiler.degree = False
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.2, 0, cfg.height - 0.02),
        size=(0.6, 0.5, 0.02),
        rgba=(0.42, 0.46, 0.49, 1),
    )
    axes = ((0, 0, 1), (0, 1, 0), (0, 1, 0), (0, 1, 0), (1, 0, 0), (1, 0, 0))
    body, offset = spec.worldbody, (0, 0, cfg.height + 0.025)
    for i, (segment, axis) in enumerate(zip(cfg.segments, axes)):
        body = body.add_body(name=f"arm/link_{i}", pos=offset)
        joint = body.add_joint(
            name=f"arm/joint_{i}", axis=axis, ref=cfg.home[i], range=cfg.limits[i], armature=0.025, damping=0.03
        )
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=(0, 0, 0, *segment),
            size=(0.017, 0, 0),
            mass=0.20 if cfg.hinged_gripper else 0.45,
            contype=0,
            conaffinity=0,
            rgba=(0.20, 0.26, 0.37, 1),
        )
        actuator = spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=cfg.limits[i],
            forcerange=(-3, 3) if cfg.hinged_gripper else (-20, 20),
        )
        actuator.set_to_position(kp=240 if cfg.hinged_gripper else 75, kv=20 if cfg.hinged_gripper else 8)
        offset = segment

    palm = body.add_body(name="arm/palm", pos=offset)
    palm.add_geom(size=(0.014, 0, 0), mass=0.06, contype=0, conaffinity=0, rgba=(0.14, 0.17, 0.21, 1))
    palm.add_site(name="arm/grasp", pos=(0, 0, -0.05), size=(0.005, 0, 0), group=3)
    for i, side in enumerate((-1, 1)):
        finger = palm.add_body(name=f"arm/finger_{i}", pos=(0, side * 0.017, 0))
        if not cfg.hinged_gripper:
            finger.add_joint(
                name=f"arm/jaw_{i}",
                axis=(0, side, 0),
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                ref=0.024,
                range=cfg.limits[-1],
                armature=0.01,
                damping=0.2,
            )
        elif i == 0:
            finger.add_joint(
                name="arm/jaw_0", axis=(-1, 0, 0), ref=0.15, range=cfg.limits[-1], armature=0.04, damping=0.2
            )
        geom = finger.add_geom(
            name=f"finger_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.009, 0.005, 0.023),
            pos=(0, 0, -0.034),
            mass=0.03,
            friction=(1.2, 0.015, 0.002),
            condim=4,
            rgba=(0.12, 0.14, 0.16, 1),
        )
        obj = (mujoco.mjtObj.mjOBJ_GEOM, geom.name)
        mjcf_scene.build_contact_sensor(spec, f"table_contact_{i}_found", obj, (mujoco.mjtObj.mjOBJ_GEOM, "table"))
    if not cfg.hinged_gripper:
        coupling = spec.add_equality(
            type=mujoco.mjtEq.mjEQ_JOINT,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            name1="arm/jaw_1",
            name2="arm/jaw_0",
        )
        coupling.data[:2] = [0, 1]
    grip = spec.add_actuator(
        name="arm/jaw",
        target="arm/jaw_0",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrlrange=cfg.limits[-1],
        forcerange=(-3, 3) if cfg.hinged_gripper else (-35, 35),
    )
    grip.set_to_position(kp=220 if cfg.hinged_gripper else 340, kv=10 if cfg.hinged_gripper else 3)
    if camera:
        palm.add_camera(name="wrist", pos=(0.02, -0.008, 0.014), xyaxes=(0, -1, 0, 0.94, 0, 0.35), fovy=65)

    half = cfg.cube_half_size
    cube_home = (0.25, 0, cfg.height + half)
    cube = spec.worldbody.add_body(name="cube", pos=cube_home)
    cube.add_freejoint(name="cube")
    cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(half,) * 3, mass=0.04, rgba=(0.95, 0.25, 0.05, 1))
    joints = cfg.home if cfg.hinged_gripper else (*cfg.home, cfg.home[-1])
    spec.add_key(name="home", qpos=[*joints, *cube_home, 1, 0, 0, 0], ctrl=cfg.home)
    return Scene(spec, torch_stream=True, key="home", nconmax=32, njmax=128, step_refresh=True)


class JointCommand(Component):
    """Clip position targets for all servos, with optional smoothed relative position commands."""

    def __init__(self, env: Env, delta: bool = False):
        mjm, self.delta = env.sim.mjm, delta
        self.arm = arm = ARMS[env.sim.text("arm")]
        """The arm, as the scene's MJCF names it."""
        self.robot = env.sim.entity("arm", 0.9)
        """The arm's entity, 90% of each joint's range its soft limits."""
        self.joints = len(arm.segments)
        """The arm's links, before the gripper's joints."""
        site = mjm.site("arm/grasp").id
        self.R_world_gripper_home = quaternion_to_matrix(env.sim.data.torch.site_xquat[0, site])
        self.low, self.high = torch.tensor(arm.limits, device=env.device).T
        self.home = torch.tensor(arm.home, device=env.device)
        self.scale = torch.tensor((0.05,) * 5 + (0.25,) if delta else arm.scale, device=env.device)
        if not arm.hinged_gripper:
            self.home[-1] = 0.022

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The servos' position targets: `Action(JointCommand.targets, device=...)`."""
        ctrl = env.sim.data.torch.ctrl
        if self.delta:
            return (ctrl + 0.5 * self.scale * (action + env.last_action)).clamp(self.low, self.high)
        return (self.home + self.scale * action).clamp(self.low, self.high)


class CubeTarget(Target):
    """Lift's `Target`, with the cube-pick state and reward that read it."""

    def state(self, env: Env, visual: bool = False, privileged: bool = False) -> torch.Tensor:
        """Joint state, task offsets or wrist pose and local goal, and the last action."""
        command, data = env.component(JointCommand), env.sim.data.torch
        robot, arm, n = command.robot.data, command.arm, command.joints
        gripper = data.site_xpos[:, self.site]
        cube = self.cubes[0].data.root_link_pos_w
        goal = self.target
        q = robot.joint_pos - robot.default_joint_pos
        qd = robot.joint_vel
        joints = (q, qd) if arm.hinged_gripper else (q[:, :n], qd[:, :n], q[:, n:], qd[:, n:])
        offsets = (cube - gripper, goal - cube)
        if visual:
            R_world_gripper = quaternion_to_matrix(data.site_xquat[:, self.site])
            local = (R_world_gripper.transpose(1, 2) @ (goal - gripper).unsqueeze(-1)).squeeze(-1)
            frame = (gripper, R_world_gripper.flatten(1), local)
            if privileged:
                return torch.cat((*joints, *offsets, env.action, *frame), dim=1)
            return torch.cat((*joints, *frame, env.action), dim=1)
        return torch.cat((*joints, *offsets, env.action), dim=1)

    def reward(self, env: Env) -> torch.Tensor:
        """Reach and grasp, lift toward the target, and penalize unsafe joint motion and table contact."""
        command = env.component(JointCommand)
        arm = command.arm
        robot = command.robot.data
        cube = self.cubes[0].data.root_link_pos_w
        goal = self.target
        data = env.sim.data.torch
        site = self.site
        n = command.joints
        distance = (cube - data.site_xpos[:, site]).square().sum(1)
        dist_goal = (goal - cube).square().sum(1)
        table = arm.height + (0.018 if arm.hinged_gripper else 0.020)
        lift = ((cube[:, 2] - table) / (goal[:, 2] - table)).clamp(0, 1)
        jaw = robot.joint_pos[:, n]
        closed = (0.8 - jaw) / 0.65 if arm.hinged_gripper else (0.044 - jaw) / 0.020
        reach = torch.exp(-distance / (0.05 if arm.hinged_gripper else 0.1) ** 2)
        close = torch.exp(-distance / 0.025**2) * closed.clamp(0, 1)
        success = (dist_goal < 0.05**2) & (cube[:, 2] > arm.height + 0.04)
        nominal = torch.exp(-(robot.joint_pos[:, :n] - robot.default_joint_pos[:n]).square().sum(1))
        R_world_gripper = quaternion_to_matrix(data.site_xquat[:, site])
        orientation = torch.exp(-(R_world_gripper - command.R_world_gripper_home).square().sum((1, 2)) / 0.5**2)
        n += int(arm.hinged_gripper)
        low, high = robot.soft_joint_pos_limits[:n].T
        q = robot.joint_pos[:, :n]
        joint_limits = ((low - q).clamp_min(0) + (q - high).clamp_min(0)).sum(1)
        speed_limits = (robot.joint_vel[:, :n].abs() - 0.4).clamp_min(0).square().sum(1)
        safety = 0.02 * mdp.action_rate_l2(env) + 0.015 * speed_limits + 10 * joint_limits
        return (
            reach
            + 1.5 * close
            + 3 * lift
            + 3 * (cube[:, 2] > table) * torch.exp(-dist_goal / 0.08**2)
            + 2 * success
            + 0.05 * (nominal + orientation)
            - safety
            - mdp.contact(env, sensor="table_contact").float()
        )


def wrist_rgb(env: Env, size: int) -> torch.Tensor:
    """The wrist camera in channels-first RGB, downsampled and scaled to [0, 1]."""
    image = mdp.rgb(env).permute(0, 3, 1, 2).float().div_(255)
    return torch.nn.functional.interpolate(image, size=(size, size), mode="area")


SO101_CUBE_PICK = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=Build(build_scene, arm="so101"),
    devices={"arm": SimDriver},
    actions=Action(JointCommand.targets, device="arm"),
    observations={
        "policy": [Observation(CubeTarget.state)],
        "critic": [Observation(CubeTarget.state, privileged=True)],
    },
    components={
        "action": JointCommand,
        "target": Use(
            CubeTarget,
            target=((0.2, 0.3), (-0.1, 0.1), (0.08, 0.20)),
            cube=((0.2, 0.35), (-0.1, 0.1), (ARMS["so101"].height + ARMS["so101"].cube_half_size,) * 2, (-3.14, 3.14)),
            period=(4.0, 7.0),
            site="arm/grasp",
        ),
    },
    rewards={"task": Reward(CubeTarget.reward, weight=1.0)},
    terminations={"diverged": Termination(mdp.diverged), "timeout": Termination.after_steps(1000)},  # 20 s
    resets={
        "arm": Reset(mdp.reset_joints, entity="arm", offset=[0.1] * 6, clamp=True, ctrl=True, soft=0.9),
        "target": Reset(CubeTarget.sample),
    },
    events={"retarget": Event(CubeTarget.retarget)},
)

SO101_CUBE_PICK_RGB = replace(  # the wrist camera, smoothed relative joint commands at 10 Hz
    SO101_CUBE_PICK,
    dt=0.1,
    scene=Build(build_scene, arm="so101", camera=True),
    cameras={"camera": RenderConfig("wrist", (64, 64))},
    actions=Action(JointCommand.targets, device="arm", clip=1.0),
    observations={
        "policy": [Observation(CubeTarget.state, visual=True)],
        "critic": [Observation(CubeTarget.state, privileged=True)],
        "camera": [Observation(wrist_rgb, size=16)],
    },
    components={**SO101_CUBE_PICK.components, "action": Use(JointCommand, delta=True)},
    terminations={**SO101_CUBE_PICK.terminations, "timeout": Termination.after_steps(200)},  # 20 s
)

TROSSEN_CUBE_PICK = replace(
    SO101_CUBE_PICK,
    scene=Build(build_scene, arm="trossen"),
    components={
        "action": JointCommand,
        "target": Use(
            CubeTarget,
            target=((0.10, 0.20), (-0.1, 0.1), (0.85, 1.00)),
            cube=(
                (0.10, 0.25),
                (-0.1, 0.1),
                (ARMS["trossen"].height + ARMS["trossen"].cube_half_size,) * 2,
                (-3.14, 3.14),
            ),
            period=(4.0, 7.0),
            site="arm/grasp",
        ),
    },
    resets={
        **SO101_CUBE_PICK.resets,
        "arm": Reset(mdp.reset_joints, entity="arm", offset=[0.1] * 8, clamp=True, ctrl=True, soft=0.9),
    },
)

TROSSEN_CUBE_PICK_RGB = replace(  # the wrist camera
    TROSSEN_CUBE_PICK,
    scene=Build(build_scene, arm="trossen", camera=True),
    cameras={"camera": RenderConfig("wrist", (32, 32))},
    observations={
        "policy": [Observation(CubeTarget.state, visual=True)],
        "critic": [Observation(CubeTarget.state, visual=True, privileged=True)],
        "camera": [Observation(wrist_rgb, size=32)],
    },
)


__all__ = ["SO101_CUBE_PICK", "SO101_CUBE_PICK_RGB", "TROSSEN_CUBE_PICK", "TROSSEN_CUBE_PICK_RGB"]
