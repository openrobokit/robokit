"""Pose tracking with relative joint commands on UR10e and Rizon4s simulation arms."""

import math
from dataclasses import replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch
import warp as wp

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
from robokit.sim import SimDriver, mjcf_scene
from robokit.xform.warp.torch_wrappers import quaternion_to_matrix


# Rizon4s inertial properties from the vendor description, using RoboKit's existing Rizon shell.
_RIZON_INERTIA = (
    ("base_link", 3.788, (0.0002, -0.0007, 0.0871), (0.0182, 0.0184, 0.01, 0, 0, 0.0001)),
    ("link1", 3.596, (0.0001, 0.0035, 0.15), (0.0274, 0.0273, 0.0071, 0, 0, 0.0011)),
    ("link2", 2.69, (-0.0003, 0.0361, 0.0998), (0.023, 0.0239, 0.0036, 0, 0, -0.0001)),
    ("link3", 2.354, (-0.0123, -0.0012, 0.1366), (0.0143, 0.0137, 0.004, 0.0001, -0.0015, -0.0005)),
    ("link4", 2.354, (-0.0129, 0.0313, 0.1034), (0.018, 0.0184, 0.003, 0.0001, -0.0016, -0.0012)),
    ("link5", 2.31, (0.0003, 0.0014, 0.1363), (0.0142, 0.0135, 0.0037, 0, 0, 0.0005)),
    ("link6", 2.223, (0.0202, 0.0596, 0.0724), (0.0085, 0.009, 0.0042, 0.0004, 0.0012, 0.0018)),
    ("link7", 1.403, (0, 0.0001, 0.0544), (0.0032, 0.0032, 0.0018, 0, 0, 0)),
)


def build_scene(rizon: bool = False) -> Scene:
    """A fixed-base arm, tip `robot/tool_flange` (Rizon: `robot/flange`), two implicit-fast 120 Hz steps a command."""
    if rizon:
        from robokit.assets.robots.arms import rizon4

        robot = mjcf_scene.build_robot_spec(rizon4.URDF_PATH, prefix="robot/")
        tip = f"robot/{rizon4.MOUNT_LINK_NAME}"
        robot.body(tip).pos = (0, 0, 0.124)
        for name, mass, center, inertia in _RIZON_INERTIA:
            body = robot.body(f"robot/{name}")
            body.mass, body.ipos, body.fullinertia = mass, center, inertia
        home = (0, -0.698, 0, 1.571, 0, 0.698, 0)
        stiffness = (6000, 6000, 4200, 4200, 1500, 1500, 1500)
        damping = (108.5, 108.5, 90.7, 90.7, 54.2, 54.2, 54.2)
        effort = (123, 123, 64, 64, 39, 39, 39)
    else:
        from robot_descriptions import ur10e_mj_description

        robot = mjcf_scene.build_robot_spec(ur10e_mj_description.MJCF_PATH, prefix="robot/")
        tip = "robot/tool_flange"
        cos45 = math.sqrt(0.5)
        robot.body("robot/wrist_3_link").add_body(name=tip, pos=(0, 0.11655, 0), quat=(cos45, -cos45, 0, 0))
        home = (math.pi, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0)
        stiffness = (1320, 1320, 600, 216, 216, 216)
        damping = (72.6636085, 72.6636085, 34.64101615, 29.39387691, 29.39387691, 29.39387691)
        effort = (330, 330, 150, 56, 56, 56)
        for actuator in list(robot.actuators):
            robot.delete(actuator)
    for body in robot.bodies:
        body.gravcomp = 1
    for geom in robot.geoms:
        geom.conaffinity = 0  # Arm links can contact the stand but cannot collide with each other.
    spec = mjcf_scene.build_scene_spec([(robot, (0, 0, 0, 1, 0, 0, 0))], floor=False, timestep=1 / 120)
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=(0, 0, -1.05), size=(0, 0, 0.05))
    spec.worldbody.add_geom(name="stand", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, 0, -0.55), size=(0.3, 0.3, 0.5))
    for joint, kp, kd, limit in zip(spec.joints, stiffness, damping, effort, strict=True):
        joint.armature, joint.frictionloss, joint.damping[0] = 0, 0, 0
        actuator = spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            forcelimited=True,
            forcerange=(-limit, limit),
        )
        actuator.set_to_position(kp=kp, kv=kd)
    spec.add_key(name="home", qpos=home, ctrl=home)
    return Scene(spec, key="home", cpu_state=True, step_refresh="kinematics")


class PoseGoal(Component):
    """Sample goals for body `tip` and track their centers and signed coordinate axes."""

    def __init__(self, env: Env, center: Tuple[float, ...], radius: Tuple[float, ...], tip: str = "robot/tool_flange"):
        self.tip = env.sim.mjm.body(tip).id
        self.pose = torch.zeros(env.num_envs, 7, device=env.device)
        self.center, self.radius = self.pose.new_tensor(center), self.pose.new_tensor(radius)
        axes = 0.45 * torch.eye(3, device=env.device)
        self.offsets = torch.cat((self.pose.new_zeros((1, 3)), axes, -axes))
        self.widths = self.pose.new_tensor((50, 300, 5000))

    def sample(self, env: Env, mask: torch.Tensor):
        """Sample positions and roll, pitch, yaw in the configured ranges."""
        draw = self.center + self.radius * (2 * torch.rand_like(self.pose[:, :6]) - 1)
        c, s = (draw[:, 3:] * 0.5).cos().unbind(1), (draw[:, 3:] * 0.5).sin().unbind(1)
        q_wxyz = torch.stack(
            (
                c[0] * c[1] * c[2] + s[0] * s[1] * s[2],
                s[0] * c[1] * c[2] - c[0] * s[1] * s[2],
                c[0] * s[1] * c[2] + s[0] * c[1] * s[2],
                c[0] * c[1] * s[2] - s[0] * s[1] * c[2],
            ),
            dim=1,
        )
        self.pose.copy_(torch.where(mask[:, None], torch.cat((draw[:, :3], q_wxyz), dim=1), self.pose))

    def advance(self, env: Env):
        """Refresh the goal every four seconds within an episode."""
        self.sample(env, env.steps.remainder(round(4 / env.dt)).eq(0))

    def observe(self, env: Env) -> torch.Tensor:
        """The position and scalar-first quaternion presented to the policy."""
        return self.pose

    def distance(self, env: Env) -> torch.Tensor:
        """The mean distance between seven points on the hand and on the goal."""
        data, tip = env.sim.data.torch, self.tip
        goal_rotation = quaternion_to_matrix(self.pose[:, 3:].contiguous())
        position_error = self.pose[:, :3] - data.xpos[:, tip].float()
        rotation_error = goal_rotation - data.xmat[:, tip].float()
        return (position_error[:, None] + self.offsets @ rotation_error.mT).norm(dim=-1).mean(dim=-1)

    def track(self, env: Env) -> torch.Tensor:
        """Penalize pose error and add three success bonuses at different pose tolerances."""
        distance = self.distance(env)
        decay = (-distance[:, None] * self.widths).exp()
        return (decay / (1 + 1e-4 * decay + decay.square())).sum(dim=-1) - distance


class DriveRandomization(Component):
    """Randomize drive gains and dry friction on the first reset and at least 200 steps apart."""

    def __init__(self, env: Env):
        model = env.sim.model
        self.stiffness = wp.to_torch(model.actuator_gainprm)[..., 0]
        self.bias = wp.to_torch(model.actuator_biasprm)
        self.friction = wp.to_torch(model.dof_frictionloss)
        self.nominal_stiffness, self.nominal_damping = self.stiffness.clone(), self.bias[..., 2].clone()
        self.age = torch.full((env.num_envs, 1), 200, device=env.device)

    def step(self, env: Env):
        self.age.add_(1)

    def sample(self, env: Env, mask: torch.Tensor):
        """Refresh eligible worlds' drives while preserving the existing values in all other worlds."""
        update = mask[:, None] & (self.age >= 200)
        self.age.masked_fill_(update, 0)
        stiffness = self.nominal_stiffness * (0.9 + 0.2 * torch.rand_like(self.stiffness))
        damping = self.nominal_damping * (0.75 + 0.75 * torch.rand_like(self.nominal_damping))
        self.stiffness.copy_(torch.where(update, stiffness, self.stiffness))
        self.bias[..., 1].copy_(-self.stiffness)
        self.bias[..., 2].copy_(torch.where(update, damping, self.bias[..., 2]))
        self.friction.copy_(torch.where(update, 0.1 * torch.rand_like(self.friction), self.friction))


def joint_position(env: Env) -> torch.Tensor:
    """Report joint angles in radians in the robot's absolute joint coordinates."""
    return env.sim.entity("robot").data.joint_pos


def action_energy(env: Env) -> torch.Tensor:
    """Squared commanded action."""
    return env.action.square().sum(dim=1)


UR10E_DEPLOY_REACH = EnvConfig(
    num_envs=4096,
    dt=1 / 60,
    sim_steps=2,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(mdp.relative_target, device="robot", clip=None, scale=0.0625),
    observations={
        "policy": [
            Observation(joint_position, pure=True),
            Observation(mdp.joint_vel, pure=True),
            Observation(PoseGoal.observe, pure=True),
        ]
    },
    components={
        "goal": Use(
            PoseGoal,
            center=(0.8875, -0.225, 0.2, math.pi, 0, -math.pi / 2),
            radius=(0.25, 0.125, 0.1, math.pi / 6, math.pi / 6, 2 * math.pi / 3),
        ),
        "drives": DriveRandomization,
    },
    resets={
        "drives": Reset(DriveRandomization.sample),
        "state": Reset(mdp.reset_sim),
        "joints": Reset(mdp.reset_joints, offset=(0.125,) * 6),
        "goal": Reset(PoseGoal.sample),
    },
    events={"goal": Event(PoseGoal.advance)},
    rewards={
        "tracking": Reward(PoseGoal.track, weight=1.5),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.005),
        "action_energy": Reward(action_energy, weight=-0.005),
    },
    terminations={"timeout": Termination.after_steps(720)},
)


RIZON4S_DEPLOY_REACH = replace(
    UR10E_DEPLOY_REACH,
    scene=Build(build_scene, rizon=True),
    components={
        **UR10E_DEPLOY_REACH.components,
        "goal": Use(
            PoseGoal,
            center=(0.4, 0, 0.4, math.pi, 0, 0),
            radius=(0.4, 0.4, 0.35, math.pi / 2, math.pi / 2, math.pi),
            tip="robot/flange",
        ),
    },
    resets={**UR10E_DEPLOY_REACH.resets, "joints": Reset(mdp.reset_joints, offset=(0.125,) * 7)},
)
