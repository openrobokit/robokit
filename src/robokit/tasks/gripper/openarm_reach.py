"""Track commanded hand positions and orientations with one or two OpenArm manipulators."""

import math
from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import openarm
from robokit.env import Action, Build, Component, Env, EnvConfig, Event, Observation, Reset, Reward, Scene, Termination
from robokit.sim import Sim, SimDriver, mjcf_scene
from robokit.tasks.gripper.reach import schedule_penalties
from robokit.xform.warp.torch_wrappers import quaternion_invert, quaternion_multiply


def build_scene(*, bimanual: bool = False) -> Scene:
    """Mount the arm above a table or mount the bimanual trunk on the floor, with 120 Hz physics."""
    robot = openarm.build_spec(bimanual=bimanual, prefix="robot/")
    for geom in robot.geoms:
        geom.contype, geom.conaffinity = 2, 1
    if bimanual:
        for body in robot.bodies:
            body.gravcomp = 1.0
        for side, lateral in (("left", 0.031), ("right", -0.031)):
            robot.body(f"robot/openarm_{side}_link0").pos = (0, lateral, 0.698)
    else:
        robot.joint("robot/openarm_joint7").axis[:] *= -1
    spec = mjcf_scene.build_scene_spec([(robot, (0, 0, 0, 1, 0, 0, 0))], floor=False, timestep=1 / 120)
    world = spec.worldbody
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=(0, 0, 0 if bimanual else -1.05),
        size=(0, 0, 0.05), contype=1, conaffinity=2,
    )  # fmt: skip
    if not bimanual:
        world.add_geom(
            name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0.3939, 0, -0.503), size=(0.64, 0.455, 0.5),
            contype=1, conaffinity=2,
        )  # fmt: skip
    gains = (400, 80) if bimanual else (80, 4)
    effort = (40, 40, 27, 27, 7, 7, 7)
    home = []
    for joint in spec.joints:
        finger = "finger_joint" in joint.name
        index = int(joint.name[-1]) - 1
        target = 0.0 if bimanual or finger else openarm.HOME[index]
        home.append(target)
        force = 333.33 if finger else effort[index]
        actuator = spec.add_actuator(
            name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
            forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE, forcerange=(-force, force),
        )  # fmt: skip
        kp, kv = (2000, 100) if finger else gains
        actuator.set_to_position(kp=kp, kv=kv)
    spec.add_key(name="home", qpos=home, ctrl=home)
    return Scene(spec, key="home", step_refresh="kinematics")


def _arm_driver(sim: Sim) -> SimDriver:
    """Expose only the arm drives, with the left arm first for the bimanual model."""
    joints = (sim.mjm.joint(j).name for j in range(sim.mjm.njnt))
    return SimDriver(sim, sorted(name for name in joints if "finger_joint" not in name))


def _reset_robot(env: Env, mask: torch.Tensor):
    mdp.reset_sim(env, mask)
    robot = env.sim.entity("robot")
    data = robot.data
    q = data.default_joint_pos * (torch.rand_like(data.joint_pos) + 0.5)
    q = q.clamp(*data.soft_joint_pos_limits.T)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)


def _arm_target(env: Env, action: torch.Tensor) -> torch.Tensor:
    arm = env.component(PoseTargets).arm_joints
    return env.sim.entity("robot").data.default_joint_pos[arm] + 0.5 * action


def _joint_positions(env: Env) -> torch.Tensor:
    data = env.sim.entity("robot").data
    return (data.joint_pos - data.default_joint_pos)[:, env.component(PoseTargets).arm_joints]


def _joint_velocities(env: Env) -> torch.Tensor:
    return env.sim.entity("robot").data.joint_vel[:, env.component(PoseTargets).arm_joints]


def _joint_speed(env: Env) -> torch.Tensor:
    return _joint_velocities(env).square().sum(dim=1)


class PoseTargets(Component):
    """Sample independent base-frame hand commands and score pose tracking, for one arm or both (left first).

    Attributes:
        arm_joints: The arms' joints' indices in entity `robot`'s, each arm's 1 to 7.
        hands: Each arm's hand body id.
    """

    def __init__(self, env: Env):
        robot = env.sim.entity("robot")
        prefixes = ("openarm_left", "openarm_right") if "openarm_left_joint1" in robot.joint_names else ("openarm",)
        self.arm_joints = [robot.joint_names.index(f"{prefix}_joint{i}") for prefix in prefixes for i in range(1, 8)]
        self.hands = [env.sim.mjm.body(f"robot/{prefix}_hand").id for prefix in prefixes]
        n = len(self.hands)
        self.targets = torch.zeros((env.num_envs, n, 7), device=env.device)
        self.remaining = self.targets.new_zeros(env.num_envs)
        if n == 1:
            low = ((0.25, -0.2, 0.3, -math.pi / 6, math.pi / 2, -math.pi / 9),)
            high = ((0.35, 0.2, 0.4, math.pi / 6, math.pi / 2, math.pi / 9),)
        else:
            low = (
                (0.15, 0.15, 0.3, -math.pi / 6, 1.5 * math.pi, 8 * math.pi / 9),
                (0.15, -0.25, 0.3, -math.pi / 6, 1.5 * math.pi, 8 * math.pi / 9),
            )
            high = (
                (0.3, 0.25, 0.5, math.pi / 6, 1.5 * math.pi, 10 * math.pi / 9),
                (0.3, -0.15, 0.5, math.pi / 6, 1.5 * math.pi, 10 * math.pi / 9),
            )
        self.lower = self.targets.new_tensor(low)
        self.span = self.targets.new_tensor(high) - self.lower
        self.position_weights = self.targets.new_tensor((-0.2, -0.25)[:n])
        self.precision_weights = self.targets.new_tensor((0.1, 0.2)[:n])

    def sample(self, env: Env, mask: torch.Tensor):
        """Sample the next command in the marked worlds."""
        self.remaining.masked_fill_(mask, 4.0)
        values = self.lower + self.span * torch.rand_like(self.targets[..., :6])
        angles = 0.5 * values[..., 3:]
        cr, cp, cy = angles.cos().unbind(-1)
        sr, sp, sy = angles.sin().unbind(-1)
        q_wxyz = torch.stack(
            (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
             cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy),
            dim=-1,
        )  # fmt: skip
        self.targets.copy_(torch.where(mask[:, None, None], torch.cat((values[..., :3], q_wxyz), dim=-1), self.targets))

    def advance(self, env: Env):
        """Refresh a world's hand commands every four seconds."""
        self.remaining.sub_(env.dt)
        self.sample(env, self.remaining <= 0)

    def observe(self, env: Env) -> torch.Tensor:
        """Read positions and scalar-first orientations in arm order."""
        return self.targets.flatten(1)

    def score(self, env: Env) -> torch.Tensor:
        """Score distances, fine tracking near the target, and shortest angular errors."""
        data = env.sim.data.torch
        distance = (data.xpos[:, self.hands] - self.targets[..., :3]).norm(dim=-1)
        actual = data.xquat[:, self.hands].to(self.targets)
        q_wxyz_error = quaternion_multiply(self.targets[..., 3:].contiguous(), quaternion_invert(actual))
        angle = 2 * torch.atan2(q_wxyz_error[..., 1:].norm(dim=-1), q_wxyz_error[..., 0].abs())
        return (
            self.position_weights * distance + self.precision_weights * (1 - (distance / 0.1).tanh()) - 0.1 * angle
        ).sum(dim=1)


OPENARM_REACH = EnvConfig(
    num_envs=4096,
    dt=1 / 30,
    scene=build_scene,
    devices={"arms": _arm_driver},
    actions=Action(_arm_target, device="arms"),
    components={"targets": PoseTargets},
    observations={
        "policy": [
            Observation(_joint_positions, noise=0.01, pure=True),
            Observation(_joint_velocities, noise=0.01, pure=True),
            Observation(PoseTargets.observe, pure=True),
            Observation(mdp.last_action, pure=True),
        ]
    },
    rewards={
        "tracking": Reward(PoseTargets.score, weight=1),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.0001),
        "joint_speed": Reward(_joint_speed, weight=-0.0001),
    },
    terminations={"timeout": Termination.after_steps(360)},
    resets={"robot": Reset(_reset_robot), "targets": Reset(PoseTargets.sample)},
    events={"targets": Event(PoseTargets.advance)},
    curriculum=schedule_penalties,
)

OPENARM_BIMANUAL_REACH = replace(
    OPENARM_REACH,
    scene=Build(build_scene, bimanual=True),
    terminations={"timeout": Termination.after_steps(720)},
)
