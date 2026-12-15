"""Reach a sampled end-effector pose with joint targets on a Panda or UR10."""

import math
from dataclasses import replace
from typing import Optional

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
from robokit.sim import Sim, SimDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix
from robokit.xform.warp.torch_wrappers import quaternion_invert, quaternion_multiply, quaternion_to_axis_angle


def build_scene(
    panda: bool = True,
    hold: bool = False,
    gravity_compensation: bool = False,
    torque: bool = False,
    finger_target: float = 0.04,
) -> Scene:
    """An arm over a table, four 120 Hz physics steps per action; tip `robot/panda_hand`, or UR10 `robot/reach_tip`."""
    if panda:
        from robokit.assets.robots.arms import franka_panda

        robot = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH, prefix="robot/")
        tip = f"robot/{franka_panda.HAND_LINK_NAME}"
        home = (0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741, 0.04, 0.04)
        kp = (1000.0, 1000.0, 750.0, 750.0, 300.0, 300.0, 300.0)
        if hold:
            kp = tuple(value / 10 for value in kp)
        kv = (40.0, 60.0, 35.0, 60.0, 15.0, 15.0, 12.0)
        effort = (87.0,) * 4 + (12.0,) * 3
        for joint in robot.joints:
            joint.armature = 0.1
            joint.damping[0] = 0.0
            joint.frictionloss = 0.0
        finger = robot.joint("robot/panda_finger_joint1")
        finger.springref = finger_target
        finger.stiffness[0] = 350.0
        finger.damping[0] = 10.0
    else:
        from robokit.assets.robots.arms import ur10

        robot = mjcf_scene.build_robot_spec(ur10.URDF_PATH, prefix="robot/")
        for mesh in robot.meshes:
            if mesh.file.startswith("package:"):
                package = ur10.URDF_PATH.parents[3]
                mesh.file = str(package / mesh.file.split(f"{package.name}/", 1)[1])
        tip = "robot/reach_tip"
        # The reach convention keeps x along the wrist and rotates its y and z axes by 90 degrees.
        robot.body(f"robot/{ur10.MOUNT_LINK_NAME}").add_body(name=tip, quat=[math.sqrt(0.5), math.sqrt(0.5), 0, 0])
        home = (0.0, -1.712, 1.712, 0.0, 0.0, 0.0)
        kp, kv, effort = (800.0,) * 6, (40.0,) * 6, (87.0,) * 6
        for joint in robot.joints:
            joint.armature = 0.1  # kp dt^2: MuJoCo's explicit stiffness stays stable
    if gravity_compensation:
        for body in robot.bodies:
            body.gravcomp = 1.0
    for geom in robot.geoms:
        geom.conaffinity = 0  # the arm can touch the table
    spec = mjcf_scene.build_scene_spec([(robot, (0, 0, 0, 1, 0, 0, 0))], floor=False, timestep=1 / 120)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, -1.05], size=[0, 0, 0.05])
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.5, 0, -0.5], size=[0.45, 0.65, 0.5])
    for joint, stiffness, damping, force in zip(spec.joints, kp, kv, effort):
        if torque:
            mjcf_scene.motor(spec, joint.name, joint.name, limits=(-force, force))
            continue
        actuator = spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range,
            forcerange=[-force, force],
        )
        actuator.set_to_position(kp=stiffness, kv=damping)
    spec.add_key(name="home", qpos=home, ctrl=(0.0,) * len(kp) if torque else home[: len(kp)])
    return Scene(spec, key="home", nconmax=20, njmax=100, step_refresh="kinematics")


class PoseGoal(Component):
    """A target position and scalar-first orientation, sampled independently per world, for body `tip`."""

    def __init__(self, env: Env, pitch: float = math.pi, tip: str = "robot/panda_hand"):
        self.tip = env.sim.mjm.body(tip).id
        self.pose = torch.zeros((env.num_envs, 7), device=env.device)
        self.lower = self.pose.new_tensor((0.35, -0.2, 0.15, -3.14))
        self.span = self.pose.new_tensor((0.3, 0.4, 0.35, 6.28))
        self.cp, self.sp = math.cos(pitch / 2), math.sin(pitch / 2)

    def sample(self, env: Env, mask: torch.Tensor):
        """New goals in the worlds `mask` marks: `Reset(PoseGoal.sample)`."""
        sample = self.lower + self.span * torch.rand_like(self.pose[:, :4])
        yaw = sample[:, 3] / 2
        c, s = yaw.cos(), yaw.sin()
        q_wxyz = torch.stack((self.cp * c, -self.sp * s, self.sp * c, self.cp * s), dim=1)
        self.pose.copy_(torch.where(mask[:, None], torch.cat((sample[:, :3], q_wxyz), dim=1), self.pose))

    def advance(self, env: Env):
        """Resample targets after every four seconds of simulated time."""
        self.sample(env, env.steps.remainder(round(4 / env.dt)) == 0)

    def goal(self, env: Env) -> torch.Tensor:
        """The goal pose `(num_envs, 7)`: position, then scalar-first orientation."""
        return self.pose

    def tip_error(self, env: Env) -> torch.Tensor:
        """Position error in meters and shortest rotation angle in radians."""
        goal, tip, data = self.pose, self.tip, env.sim.data.torch
        distance = (goal[:, :3] - data.xpos[:, tip]).norm(dim=1)
        cosine = (goal[:, 3:] * data.xquat[:, tip]).sum(1).abs().clamp_max(1)
        angle = 2 * torch.acos(cosine)
        return torch.stack((distance, angle), dim=1)

    def pose_error(self, env: Env) -> torch.Tensor:
        """Target-minus-tip translation and axis-angle rotation in the base frame."""
        goal, tip, data = self.pose, self.tip, env.sim.data.torch
        q_wxyz_goal_tip = quaternion_multiply(
            goal[:, 3:].contiguous(), quaternion_invert(data.xquat[:, tip].contiguous())
        )
        rotation = quaternion_to_axis_angle(q_wxyz_goal_tip)
        return torch.cat((goal[:, :3] - data.xpos[:, tip], rotation), dim=1)

    def success(self, env: Env) -> torch.Tensor:
        """Whether the tip is within five centimeters and 0.2 rad of the goal."""
        distance, angle = self.tip_error(env).unbind(1)
        return (distance < 0.05) & (angle < 0.2)

    def tracking_cost(self, env: Env) -> torch.Tensor:
        """Weighted position and orientation error."""
        distance, angle = self.tip_error(env).unbind(1)
        return 0.2 * distance + 0.1 * angle


def joint_target(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Position targets relative to the home angles, in radians."""
    robot = env.sim.entity("robot")
    return robot.data.default_joint_pos[robot.actuated_ids] + 0.5 * action


class PoseDriver(SimDriver):
    """Write actuator targets while the policy controls a Cartesian pose."""

    def __init__(self, sim: Sim, absolute: bool = False, gripper: bool = False):
        super().__init__(sim)
        orientation = ("qw", "qx", "qy", "qz") if absolute else ("rx", "ry", "rz")
        self.joint_names = ("x", "y", "z", *orientation, *(("gripper",) if gripper else ()))


class PoseTarget(Component):
    """Damped least squares joint targets for relative or absolute end-effector actions of body `tip` of `entity`."""

    def __init__(
        self,
        env: Env,
        absolute: bool = False,
        arm_dofs: Optional[int] = None,
        entity: str = "robot",
        tip: str = "robot/panda_hand",
    ):
        robot = env.sim.entity(entity)
        actuated = robot.actuated_ids[:arm_dofs]
        self.joints = torch.tensor(robot.joint_ids, device=env.device)[actuated]
        self.qpos = robot.data.joint_q_adr[actuated]
        self.tip, self.absolute = env.sim.mjm.body(tip).id, absolute
        self.regularizer = torch.eye(6, device=env.device) * (0.45 if absolute else 0.01) ** 2
        self.center = self.regularizer.new_tensor((0.5, 0.0, 0.325))
        self.span = self.regularizer.new_tensor((0.15, 0.2, 0.175))

    @staticmethod
    def orientation_error(current: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Shortest axis-angle error, accepting an unnormalized target and using the current one at zero."""
        norm = target.norm(dim=1, keepdim=True)
        goal = torch.where(norm > 1e-6, target / norm.clamp_min(1e-6), current)
        return quaternion_to_axis_angle(quaternion_multiply(goal.contiguous(), quaternion_invert(current.contiguous())))

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The joint targets of the pose action: `Action(PoseTarget.targets, device=...)`."""
        data = env.sim.data.torch
        point = data.xpos[:, self.tip]
        if self.absolute:
            position = self.center + self.span * action[:, :3] - point
            orientation = self.orientation_error(data.xquat[:, self.tip], action[:, 3:])
        else:
            point = point + 0.107 * quaternion_to_matrix(data.xquat[:, self.tip])[:, :, 2]
            position, orientation = 0.05 * action[:, :3], 0.5 * action[:, 3:]
        return self.solve(env, point, position, orientation)

    def solve(self, env: Env, point: torch.Tensor, position: torch.Tensor, orientation: torch.Tensor) -> torch.Tensor:
        """Resolve a world-frame pose displacement at `point` to joint position targets."""
        data = env.sim.data.torch
        axes, anchors = data.xaxis[:, self.joints], data.xanchor[:, self.joints]
        linear = torch.linalg.cross(axes, point[:, None] - anchors, dim=2)
        jacobian = torch.cat((linear, axes), dim=2)
        delta = torch.cat((position, orientation), dim=1)
        step, _ = torch.linalg.solve_ex(jacobian.transpose(1, 2) @ jacobian + self.regularizer, delta[..., None])
        return data.qpos[:, self.qpos] + (jacobian @ step).squeeze(2)


def absolute_pose_driver(sim: Sim) -> PoseDriver:
    """The absolute pose's channels."""
    return PoseDriver(sim, absolute=True)


def action_l2(env: Env) -> torch.Tensor:
    """The action's squared entries, summed."""
    return env.action.square().sum(1)


def joint_speed(env: Env) -> torch.Tensor:
    """Sum of squared velocities of controlled joints."""
    robot = env.sim.entity("robot")
    return robot.data.joint_vel[:, robot.actuated_ids].square().sum(1)


def schedule_penalties(env: Env, step: int):
    """Increase joint velocity and action-change costs after 4,500 environment steps."""
    if step > 4500:
        env.weights.update(action_rate=-0.005, joint_speed=-0.001)


PANDA_REACH = EnvConfig(
    num_envs=4096,
    dt=1 / 30,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(joint_target, device="arm"),
    observations={
        group: [
            Observation(mdp.joint_pos, noise=noise, pure=True),
            Observation(mdp.joint_vel, noise=noise, pure=True),
            Observation(PoseGoal.goal, pure=True),
            Observation(mdp.last_action, pure=True),
        ]
        for group, noise in (("policy", 0.01), ("critic", 0.0))
    },
    components={"goal": PoseGoal},
    rewards={
        "tracking": Reward(PoseGoal.tracking_cost, weight=-1.0),
        "success": Reward(PoseGoal.success, weight=10.0),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.0001),
        "action": Reward(action_l2, weight=-0.005),
        "joint_speed": Reward(joint_speed, weight=-0.0001),
    },
    terminations={"success": Termination(PoseGoal.success), "timeout": Termination.after_steps(360)},
    resets={
        "arm": Reset(mdp.reset_joints, offset=(0.1,) * 7 + (0.0, 0.0), ctrl=True),
        "goal": Reset(PoseGoal.sample),
    },
    events={"goal": Event(PoseGoal.advance)},
    curriculum=schedule_penalties,
)

UR10_REACH = replace(
    PANDA_REACH,
    scene=Build(build_scene, panda=False),
    components={"goal": Use(PoseGoal, pitch=math.pi / 2, tip="robot/reach_tip")},
    resets={
        "arm": Reset(mdp.reset_joints, offset=(0.0, 0.428, 0.428, 0.0, 0.0, 0.0), ctrl=True),
        "goal": Reset(PoseGoal.sample),
    },
)

PANDA_REACH_HOLD = replace(
    PANDA_REACH,
    scene=Build(build_scene, hold=True),
    observations={
        group: [*terms, Observation(PoseGoal.pose_error, pure=True)]
        for group, terms in PANDA_REACH.observations.items()
    },
    terminations={"timeout": Termination.after_steps(360)},
    events={},
)

PANDA_REACH_RELATIVE = replace(
    PANDA_REACH,
    scene=Build(build_scene, gravity_compensation=True),
    devices={"arm": PoseDriver},
    actions=Action(PoseTarget.targets, device="arm"),
    components={"action": PoseTarget, "goal": PoseGoal},
)

PANDA_REACH_ABSOLUTE = replace(
    PANDA_REACH_RELATIVE,
    devices={"arm": absolute_pose_driver},
    components={"action": Use(PoseTarget, absolute=True), "goal": PoseGoal},
    rewards={**PANDA_REACH.rewards, "action": Reward(action_l2, weight=0.0)},
)
