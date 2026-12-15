"""Stack three tabletop cubes with a procedural SO-101 arm and joint or Cartesian commands."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import so101
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Scene, Termination, Use
from robokit.sim import SimDriver, mjcf_scene
from robokit.xform.warp.torch_wrappers import (
    matrix_to_quaternion,
    quaternion_to_axis_angle,
    quaternion_to_matrix,
)


if TYPE_CHECKING:
    from robokit.sim import Sim


@dataclass(frozen=True)
class Stack:
    """SO-101 joint limits, reset configuration, and tabletop dimensions."""

    joints: Tuple[str, ...] = so101.ARM.joints
    home: Tuple[float, ...] = so101.ARM.home
    limits: Tuple[Tuple[float, float], ...] = so101.ARM.limits
    cubes: Tuple[str, ...] = ("cube_1", "cube_2", "cube_3")
    positions: Tuple[Tuple[float, ...], ...] = ((0.18, 0, 0.0203), (0.24, 0.06, 0.0203), (0.27, -0.07, 0.0203))
    open: float = 1.745
    mount_height: float = -0.03008


STACK = Stack()


def build_scene(ik: bool = False) -> Scene:
    """Create the table, arm (entity `arm`, grasp site `arm/eef`) and three free cubes (`STACK.cubes`)."""
    spec = mjcf_scene.build_scene_spec(floor=False, timestep=0.01)
    spec.compiler.degree = False
    spec.option.iterations = 12
    spec.option.ls_iterations = 8
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.45, 0.40, 0.02),
        pos=(0.16, 0, -0.02),
        rgba=(0.54, 0.49, 0.39, 1),
        friction=(0.75, 0.01, 0.001),
    )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01), pos=(0, 0, -0.8), rgba=(0.15, 0.17, 0.19, 1)
    )
    so101.add_arm(spec, STACK.mount_height, ik=ik)

    q = list(STACK.home)
    colors = ((0.13, 0.40, 0.78, 1), (0.81, 0.16, 0.13, 1), (0.24, 0.64, 0.29, 1))
    for name, pos, color in zip(STACK.cubes, STACK.positions, colors):
        cube = spec.worldbody.add_body(name=name, pos=pos)
        cube.add_freejoint(name=name)
        cube.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.0234,) * 3,
            mass=0.060,
            friction=(0.9, 0.02, 0.001),
            condim=4,
            rgba=color,
        )
        q.extend((*pos, 1, 0, 0, 0))
    spec.add_key(name="home", qpos=q, ctrl=STACK.home)
    return Scene(spec, torch_stream=True, key="home", nconmax=48, njmax=196, step_refresh=True)


class ResetStack(Component):
    """Reset the arm near home and sample cube positions separated by six centimeters."""

    def __init__(self, env: Env):
        data = env.sim.entity("arm").data
        self.home = data.default_joint_pos
        self.low, self.high = data.soft_joint_pos_limits.T
        self.fallback = self.home.new_tensor(STACK.positions)[None, :, :2]
        self.cube_low = self.home.new_tensor((0.15, -0.10))
        self.cube_span = self.home.new_tensor((0.15, 0.20))
        self.height = self.home.new_full((env.num_envs, 1), 0.0203)
        self.zero = self.home.new_zeros((env.num_envs, 6))
        self.rows = torch.arange(env.num_envs, device=env.device)

    def sample(self, env: Env, mask: torch.Tensor):
        """Reset the arm joints and cube transforms in the selected worlds."""
        robot = env.sim.entity("arm")
        q = self.home + 0.02 * torch.randn_like(self.zero)
        q[:, -1] = self.home[-1]
        q = q.clamp(self.low, self.high)
        robot.write_joint_state_to_sim(q, self.zero, mask)
        env.sim.data.torch.ctrl.copy_(torch.where(mask[:, None], q, env.sim.data.torch.ctrl))

        xy = self.cube_low + self.cube_span * torch.rand((env.num_envs, 32, 3, 2), device=env.device)
        gap = torch.stack((xy[:, :, 0] - xy[:, :, 1], xy[:, :, 1] - xy[:, :, 2], xy[:, :, 0] - xy[:, :, 2]), dim=2)
        valid = (gap.square().sum(dim=-1) > 0.06**2).all(dim=2)
        first = valid.int().argmax(dim=1)
        p = torch.where(valid.any(dim=1)[:, None, None], xy[self.rows, first], self.fallback)
        for i, name in enumerate(STACK.cubes):
            cube = env.sim.entity(name)
            yaw = 2 * torch.rand((env.num_envs, 1), device=env.device) - 1
            yaw_half = yaw * 0.5
            q_wxyz = torch.cat((yaw_half.cos(), self.zero[:, :2], yaw_half.sin()), dim=1)
            cube.write_root_link_pose_to_sim(torch.cat((p[:, i], self.height, q_wxyz), dim=1), mask)
            cube.write_root_link_velocity_to_sim(self.zero, mask)


class JointAction(Component):
    """Map policy offsets and a binary jaw command, or pass leader joint angles through directly."""

    def __init__(self, env: Env, absolute: bool = False):
        data = env.sim.entity("arm").data
        self.home = data.default_joint_pos
        self.low, self.high = data.soft_joint_pos_limits.T
        self.absolute = absolute

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Compute the bounded arm and jaw joint targets for this action."""
        if self.absolute:
            return action.clamp(self.low, self.high)
        jaw = torch.where(action[:, -1:] >= 0, STACK.open, 0.0)
        return torch.cat((self.home[:5] + 0.5 * action[:, :5], jaw), dim=1).clamp(self.low, self.high)


class PoseDriver(SimDriver):
    """Expose an absolute xyz and wxyz pose plus gripper closedness."""

    def __init__(self, sim: "Sim"):
        super().__init__(sim)
        self.joint_names = ("x", "y", "z", "qw", "qx", "qy", "qz", "closedness")


class PoseAction(Component):
    """Use damped differential IK with soft wrist orientation and bounded position targets."""

    def __init__(self, env: Env):
        data, model = env.sim.entity("arm").data, env.sim.mjm
        self.low, self.high = data.soft_joint_pos_limits.T
        self.joints = model.actuator_trnid[:5, 0].tolist()
        self.site = model.site("arm/eef").id
        self.wrist = self.low.new_tensor((0.0, 0.0, 0.0, 1.0, 1.0))
        self.task_eye = torch.eye(3, device=env.device)
        self.joint_eye = torch.eye(5, device=env.device)
        self.base = self.low.new_tensor((0.0, 0.0, STACK.mount_height))

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Compute a differential IK update for the requested gripper frame."""
        data = env.sim.data.torch
        tip, frame = data.site_xpos[:, self.site], data.site_xmat[:, self.site]
        axes = data.xaxis[:, self.joints]
        anchors = data.xanchor[:, self.joints]
        linear = torch.linalg.cross(axes, tip[:, None] - anchors).transpose(1, 2)
        angular = axes.transpose(1, 2)
        q_wxyz = action[:, 3:7]
        size = q_wxyz.norm(dim=1, keepdim=True)
        q_wxyz = torch.where(size > 1e-6, q_wxyz / size.clamp_min(1e-6), q_wxyz.new_tensor((1, 0, 0, 0)))
        target_frame = quaternion_to_matrix(q_wxyz)
        q_wxyz_error = matrix_to_quaternion(target_frame @ frame.transpose(1, 2))
        q_wxyz_error = torch.where(q_wxyz_error[:, :1] < 0, -q_wxyz_error, q_wxyz_error)
        rotation = quaternion_to_axis_angle(q_wxyz_error)

        error = (self.base + action[:, :3] - tip).unsqueeze(2)
        JpT = linear.transpose(1, 2)
        solution, pos_info = torch.linalg.solve_ex(
            linear @ JpT + 0.0005 * self.task_eye, torch.cat((error, linear), dim=2)
        )
        position_delta = JpT @ solution[:, :, :1]
        null = self.joint_eye - JpT @ solution[:, :, 1:]
        wrist = null * self.wrist
        rotation_jacobian = angular @ wrist
        rotation_error = 0.5 * (rotation.unsqueeze(2) - angular @ position_delta)
        solution, rot_info = torch.linalg.solve_ex(
            rotation_jacobian @ rotation_jacobian.transpose(1, 2) + 0.02 * self.task_eye, rotation_error
        )
        rotation_delta = wrist @ rotation_jacobian.transpose(1, 2) @ solution
        delta = (position_delta + rotation_delta).squeeze(2).clamp(-0.20, 0.20)
        valid = (pos_info == 0) & (rot_info == 0)
        delta = torch.where(valid[:, None] & torch.isfinite(delta), delta, 0.0)
        q = env.sim.entity("arm").data.joint_pos[:, :5]
        jaw = STACK.open * (1.0 - action[:, -1:].clamp(0.0, 1.0))
        return torch.cat((q + delta, jaw), dim=1).clamp(self.low, self.high)


def state(env: Env) -> torch.Tensor:
    """Observe previous commands, joints, cube transforms and offsets, grasp frame, and jaw angle."""
    data, robot, grasp = env.sim.data.torch, env.sim.entity("arm").data, env.sim.mjm.site("arm/eef").id
    cubes = [env.sim.entity(name) for name in STACK.cubes]
    p = [cube.data.root_link_pos_w for cube in cubes]
    q_wxyz = [data.xquat[:, cube.root_body] for cube in cubes]
    tip = data.site_xpos[:, grasp]
    T_world_cube = [torch.cat((pos, q), dim=1) for pos, q in zip(p, q_wxyz)]
    q_wxyz_world_tip = matrix_to_quaternion(data.site_xmat[:, grasp].contiguous())
    offsets = [*(point - tip for point in p), p[0] - p[1], p[1] - p[2], p[0] - p[2]]
    return torch.cat(
        (
            env.action,
            robot.joint_pos - robot.default_joint_pos,
            robot.joint_vel,
            *T_world_cube,
            *offsets,
            *p,
            *q_wxyz,
            tip,
            q_wxyz_world_tip,
            robot.joint_pos[:, -1:],
        ),
        dim=1,
    )


def subtasks(env: Env) -> torch.Tensor:
    """Indicate the first two cubes stacked and the gripper near either cube to be moved."""
    p = [env.sim.entity(name).data.root_link_pos_w for name in STACK.cubes]
    tip = env.sim.data.torch.site_xpos[:, env.sim.mjm.site("arm/eef").id]
    jaw = env.sim.entity("arm").data.joint_pos[:, -1]
    closed = (jaw - STACK.open).abs() > 0.2
    reached = [(cube - tip).norm(dim=1) < 0.06 for cube in p[1:]]
    offset = p[1] - p[0]
    stacked = (offset[:, :2].norm(dim=1) < 0.05) & (offset[:, 2].abs() < 0.0518)
    released = (jaw - STACK.open).abs() <= 0.000275
    return torch.stack((reached[0] & closed, stacked & released, reached[1] & closed), dim=1).float()


def stack_success(env: Env, jaw_tolerance: float = 0.000275) -> torch.Tensor:
    """Confirm the released cubes are ordered vertically, close horizontally, and at rest."""
    cubes = [env.sim.entity(name).data for name in STACK.cubes]
    p = torch.stack([cube.root_link_pos_w for cube in cubes], dim=1)
    gap = p[:, 1:] - p[:, :-1]
    ordered = ((gap[:, :, :2].norm(dim=2) < 0.04) & (gap[:, :, 2] > 0) & (gap[:, :, 2] < 0.0518)).all(dim=1)
    still = torch.stack([cube.root_link_vel_w[:, :3].norm(dim=1) < 0.05 for cube in cubes]).all(dim=0)
    released = (env.sim.entity("arm").data.joint_pos[:, -1] - STACK.open).abs() <= jaw_tolerance
    return ordered & still & released


def dropped(env: Env) -> torch.Tensor:
    """A cube has fallen below the table."""
    return torch.stack([env.sim.entity(name).data.root_link_pos_w[:, 2] < -0.05 for name in STACK.cubes]).any(0)


SO101_STACK = EnvConfig(
    num_envs=128,
    dt=0.05,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(JointAction.targets, device="arm"),
    components={"action": JointAction, "reset": ResetStack},
    observations={
        "policy": [Observation(state)],
        "critic": [Observation(state)],
        "subtask_terms": [Observation(subtasks)],
    },
    terminations={
        "dropped": Termination(dropped),
        "success": Termination(stack_success),
        "timeout": Termination.after_steps(600),
    },
    resets={"keyframe": Reset(mdp.reset_sim), "scene": Reset(ResetStack.sample)},
)

SO101_STACK_IK = replace(
    SO101_STACK,
    scene=Build(build_scene, ik=True),
    devices={"arm": PoseDriver},
    actions=Action(PoseAction.targets, device="arm"),
    components={**SO101_STACK.components, "action": PoseAction},
)

SO101_STACK_JOINT = replace(
    SO101_STACK,
    components={**SO101_STACK.components, "action": Use(JointAction, absolute=True)},
    terminations={**SO101_STACK.terminations, "success": Termination(stack_success, jaw_tolerance=0.5)},
)


__all__ = ["SO101_STACK", "SO101_STACK_IK", "SO101_STACK_JOINT"]
