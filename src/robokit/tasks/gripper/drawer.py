"""Open a drawer with smoothed arm position targets and a binary gripper."""

from dataclasses import replace

import torch

from robokit import mdp
from robokit.env import Action, Build, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SimDriver
from robokit.tasks.gripper import panda_cabinet
from robokit.tasks.gripper.cube_lift import GripperPoseTarget, absolute_gripper_pose_driver, gripper_pose_driver
from robokit.tasks.gripper.reach import PoseTarget
from robokit.xform.utils import quaternion_to_matrix


SOFT = 0.9
"""The fraction of each joint's range inside its soft limits."""


def build_scene(ik: bool = False) -> Scene:
    """Reuse the RoboKit drawer scene with a bent-arm home and ten physics steps per action."""
    home = (0.0, -1.1, 0.0, -2.81, 0.0, 3.037, 0.741, 0.04, 0.04)
    stiffness = (400.0,) * 7 if ik else (1000.0, 1000.0, 750.0, 750.0, 300.0, 300.0, 300.0)
    gains = [(kp, 80.0, force) for kp, force in zip(stiffness, (87.0,) * 4 + (12.0,) * 3)]
    return panda_cabinet.build_scene(
        timestep=1 / 600, home=home, arm_gains=gains, passive_damping=False, gravity_compensation=ik
    )


def joint_targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Smooth the arm commands in their soft limits and open the gripper for a nonnegative command."""
    data = env.sim.entity("robot", SOFT).data
    lo, hi = data.soft_joint_pos_limits[:7].T
    goal = lo + (0.5 + 0.5 * action[:, :7].clamp(-1, 1)) * (hi - lo)
    smoothed = data.joint_pos_target[:, :7].lerp(goal, 0.01)
    return torch.cat((smoothed, GripperPoseTarget.finger_target(action)), dim=1)


def reset_arm(env: Env, mask: torch.Tensor):
    """Randomize joints around home and clamp to their soft limits."""
    robot = env.sim.entity("robot", SOFT)
    data = robot.data
    position = data.default_joint_pos + (torch.rand_like(data.joint_pos) - 0.5) * 0.2
    position = position.clamp(*data.soft_joint_pos_limits.T)
    robot.write_joint_state_to_sim(position, torch.zeros_like(position), mask)
    target = env.sim.data.torch.ctrl
    target.copy_(torch.where(mask[:, None], position[:, robot.actuated_ids], target))


def observation(env: Env) -> torch.Tensor:
    """Arm and drawer joint states, handle offset and the previous command."""
    data, entity, mjm = env.sim.data.torch, env.sim.entity("robot", SOFT), env.sim.mjm
    robot = entity.data
    handle = data.xpos[:, mjm.body("handle").id]
    tip = robot.site_pos_w[:, entity.find_sites(["gripper"])[0]]
    qadr, vadr = int(mjm.joint("drawer").qposadr[0]), int(mjm.joint("drawer").dofadr[0])
    return torch.cat(
        (
            robot.joint_pos - robot.default_joint_pos,
            robot.joint_vel,
            -data.qpos[:, qadr : qadr + 1],
            -data.qvel[:, vadr : vadr + 1],
            handle - tip,
            env.action.clamp(-5, 5),
        ),
        dim=1,
    )


def grasp_and_open(env: Env) -> torch.Tensor:
    """Reward approaching the handle, grasping it, and opening the drawer."""
    data, entity, mjm = env.sim.data.torch, env.sim.entity("robot", SOFT), env.sim.mjm
    robot = entity.data
    gripper, handle = entity.find_sites(["gripper"])[0], mjm.body("handle").id
    distance = (data.xpos[:, handle] - robot.site_pos_w[:, gripper]).norm(dim=1)
    approach = (1 + distance.square()).reciprocal().square() * (1 + (distance <= 0.2))
    R_world_tip, R_world_handle = robot.site_mat_w[:, gripper], quaternion_to_matrix(data.xquat[:, handle])
    facing = (R_world_tip[:, :, 2] * R_world_handle[:, :, 0]).sum(1)
    alignment = (R_world_tip[:, :, 0] * R_world_handle[:, :, 1]).sum(1)
    align = 0.5 * (facing * facing.abs() + alignment * alignment.abs())
    pads = (mjm.geom("robot/left_finger_pad").id, mjm.geom("robot/right_finger_pad").id)
    finger_heights = data.geom_xpos[:, pads, 2] - data.xpos[:, handle, 2:3]
    straddle = ((finger_heights[:, 0] > 0) & (finger_heights[:, 1] < 0)).float()
    fingers_near = straddle * (0.08 - finger_heights.abs().sum(1))
    closed = (distance <= 0.03) * (0.04 - robot.joint_pos[:, -2:]).sum(1)
    opened = -data.qpos[:, int(mjm.joint("drawer").qposadr[0])]
    milestones = 0.5 * (opened > 0.01) + straddle * ((opened > 0.2).float() + (opened > 0.3))
    return (
        2.0 * approach
        + 0.5 * align
        + 5.0 * fingers_near
        + 0.125 * straddle
        + 0.5 * closed
        + 7.5 * opened * (1 + straddle)
        + milestones
    )


def arm_limit_penalty(env: Env) -> torch.Tensor:
    """Penalize the arm's distance and speed past its soft limits."""
    data = env.sim.entity("robot", SOFT).data
    q = data.joint_pos[:, :7]
    lo, hi = data.soft_joint_pos_limits[:7].T
    position = ((lo - q).clamp_min(0) + (q - hi).clamp_min(0)).sum(1)
    speed = (data.joint_vel[:, :7].abs() - 0.3).clamp(0, 1).sum(1)
    return 10 * position + 100 * speed


def joint_speed(env: Env) -> torch.Tensor:
    """The joints' squared velocities, summed."""
    return env.sim.entity("robot", SOFT).data.joint_vel.square().sum(1)


PANDA_DRAWER = EnvConfig(
    num_envs=4096,
    dt=1 / 60,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(joint_targets, device="arm"),
    observations={group: [Observation(observation, pure=True)] for group in ("policy", "critic")},
    rewards={
        "drawer": Reward(grasp_and_open, weight=1.0),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.05),
        "joint_speed": Reward(joint_speed, weight=-5.0),
        "arm_limits": Reward(arm_limit_penalty, weight=-1.0),
    },
    terminations={"timeout": Termination.after_steps(960)},
    resets={"sim": Reset(mdp.reset_sim), "arm": Reset(reset_arm)},
)

PANDA_DRAWER_RELATIVE = replace(
    PANDA_DRAWER,
    scene=Build(build_scene, ik=True),
    devices={"arm": gripper_pose_driver},
    actions=Action(GripperPoseTarget.targets, device="arm"),
    components={"ik": Use(PoseTarget, arm_dofs=7), "action": GripperPoseTarget},
)

PANDA_DRAWER_ABSOLUTE = replace(
    PANDA_DRAWER_RELATIVE,
    devices={"arm": absolute_gripper_pose_driver},
    components={**PANDA_DRAWER_RELATIVE.components, "action": Use(GripperPoseTarget, absolute=True)},
)
