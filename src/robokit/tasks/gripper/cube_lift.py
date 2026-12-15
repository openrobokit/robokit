"""Lift a cube to a sampled position with a Panda at 50 Hz."""

from dataclasses import replace

import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import Sim, SimDriver
from robokit.tasks.gripper import panda_pick
from robokit.tasks.gripper.reach import PoseDriver, PoseTarget


def build_scene(ik: bool = False) -> Scene:
    """Use the Panda pick scene with a cube, a folded arm, and two physics steps per action."""
    home = (0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741)
    if ik:
        gains = [(400.0, 80.0, 87.0)] * 4 + [(400.0, 80.0, 12.0)] * 3
    else:
        gains = [(1000.0, 20.0, 87.0)] * 2 + [(750.0, 4.0, 87.0)] * 2 + [(300.0, 2.0, 12.0)] * 3
    return panda_pick.build_scene(
        physics=replace(panda_pick.PHYSICS, timestep=0.01),
        home=home,
        box_half_size=(0.024, 0.024, 0.024),
        floor_height=-0.003,
        arm_gains=gains,
        passive_damping=False,
        gravity_compensation=ik,
        refresh_poses=True,
    )


class CubeTarget(Component):
    """Sample a tabletop cube (entity `box`) start and a reachable goal above the table for robot `entity`."""

    def __init__(self, env: Env, entity: str = "panda_"):
        self.robot, self.box = env.sim.entity(entity), env.sim.entity("box")
        self.gripper = self.robot.find_sites(["gripper"])[0]
        self.goal = torch.zeros((env.num_envs, 7), device=env.device)
        self.goal[:, 3] = 1.0
        self.lower = self.goal.new_tensor((0.4, -0.25, 0.25, 0.4, -0.25))
        self.span = self.goal.new_tensor((0.2, 0.5, 0.25, 0.2, 0.5))

    def sample(self, env: Env, mask: torch.Tensor):
        """Sample the cube and goal for the selected worlds."""
        sample = self.lower + self.span * torch.rand(env.num_envs, 5, device=env.device)
        self.goal[:, :3].copy_(torch.where(mask[:, None], sample[:, :3], self.goal[:, :3]))
        spawn = self.goal.new_zeros((env.num_envs, 7))
        spawn[:, :2] = sample[:, 3:]
        spawn[:, 2:4] = spawn.new_tensor((0.055, 1.0))
        self.box.write_root_link_pose_to_sim(spawn, mask)
        self.box.write_root_link_velocity_to_sim(spawn.new_zeros((env.num_envs, 6)), mask)


class GripperPoseTarget(Component):
    """Command a Panda fingertip pose and a binary jaw target."""

    def __init__(self, env: Env, ik: PoseTarget, absolute: bool = False):
        self.ik, self.absolute = ik, absolute

    @staticmethod
    def finger_target(action: torch.Tensor) -> torch.Tensor:
        """Open the Panda gripper at a nonnegative command and close it otherwise."""
        return torch.where(action[:, -1:] >= 0, 0.04, 0.0)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Resolve arm and finger targets from Cartesian and jaw commands."""
        data = env.sim.data.torch
        tip = self.ik.tip
        point = data.xpos[:, tip] + 0.107 * data.xmat[:, tip, :, 2]
        if self.absolute:
            position = action[:, :3] - point
            angular = self.ik.orientation_error(data.xquat[:, tip], action[:, 3:7])
        else:
            position, angular = 0.5 * action[:, :3], 0.5 * action[:, 3:6]
        arm = self.ik.solve(env, point, position, angular)
        return torch.cat((arm, self.finger_target(action)), dim=1)


def gripper_pose_driver(sim: Sim) -> PoseDriver:
    """The pose and the gripper's channels."""
    return PoseDriver(sim, gripper=True)


def absolute_gripper_pose_driver(sim: Sim) -> PoseDriver:
    """The absolute pose and the gripper's channels."""
    return PoseDriver(sim, absolute=True, gripper=True)


def joint_target(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Interpret the first seven channels as arm offsets from home and the last one as open or close."""
    home = env.sim.entity("panda_").data.default_joint_pos[:7]
    return torch.cat((home + 0.5 * action[:, :7], GripperPoseTarget.finger_target(action)), dim=1)


def observation(env: Env) -> torch.Tensor:
    """Joint angles from home, joint velocities, cube position, goal pose, and previous action."""
    target = env.component(CubeTarget)
    robot = target.robot.data
    return torch.cat(
        (
            robot.joint_pos - robot.default_joint_pos,
            robot.joint_vel,
            target.box.data.root_link_pos_w,
            target.goal,
            env.action,
        ),
        dim=1,
    )


def reach_reward(env: Env) -> torch.Tensor:
    """Reward the gripper near the cube."""
    target = env.component(CubeTarget)
    box = target.box.data.root_link_pos_w
    tip = target.robot.data.site_pos_w[:, target.gripper]
    return 1 - torch.tanh((box - tip).norm(dim=1) / 0.1)


def lift_reward(env: Env, success_only: bool = False) -> torch.Tensor:
    """Reward lifting and bringing the cube within five centimeters of the goal."""
    target = env.component(CubeTarget)
    box = target.box.data.root_link_pos_w
    lifted = box[:, 2] > 0.04
    distance = (box - target.goal[:, :3]).norm(dim=1)
    if success_only:
        return lifted & (distance < 0.05)
    return lifted * (15 + 16 * (1 - torch.tanh(distance / 0.3)) + 5 * (1 - torch.tanh(distance / 0.05)))


def joint_speed(env: Env) -> torch.Tensor:
    """The joints' squared velocities, summed."""
    return env.component(CubeTarget).robot.data.joint_vel.square().sum(1)


def dropped(env: Env) -> torch.Tensor:
    """The cube below the table."""
    return env.sim.entity("box").data.root_link_pos_w[:, 2] < -0.05


def update_penalties(env: Env, step: int):
    """Increase action and velocity penalties after 10,000 environment steps."""
    if step > 10000:
        env.weights.update(action_rate=-0.1, joint_speed=-0.1)


PANDA_CUBE_LIFT = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(joint_target, device="arm"),
    observations={group: [Observation(observation, pure=True)] for group in ("policy", "critic")},
    rewards={
        "reach": Reward(reach_reward, weight=1.0),
        "lift": Reward(lift_reward, weight=1.0),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.0001),
        "joint_speed": Reward(joint_speed, weight=-0.0001),
    },
    terminations={
        "dropped": Termination(dropped),
        "timeout": Termination.after_steps(250),
    },
    components={"target": CubeTarget},
    resets={"sim": Reset(mdp.reset_sim), "target": Reset(CubeTarget.sample)},
    curriculum=update_penalties,
)

PANDA_CUBE_LIFT_RELATIVE = replace(
    PANDA_CUBE_LIFT,
    scene=Build(build_scene, ik=True),
    devices={"arm": gripper_pose_driver},
    actions=Action(GripperPoseTarget.targets, device="arm"),
    components={
        **PANDA_CUBE_LIFT.components,
        "ik": Use(PoseTarget, arm_dofs=7, entity="panda_", tip="panda_hand"),
        "action": GripperPoseTarget,
    },
)

PANDA_CUBE_LIFT_ABSOLUTE = replace(
    PANDA_CUBE_LIFT_RELATIVE,
    devices={"arm": absolute_gripper_pose_driver},
    components={**PANDA_CUBE_LIFT_RELATIVE.components, "action": Use(GripperPoseTarget, absolute=True)},
)
