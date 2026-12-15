"""Panda cube lift with incremental Cartesian commands and optional front-camera observations."""

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, Observation, Reset, Reward, Termination, Use
from robokit.sim import RenderConfig, SimDriver, build_sim
from robokit.tasks.gripper import panda_pick
from robokit.tasks.gripper.panda_pick import PANDA_PICK, BoxTarget, build_scene
from robokit.xform.utils import quaternion_to_matrix


if TYPE_CHECKING:
    from robokit.sim import Sim


DT = 0.05
HOME = (0, 0.478, 0, -1.813, 0, 2.346, 0.785)  # the gripper low and facing forward before the first increment


class CartesianDriver(SimDriver):
    """The Panda's joint servos receive commands from three Cartesian policy channels."""

    def __init__(self, sim: "Sim"):
        super().__init__(sim)
        self.joint_names = ("y", "z", "gripper")


class CartesianAction(Component):
    """Convert vertical-plane increments to Panda joint targets using the gripper Jacobian."""

    def __init__(self, env: Env):
        model, device = env.sim.mjm, env.device
        self.joints = model.actuator_trnid[:7, 0].tolist()
        self.qpos = model.jnt_qposadr[self.joints].tolist()
        self.site = model.site("panda_gripper").id
        home = build_sim(model, "mujoco", 1, cpu_state=True, key="home").data
        self.home = torch.tensor(home.site_xpos.numpy()[0, self.site], dtype=torch.float32, device=device)
        self.R_world_gripper = torch.tensor(home.site_xmat.numpy()[0, self.site], dtype=torch.float32, device=device)
        self.point = self.home.repeat(env.num_envs, 1)
        self.low, self.high = torch.tensor(model.actuator_ctrlrange, dtype=torch.float32, device=device).T
        self.regularizer = 0.001 * torch.eye(6, device=device)
        self.failed = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        self.action_low = torch.tensor((-0.32, 0.02), device=device)
        self.action_high = torch.tensor((0.32, 0.5), device=device)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The joint targets of `action`: `Action(CartesianAction.targets, device=...)`."""
        env.sim.kinematics()
        data = env.sim.data.torch
        tip, frame = data.site_xpos[:, self.site], quaternion_to_matrix(data.site_xquat[:, self.site])
        axis = data.xaxis[:, self.joints]
        offset = tip[:, None, :] - data.xanchor[:, self.joints]
        J = torch.cat((torch.linalg.cross(axis, offset), axis), dim=-1).transpose(1, 2)
        point = self.point.clone()
        point[:, 1:] = (point[:, 1:] + 0.005 * action[:, :2]).clamp(self.action_low, self.action_high)
        goal_frame = self.R_world_gripper.expand_as(frame)
        angular = 0.5 * torch.linalg.cross(frame, goal_frame, dim=1).sum(dim=-1)
        error = torch.cat((point - tip, angular), dim=1).unsqueeze(-1)
        solution, info = torch.linalg.solve_ex(J @ J.transpose(1, 2) + self.regularizer, error)
        delta = (J.transpose(1, 2) @ solution).squeeze(-1)
        self.failed.copy_((info != 0) | ~torch.isfinite(delta).all(dim=1))
        self.point.copy_(torch.where(self.failed[:, None], self.point, point))
        current = data.ctrl
        arm = torch.where(self.failed[:, None], current[:, :7], data.qpos[:, self.qpos] + delta)
        jaw = current[:, -1:] + torch.where(action[:, 2:] < 0, -0.02, 0.02)
        return torch.cat((arm, jaw), dim=1).clamp(self.low, self.high)

    def reset(self, mask: torch.Tensor):
        self.failed.masked_fill_(mask, False)
        self.point.copy_(torch.where(mask[:, None], self.home, self.point))


class Target(panda_pick.Target):
    """Place the box along the gripper's vertical plane and keep the goal above the center."""

    def __init__(self, env: Env, action: CartesianAction):
        super().__init__(env)
        self.action = action
        x = action.home[0] - 0.03
        self.spawn = torch.zeros(env.num_envs, 7, device=env.device)
        self.spawn[:, 0], self.spawn[:, 3] = x, 1.0
        self.velocity = self.spawn.new_zeros((env.num_envs, 6))
        self.target = self.spawn[:, :3].clone()
        self.target[:, 2] = 0.2
        self.R_world_target = torch.eye(3, device=env.device).repeat(env.num_envs, 1, 1)

    def sample(self, env: Env, mask: torch.Tensor):
        """Move the box along the plane in the worlds `mask` marks: `Reset(Target.sample)`."""
        y = (torch.rand(env.num_envs, device=env.device) - 0.5) * 0.1
        self.spawn[:, 1] = torch.where(mask, y, self.spawn[:, 1])
        box = env.sim.entity("box")
        box.write_root_link_pose_to_sim(self.spawn, mask)
        box.write_root_link_velocity_to_sim(self.velocity, mask)

    def cartesian_state(self, env: Env) -> torch.Tensor:
        """Panda state, IK failure flag, and the three Cartesian commands."""
        return torch.cat((self.state(env), self.action.failed[:, None], env.action), dim=1)


class Progress(BoxTarget):
    """Reward increases in the best reach, lift, and goal score since reset."""

    def __init__(self, env: Env, target: panda_pick.Target, action: CartesianAction, visual: bool = False):
        super().__init__(env, target)
        self.action, self.visual = action, visual
        self.best = torch.zeros(env.num_envs, device=env.device)

    def lifted_to_goal(self, env: Env, height_only: bool = False) -> torch.Tensor:
        """The box is within 5 cm of its goal, evaluated by height for the visual task."""
        offset = env.sim.data.torch.xpos[:, self.target.obj] - self.target.target
        return (offset[:, 2].abs() if height_only else offset.norm(dim=1)) < 0.05

    def step(self, env: Env):
        super().step(env)
        box = env.sim.data.torch.xpos[:, self.target.obj]
        score = 4 * self.gripper_box + 8 * self.value
        score = score + 0.25 * mdp.contact(env, sensor="floor_contact", none=True)
        score = score + 0.5 * (box[:, 2] > 0.05) + 2 * self.lifted_to_goal(env, self.visual)
        if not self.visual:
            score = score - 0.0005 * (env.action - env.last_action).norm(dim=1) - 0.01 * self.action.failed
        self.value.copy_(torch.where(env.steps > 1, (score - self.best).clamp_min(0), 0.0))
        self.best.copy_(torch.maximum(self.best, score))

    def reset(self, mask: torch.Tensor):
        super().reset(mask)
        self.best.masked_fill_(mask, 0.0)


def pixels(env: Env) -> torch.Tensor:
    """The front camera's 64 x 64 RGB images with values in [0, 1]."""
    return mdp.rgb(env).float().div_(255.0)


PANDA_PICK_CARTESIAN = replace(
    PANDA_PICK,
    dt=DT,
    scene=Build(build_scene, home=HOME),
    devices={"arm": CartesianDriver},
    actions=Action(CartesianAction.targets, device="arm", clip=1.0),
    observations={"policy": [Observation(Target.cartesian_state)], "critic": [Observation(Target.cartesian_state)]},
    components={"action": CartesianAction, "progress": Progress, "target": Target},
    rewards={"progress": Reward(Progress.reward, weight=1 / DT)},
    terminations={
        **PANDA_PICK.terminations,
        "success": Termination(Progress.lifted_to_goal),
        "timeout": Termination.after_steps(200),
    },
    resets={**PANDA_PICK.resets, "target": Reset(Target.sample)},
)

PANDA_PICK_CARTESIAN_RGB = replace(
    PANDA_PICK_CARTESIAN,
    scene=Build(build_scene, home=HOME, camera=True),
    cameras={"camera": RenderConfig("front", (64, 64))},
    observations={"policy": [Observation(pixels)], "critic": [Observation(pixels)]},
    components={**PANDA_PICK_CARTESIAN.components, "progress": Use(Progress, visual=True)},
    terminations={
        **PANDA_PICK_CARTESIAN.terminations,
        "success": Termination(Progress.lifted_to_goal, height_only=True),
    },
)


__all__ = ["PANDA_PICK_CARTESIAN", "PANDA_PICK_CARTESIAN_RGB"]
