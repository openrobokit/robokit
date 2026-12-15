"""Insert a peg using absolute targets, wrist force feedback, and a success prediction."""

import math
from dataclasses import replace
from typing import Callable, Optional

import torch

from robokit.env import Action, Build, Component, Env, Observation, Reward, Use
from robokit.sim import Sim
from robokit.tasks.gripper.peg_insert import DT, PANDA_PEG_INSERT, SOCKET_DEPTH, Assembly, build_scene, insertion
from robokit.tasks.gripper.reach import PoseDriver, PoseTarget


class ForceAssemblyDriver(PoseDriver):
    """Use six Cartesian channels and a seventh channel for predicted assembly success."""

    def __init__(self, sim: Sim):
        super().__init__(sim)
        self.joint_names = (*self.joint_names, "success_prediction")


def wrist_yaw(env: Env) -> torch.Tensor:
    """Return the hand's world yaw within the usable wrist range."""
    R_world_tip = env.sim.data.torch.xmat[:, env.component(Assembly).tip]
    yaw = torch.atan2(R_world_tip[:, 1, 0], R_world_tip[:, 0, 0])
    return torch.where(yaw < math.radians(-125), yaw + math.tau, yaw)


class ForceAssemblyTarget(Component):
    """Resolve absolute pose requests and keep the filtered wrist force and prediction state."""

    def __init__(
        self,
        env: Env,
        ik: PoseTarget,
        assembly: Assembly,
        entrance: Callable[[Env], torch.Tensor],
        seated: Callable[[Env], torch.Tensor],
        part_depth: float = 0.0,
        grip: Optional[float] = None,
    ):
        self.env, self.ik, self.assembly, self.entrance, self.seated = env, ik, assembly, entrance, seated
        self.part_depth = part_depth
        self.grip = None if grip is None else env.sim.data.torch.qpos.new_full((env.num_envs, 1), grip)
        t = env.sim.data.torch.qpos
        self.filtered = t.new_zeros((env.num_envs, 7))
        self.smoothing = t.new_zeros((env.num_envs, 1))
        self.pos_limit = t.new_zeros((env.num_envs, 3))
        self.rot_limit = torch.zeros_like(self.pos_limit)
        self.response = t.new_zeros((env.num_envs, 6))
        self.normal_response = t.new_tensor((565, 565, 565, 28, 28, 28))
        self.threshold, self.action_rate, self.asset_error = (t.new_zeros(env.num_envs) for _ in range(3))
        self.force = torch.zeros_like(self.pos_limit)
        self.noise = torch.zeros_like(self.filtered)
        self.quat_sign = torch.ones_like(self.smoothing)
        self.prediction_active = torch.zeros((), dtype=torch.bool, device=env.device)
        sensor = env.sim.mjm.sensor("robot/wrist_force")
        self.force_adr = slice(int(sensor.adr[0]), int(sensor.adr[0] + sensor.dim[0]))
        substep_decay = 0.75 ** (120 * env.dt / env.sim.substeps)
        self.force_decay = substep_decay**env.sim.substeps
        powers = torch.arange(env.sim.substeps - 1, -1, -1, device=env.device)
        self.force_weights = ((1 - substep_decay) * substep_decay**powers)[:, None, None]

    def reset(self, mask: torch.Tensor):
        env, parts = self.env, self.assembly
        robot = parts.robot
        tcp = robot.data.site_pos_w[:, parts.tcp]
        entrance = self.entrance(env)
        position = (tcp - entrance - parts.noise) / 0.05
        yaw = -wrist_yaw(env)
        yaw = torch.remainder(yaw + math.pi, math.tau) - math.pi
        position_and_yaw = torch.cat((position, torch.zeros_like(position[:, :2]), ((yaw + math.pi) / (3 * math.pi / 4) - 1)[:, None], -torch.ones_like(yaw[:, None])), dim=1)  # fmt: skip
        rows = mask[:, None]
        self.filtered.copy_(torch.where(rows, position_and_yaw, self.filtered))
        self.smoothing.copy_(torch.where(rows, 0.025 + 0.075 * torch.rand_like(self.smoothing), self.smoothing))
        self.threshold.copy_(torch.where(mask, 5 + 5 * torch.rand_like(self.threshold), self.threshold))
        for scale, nominal, spread in (
            (self.pos_limit, 0.02, 0.25),
            (self.rot_limit, 0.097, 0.29),
            (self.response, self.normal_response, 0.41),
        ):
            change = 1 + spread * torch.rand_like(scale)
            sample = nominal * torch.where(torch.rand_like(scale) < 0.5, change, change.reciprocal())
            scale.copy_(torch.where(rows, sample, scale))
        self.force.masked_fill_(rows, 0)
        self.action_rate.masked_fill_(mask, 0)
        self.asset_error.masked_fill_(mask, 0)
        self.noise.copy_(torch.where(rows, torch.randn_like(self.noise), self.noise))
        sign = torch.where(torch.rand_like(self.quat_sign) < 0.5, -1.0, 1.0)
        self.quat_sign.copy_(torch.where(rows, sign, self.quat_sign))

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Resolve absolute targets into compliant position commands."""
        change = self.smoothing * (action - self.filtered)
        self.filtered.add_(change)
        self.action_rate.copy_(change.norm(dim=1))
        parts, data = self.assembly, env.sim.data.torch
        tcp = parts.robot.data.site_pos_w[:, parts.tcp]
        entrance = self.entrance(env) + parts.noise
        position = entrance + 0.05 * self.filtered[:, :3] - tcp
        yaw = wrist_yaw(env)
        yaw_goal = torch.remainder(
            (math.pi - (3 * math.pi / 4) * (self.filtered[:, 5] + 1)) + math.radians(125), math.tau
        ) - math.radians(125)
        yaw_error = yaw_goal - yaw
        target_yaw = (yaw + yaw_error.clamp(-self.rot_limit[:, 2], self.rot_limit[:, 2])) / 2
        zero = torch.zeros_like(yaw)
        q_wxyz_goal = torch.stack((zero, target_yaw.cos(), target_yaw.sin(), zero), dim=1)
        rotation = self.ik.orientation_error(data.xquat[:, parts.tip], q_wxyz_goal)
        self.asset_error.copy_(position.norm(dim=1) / 0.02 + yaw_error.abs() / 0.097)
        response = self.response / self.normal_response
        targets = self.ik.solve(
            env, tcp,
            (position * response[:, :3]).clamp(-self.pos_limit, self.pos_limit),
            (rotation * response[:, 3:]).clamp(-self.rot_limit, self.rot_limit),
        )  # fmt: skip
        return targets if self.grip is None else torch.cat((targets, self.grip), dim=1)

    def step(self, env: Env):
        """Read the real simulated wrist force after all physics substeps."""
        data = env.sim.data.torch
        local = (self.force_weights * data.substep_sensordata[:, :, self.force_adr]).sum(dim=0)
        self.force.mul_(self.force_decay).add_(local)
        self.noise.normal_()
        self.prediction_active.logical_or_(self.seated(env).float().mean() >= 0.25)

    def observation(self, env: Env, critic: bool = False) -> torch.Tensor:
        """Observe force and allowable pressure along with the wrist and previous action."""
        parts, data = self.assembly, env.sim.data.torch
        robot, tip = parts.robot.data, parts.tip
        fixture = parts.socket
        socket = data.mocap_pos[:, fixture]
        pos = robot.site_pos_w[:, parts.tcp]
        entrance = self.entrance(env)
        lin, ang = robot.site_lin_vel_w[:, parts.tcp], data.cvel[:, tip, :3]
        lin, ang = (torch.where(env.steps[:, None] > 0, velocity, 0) for velocity in (lin, ang))
        action = torch.cat((self.filtered[:, :3], torch.zeros_like(self.filtered[:, 3:5]), self.filtered[:, 5:]), dim=1)
        if critic:
            part_id = parts.part.root_body
            part = data.xpos[:, part_id] - self.part_depth * data.xmat[:, part_id, :, 2]
            return torch.cat((
                pos, data.xquat[:, tip], lin, ang, robot.joint_pos[:, :7], part, part - entrance, data.xquat[:, part_id],
                socket, data.mocap_quat[:, fixture], self.response, self.smoothing, self.force,
                self.pos_limit, self.rot_limit, self.threshold[:, None], action,
            ), dim=1)  # fmt: skip
        noisy_yaw = (wrist_yaw(env) + math.radians(0.1) * self.noise[:, 3]) / 2
        zero = torch.zeros_like(noisy_yaw)
        q_wxyz = torch.stack((zero, noisy_yaw.cos(), noisy_yaw.sin(), zero), dim=1) * self.quat_sign
        return torch.cat((
            pos - entrance - parts.noise + 0.00025 * self.noise[:, :3],
            q_wxyz, lin, torch.cat((torch.zeros_like(ang[:, :2]), ang[:, 2:]), dim=1), self.force + self.noise[:, 4:],
            self.threshold[:, None], action,
        ), dim=1)  # fmt: skip

    def pressure_excess(self, env: Env) -> torch.Tensor:
        """Measure wrist force above the sampled contact threshold in newtons."""
        return (self.force.norm(dim=1) - self.threshold).clamp_min(0)

    def prediction_error(self, env: Env) -> torch.Tensor:
        """Penalize an incorrect success prediction once seating has been demonstrated."""
        success = self.seated(env).float()
        return self.prediction_active * (success - 0.5 * (1 + self.filtered[:, 6])).abs()

    def action_cost(self, env: Env) -> torch.Tensor:
        """Return the magnitude of the last filtered command change."""
        return self.action_rate

    def asset_cost(self, env: Env) -> torch.Tensor:
        """Return the last asset-relative position and yaw error."""
        return self.asset_error


def entrance(env: Env) -> torch.Tensor:
    """Return the fixture entrance in world axes."""
    fixture = env.sim.data.torch.mocap_pos[:, env.component(Assembly).socket]
    return fixture + fixture.new_tensor((0, 0, SOCKET_DEPTH))


def seated(env: Env) -> torch.Tensor:
    """Whether the peg is seated."""
    return insertion(env, success_only=True)


PANDA_FORCE_PEG_INSERT = replace(
    PANDA_PEG_INSERT,
    scene=Build(build_scene, wrist_force=True),
    devices={"arm": ForceAssemblyDriver},
    actions=Action(ForceAssemblyTarget.targets, device="arm", clip=1),
    components={
        **PANDA_PEG_INSERT.components,
        "action": Use(ForceAssemblyTarget, entrance=entrance, seated=seated, part_depth=0.025),
    },
    skip_empty_reset=True,
    observations={
        group: [Observation(ForceAssemblyTarget.observation, critic=group == "critic", pure=True)]
        for group in ("policy", "critic")
    },
    rewards={
        **PANDA_PEG_INSERT.rewards,
        "excess_force": Reward(ForceAssemblyTarget.pressure_excess, weight=-0.2 / DT),
        "prediction_error": Reward(ForceAssemblyTarget.prediction_error, weight=-1 / DT),
        "asset_error": Reward(ForceAssemblyTarget.asset_cost, weight=-0.001 / DT),
        "action_rate": Reward(ForceAssemblyTarget.action_cost, weight=-0.1 / DT),
    },
)
