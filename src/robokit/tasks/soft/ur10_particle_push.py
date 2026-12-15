"""Sweep a granular pile from a workbench into a bin with a UR10-mounted paddle."""

import math

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp

from robokit import mdp
from robokit.assets.robots.arms import ur10
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.opt.lstsq import lstsq_numpy
from robokit.sim import NewtonConfig, ParticleMaterial, SimDriver, build_sim, mjcf_scene
from robokit.xform.numpy import (
    matrix_to_quaternion,
    quaternion_invert,
    quaternion_raw_multiply,
    quaternion_to_axis_angle,
)


_PADDLE_OFFSET = (0.19, 0, 0)
_BIN_X = (1.0339, 1.3939)
_BIN_Y = (-0.28, 0.28)
_HOME = (-2.6687801, -0.9745972, 3.8264365, -1.2810427, 1.570796, -1.0979838)


def build_scene() -> Scene:
    """Build the arm, mass-bearing paddle, bin, and coupled particle material, with `Sweep`'s starts as numerics."""
    arm = mjcf_scene.build_robot_spec(ur10.URDF_PATH, prefix="arm/")
    for mesh in arm.meshes:
        if mesh.file.startswith("package:"):
            package = ur10.URDF_PATH.parents[3]
            mesh.file = str(package / mesh.file.split(f"{package.name}/", 1)[1])
    spec = mjcf_scene.build_scene_spec([(arm, (0, 0, 0, 1, 0, 0, 0))], floor=False, timestep=1 / 120)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(2, 2, 0.1), pos=(0, 0, -1.05))
    boxes = (
        ("workbench", (0.3939, 0, -0.02), (1.28, 0.91, 0.04)),
        ("bin_floor", (1.2139, 0, -0.20), (0.36, 0.56, 0.04)),
        ("bin_front", (1.0089, 0, -0.10), (0.05, 0.66, 0.20)),
        ("bin_back", (1.4189, 0, -0.04), (0.05, 0.66, 0.32)),
        ("bin_left", (1.2139, 0.305, -0.04), (0.41, 0.05, 0.32)),
        ("bin_right", (1.2139, -0.305, -0.04), (0.41, 0.05, 0.32)),
    )
    for name, position, dimensions in boxes:
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, name=name, pos=position, size=np.asarray(dimensions) / 2,
            rgba=(0.44, 0.39, 0.35, 1) if name == "workbench" else (0.12, 0.22, 0.34, 1),
        )  # fmt: skip
    paddle = spec.body(f"arm/{ur10.MOUNT_LINK_NAME}").add_body(name="arm/paddle", pos=_PADDLE_OFFSET)
    paddle.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, name="blade", size=(0.17, 0.12, 0.02), mass=1.0, rgba=(0.4, 0.6, 0.8, 1)
    )
    for body in spec.bodies:
        body.gravcomp = 1.0
    for joint in spec.joints:
        joint.range = (-2 * np.pi, 2 * np.pi)
        actuator = spec.add_actuator(
            name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=joint.range,
            forcerange=(-87, 87),
        )  # fmt: skip
        actuator.set_to_position(kp=2400, kv=70)

    model = spec.compile()
    kin = build_sim(model, "mujoco", 1, cpu_state=True)
    paddle_id = model.body("arm/paddle").id
    upright = np.array(((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)))
    starts, centers = [], []
    rng = np.random.default_rng(17)
    for level in range(3):
        for slot in range(64):
            scale = (0.35, 0.65, 1.0)[level]
            center = (0.78, 0.72, 0.67)[level]
            delta = rng.uniform((-0.08, -0.16, -0.25), (0.08, 0.16, 0.25)) * scale if slot else np.zeros(3)
            target = np.array((center - 0.25 + delta[0], delta[1], 0.1925))
            yaw = delta[2]
            c, s = np.cos(yaw), np.sin(yaw)
            basis = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ upright
            target_quat, qpos = matrix_to_quaternion(basis), np.array(_HOME)
            for _ in range(35):
                kin.data.qpos.assign(qpos[None])
                kin.forward()
                xpos, xmat = kin.data.xpos.numpy()[0, paddle_id], kin.data.xmat.numpy()[0, paddle_id]
                # the turn from the paddle's frame to the target's, in the paddle's frame, as `mju_subQuat`
                rotation_error = quaternion_to_axis_angle(
                    quaternion_raw_multiply(quaternion_invert(matrix_to_quaternion(xmat)), target_quat)
                )
                error = np.r_[target - xpos, xmat @ rotation_error]
                if np.linalg.norm(error) < 1e-7:
                    break
                qpos += np.clip(lstsq_numpy(kin.jac(paddle_id, xpos), error), -0.2, 0.2)
            if np.linalg.norm(error) >= 1e-3:
                raise ValueError("UR10 initial pose could not reach the paddle start")
            starts.append(qpos.copy())
            relative = rng.uniform((0.225, -0.06), (0.285, 0.06)) - np.array((0.25, 0))
            centers.append(target[:2] + np.array((0.25, 0)) + scale * relative * bool(slot))
    data = {"qpos": starts[0], "ctrl": starts[0]}
    extent = np.array((0.274999, 0.349999, 0.099999))
    cells = np.ceil(2 * extent / 0.025).astype(int)
    spacing = extent / cells
    radius = 0.5 * float(np.prod(spacing)) ** (1 / 3)
    lower = np.array((0.67, 0, 0.0125)) - 0.5 * np.array((extent[0], extent[1], spacing[2]))
    templates = []
    count = int(np.prod(cells))
    particle = np.arange(count)
    for height, aspect in ((12, 1.0), (14, 0.75), (14, 1.25)):
        width = math.ceil(math.sqrt(math.ceil(count / height) * aspect))
        lattice = np.stack((particle // (height * width), particle // height % width, particle % height), axis=1)
        packing = (lattice + 0.5) * spacing
        packing[:, :2] -= packing[:, :2].mean(0)
        packing[:, 2] += 0.0125 - 0.5 * spacing[2]
        templates.append(packing)
    grid = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) * step for n, step in zip(cells, spacing)], indexing="ij"), -1)
    pile = grid.reshape(-1, 3) + lower
    particles = ParticleMaterial(
        pile, radius, 300.0, 0.025, ("ground", *(name for name, _, _ in boxes)), ("arm/paddle",),
        proxy_mass_scale=10.0, max_active_cells=2048,
    )  # fmt: skip
    for name, value in (("starts", starts), ("centers", centers), ("packings", templates), ("radius", radius)):
        spec.add_numeric(name=f"push/{name}", data=np.ravel(value))  # for `Sweep`
    model = spec.compile()  # the same model, with the numerics
    return Scene(model, deformable=particles, data=data, njmax=256, nconmax=512)


class Sweep(Component):
    """Track bin occupancy, delivered material, and overhead surface history."""

    def __init__(self, env: Env):
        mjm, reference = env.sim.mjm, env.sim.data.torch.qpos
        self.robot = env.sim.entity("arm")
        self.positions = wp.to_torch(env.sim.deformable.positions)
        self.velocities = wp.to_torch(env.sim.deformable.velocities)
        self.starts = reference.new_tensor(mjm.numeric("push/starts").data.reshape(-1, mjm.nq))
        """The arm's IK starts, 64 per difficulty level."""
        self.pile_centers = reference.new_tensor(mjm.numeric("push/centers").data.reshape(-1, 2))
        """Each start's pile center."""
        self.pile = reference.new_tensor(mjm.numeric("push/packings").data.reshape(-1, self.positions.shape[1], 3))
        """The pile's packings, centered."""
        self.radius = float(mjm.numeric("push/radius").data[0])
        """The particles' radius (m)."""
        q = self.robot.data.joint_pos
        self.action = torch.zeros_like(q)
        self.delta = q.new_tensor((0.035, 0.035, 0.035, 0.052, 0.052, 0.052))
        self.speed = q.new_tensor((2.094, 2.094, 3.142, 3.142, 3.142, 3.142))
        self.limit = q.new_tensor((6.283,) * 6)
        self.valid = torch.ones(env.num_envs, dtype=torch.bool, device=q.device)
        self.failed = torch.zeros_like(self.valid)
        self.won = torch.zeros_like(self.valid)
        self.streak = torch.zeros_like(self.valid, dtype=torch.long)
        self.dwell_steps = round(0.30 / env.dt)
        self.reward_value = q.new_zeros(env.num_envs)
        self.action_cost = torch.zeros_like(self.reward_value)
        self.delivery = torch.zeros_like(self.reward_value)
        self.spill = torch.zeros_like(self.reward_value)
        self.transport = torch.zeros_like(self.reward_value)
        self.start_x = torch.zeros_like(self.reward_value)
        self.history = q.new_zeros(env.num_envs, 5, 50, 86)
        x = -0.25 + (torch.arange(86, device=q.device) + 0.5) * 1.71 / 86
        y = -0.50 + (torch.arange(50, device=q.device) + 0.5) / 50
        mask = (x >= _BIN_X[0]) & (x <= _BIN_X[1])
        self.bin_mask = (mask[None] & ((y >= _BIN_Y[0]) & (y <= _BIN_Y[1]))[:, None]).expand(env.num_envs, -1, -1)
        self.camera_offset = q.new_zeros(env.num_envs, 2)
        self.center = q.new_tensor((0.6, 0, 0.17))
        self.scale = q.new_tensor((0.9, 0.55, 0.65))
        self.bin_mouth = q.new_tensor((_BIN_X[0], 0, 0))
        self.workspace_min = q.new_tensor((-0.30, -0.60, -0.35))
        self.workspace_max = q.new_tensor((1.50, 0.60, 0.80))

    def reset_scene(self, env: Env, mask: torch.Tensor):
        """Restore selected worlds and independently sample the arm and pile."""
        mdp.reset_sim(env, mask)
        levels = torch.bucketize(torch.rand_like(self.start_x), self.start_x.new_tensor((0.2, 0.6)))
        row = levels * 64 + torch.randint(64, (len(mask),), device=mask.device)
        q = self.starts[row]
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
        env.sim.data.torch.ctrl.copy_(torch.where(mask[:, None], q, env.sim.data.torch.ctrl))
        shape = torch.randint(len(self.pile), (len(mask),), device=mask.device)
        pack = self.pile[shape]
        yaw = (0.4 * torch.rand_like(self.start_x) - 0.2) * self.start_x.new_tensor((0.35, 0.65, 1.0))[levels]
        sin, cos = yaw.sin()[:, None], yaw.cos()[:, None]
        x, y, z = pack.unbind(-1)
        center = self.pile_centers[row]
        x_new, y_new = center[:, :1] + x * cos - y * sin, center[:, 1:] + x * sin + y * cos
        x_new = x_new - (x_new.amax(1, keepdim=True) - 0.9664).clamp_min(0)
        positions = torch.stack((x_new, y_new, z), dim=-1)
        positions = positions + (torch.rand_like(positions) - 0.5) * (0.9 * self.radius * 2)
        self.positions.copy_(torch.where(mask[:, None, None], positions, self.positions))
        self.start_x.copy_(torch.where(mask, positions[..., 0].mean(1), self.start_x))
        self.camera_offset.copy_(torch.where(mask[:, None], torch.randn_like(self.camera_offset).clamp(-3, 3) * 0.003,
                                             self.camera_offset))  # fmt: skip
        self.history.copy_(torch.where(mask[:, None, None, None], self._surface()[:, None], self.history))
        self.action.masked_fill_(mask[:, None], 0)
        for value in (self.won, self.failed, self.streak, self.delivery, self.spill, self.transport, self.reward_value):
            value.masked_fill_(mask, 0)
        self.valid.masked_fill_(mask, True)

    def apply(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Hold one bounded relative joint target throughout the physics step."""
        self.valid.copy_(torch.isfinite(action).all(1))
        action = torch.nan_to_num(action, nan=0.0).clamp(-1, 1)
        q = self.robot.data.joint_pos
        self.action_cost.copy_(0.1 * action.square().sum(1) + 0.01 * (action - self.action).square().sum(1))
        self.action.copy_(action)
        return (q + self.delta * action).clamp(-self.limit + 0.04, self.limit - 0.04)

    def step(self, env: Env):
        """Compute signed progress, physical success, and numerical termination."""
        particle, velocity = self.positions, self.velocities
        x, y, z = particle.unbind(-1)
        inside = (x >= _BIN_X[0]) & (x <= _BIN_X[1]) & (y.abs() <= _BIN_Y[1]) & (z >= -0.186)
        delivery = (inside & (z <= 0.09)).float().mean(1)
        spill = (((z < -0.03) & ~(inside & (z <= 0.12))) | (y.abs() > 0.455)
                 | (x < -0.2461) | (x > _BIN_X[1] + 0.05)).float().mean(1)  # fmt: skip
        x_center = torch.nan_to_num(x).mean(1)
        travel = ((x_center - self.start_x) / (_BIN_X[0] - self.start_x).clamp_min(1e-6)).clamp(0, 1)
        escaped = ((particle < self.workspace_min) | (particle > self.workspace_max)).any(-1).float().mean(1) > 0.02
        q, qd = self.robot.data.joint_pos, self.robot.data.joint_vel
        bad_robot = ~((q.abs() <= self.limit + 0.05) & (qd.abs() <= 20.0)).all(1)
        finite = torch.isfinite(particle).flatten(1).all(1) & torch.isfinite(velocity).flatten(1).all(1)
        self.failed.copy_(escaped | (spill > 0.20) | bad_robot | ~finite | ~self.valid)
        dwells = (delivery >= 0.60) & (spill <= 0.02) & ~self.failed
        self.streak.copy_(torch.where(dwells, self.streak + 1, 0))
        self.won.copy_(self.streak >= self.dwell_steps)
        delta = (delivery / 0.6).clamp_max(1) - (self.delivery / 0.6).clamp_max(1)
        reward = 2.0 * (self.won.float() - self.failed.float()) + 1.50 * delta + 0.15 * (travel - self.transport)
        self.reward_value.copy_(reward - env.dt * (0.20 * spill + self.action_cost))
        self.delivery.copy_(delivery)
        self.spill.copy_(spill)
        self.transport.copy_(travel)
        self.history.copy_(torch.cat((self._surface()[:, None], self.history[:, :-1]), dim=1))

    def _surface(self) -> torch.Tensor:
        x, y, z = self.positions.unbind(-1)
        column = ((x + self.camera_offset[:, :1] + 0.25) * (86 / 1.71)).floor().long()
        row = ((y + self.camera_offset[:, 1:] + 0.5) * 50).floor().long()
        valid = (column >= 0) & (column < 86) & (row >= 0) & (row < 50) & torch.isfinite(z)
        cell = row.clamp(0, 49) * 86 + column.clamp(0, 85)
        source = ((z + self.radius + 0.20) / 0.40).clamp(0, 1)
        height = source.new_zeros(len(source), 50 * 86)
        height.scatter_reduce_(1, cell, torch.where(valid, source, 0), reduce="amax")
        height = (height + (height > 0) * 0.01 * torch.randn_like(height)).clamp(0, 1)
        height *= torch.rand_like(height) >= 0.01
        return height.reshape(-1, 50, 86)

    def policy(self, env: Env) -> torch.Tensor:
        """Return normalized arm state, paddle frame, and relative bin position."""
        q, qd = self.robot.data.joint_pos, self.robot.data.joint_vel
        paddle = env.sim.mjm.body("arm/paddle").id
        p = env.sim.data.torch.xpos[:, paddle]
        r = env.sim.data.torch.xmat[:, paddle].reshape(-1, 3, 3)
        state = torch.cat(((q / self.limit).clamp(-1, 1), (qd / self.speed).clamp(-1, 1), self.action,
                           ((p - self.center) / self.scale).clamp(-2, 2), r[..., 2], r[..., 0],
                           ((self.bin_mouth - p) / self.scale).clamp(-2, 2)), dim=1)  # fmt: skip
        return torch.nan_to_num(state, posinf=4, neginf=-4).clamp(-4, 4)

    def heightmap(self, env: Env) -> torch.Tensor:
        """Return the current surface, four-step-delayed surface, and bin mask."""
        return torch.stack((self.history[:, 0], self.history[:, -1], self.bin_mask), dim=1)

    def critic(self, env: Env) -> torch.Tensor:
        """Return exact particle statistics for the privileged critic."""
        p = torch.nan_to_num(self.positions).clamp(self.workspace_min, self.workspace_max).mean(1)
        v = torch.nan_to_num(self.velocities, posinf=20, neginf=-20).clamp(-10, 10)
        center = (p - p.new_tensor((0.6, 0, 0.05))) / p.new_tensor((0.9, 0.55, 0.50))
        rms = v.square().sum(2).mean(1).sqrt() / 0.12
        return torch.cat((self.delivery[:, None], self.spill[:, None], center.clamp(-2, 2), v.mean(1) / 10,
                          rms.clamp(0, 4)[:, None], self.transport[:, None],
                          (self.streak / self.dwell_steps).clamp(0, 1)[:, None]), dim=1)  # fmt: skip

    def reward(self, env: Env) -> torch.Tensor:
        """Return progress and terminal outcome reward."""
        return self.reward_value / env.dt

    def done(self, env: Env) -> torch.Tensor:
        """End successful or unsafe worlds."""
        return self.won | self.failed


UR10_PARTICLE_PUSH = EnvConfig(
    num_envs=1,
    dt=1 / 60,
    devices={"robot": SimDriver},
    scene=build_scene,
    physics=NewtonConfig(substeps=3),
    components={"sweep": Sweep},
    actions=Action(Sweep.apply, device="robot", bound=1.0),
    observations={
        "policy": [Observation(Sweep.policy, pure=True)],
        "heightmap": [Observation(Sweep.heightmap, pure=True)],
        "critic": [Observation(Sweep.critic, pure=True)],
    },
    rewards={"push": Reward(Sweep.reward, weight=1.0)},
    terminations={"finished": Termination(Sweep.done), "timeout": Termination.after_steps(12 * 60)},
    resets={"scene": Reset(Sweep.reset_scene)},
)
