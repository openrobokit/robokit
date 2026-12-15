"""Pour granular media between two cups with a Franka Panda."""

import math
import os
from pathlib import Path
from typing import Dict, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import NewtonConfig, ParticleMaterial, Sim, SimDriver, mjcf_scene
from robokit.xform.warp.torch_wrappers import (
    quaternion_apply,
    quaternion_invert,
    quaternion_multiply,
    quaternion_to_matrix,
)


_HOME = (-1.07505691, 0.76868522, 0.53213346, -2.93226814, 2.50670838, 1.40047050, 0.21146376)
_SOURCE = (0.042, 0.042, 0.110, 0.007, 0.009)
_RECEIVER = (0.140, 0.140, 0.065, 0.009, 0.009)
_SUCCESS = 0.70


class PourDriver(SimDriver):
    """Control the seven arm joints and the fingers together."""

    def __init__(self, sim: Sim):
        super().__init__(sim)
        self.joint_names = (*self.joint_names[:7], "gripper")


def build_scene() -> Scene:
    """Build hollow rigid cups and a coupled material, its particles' offsets in the cup as numeric `pour/fill`."""
    robot = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH, prefix="robot/")
    hand = robot.body("robot/panda_hand")
    hand.add_body(name="robot/tcp", pos=(0, 0, 0.107))
    for side in ("left", "right"):
        for pad in robot.body(f"robot/panda_{side}finger").geoms:
            pad.friction[0] = 2.0
    spec = mjcf_scene.build_scene_spec([(robot, (0, 0, 0, 1, 0, 0, 0))], floor=False, timestep=1 / 240)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for joint, kp, kd, effort in zip(
        spec.joints, (1000, 1000, 750, 750, 300, 300, 300, 800, 800),
        (20, 20, 4, 4, 2, 2, 2, 40, 40), (87, 87, 87, 87, 12, 12, 12, 40, 40),
    ):  # fmt: skip
        actuator = spec.add_actuator(
            name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=joint.range,
            forcerange=(-effort, effort),
        )  # fmt: skip
        actuator.set_to_position(kp=kp, kv=kd)
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.637, 0.48, 0.05), pos=(0.5, 0, -0.05))
    spec.worldbody.add_geom(name="spill_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=(0, 0, -1.05), size=(2, 2, 0.1))
    for name, dimensions, origin, color, friction in (
        ("source", _SOURCE, (0.5, 0, 0), (0.25, 0.50, 0.75, 1), 2.0),
        ("receiver", _RECEIVER, (0.5, -0.18, 0), (0.78, 0.35, 0.22, 1), 0.8),
    ):
        width, depth, inside, wall, bottom = dimensions
        a, b, rim = width / 2, depth / 2, inside + bottom
        panels = [
            ((0, 0, bottom / 2), (a + wall, b + wall, bottom / 2)),
            *(
                (pos, (wall / 2, b + wall, rim / 2))
                for pos in ((a + wall / 2, 0, rim / 2), (-a - wall / 2, 0, rim / 2))
            ),
            *((pos, (a, wall / 2, rim / 2)) for pos in ((0, b + wall / 2, rim / 2), (0, -b - wall / 2, rim / 2))),
        ]
        body = spec.worldbody.add_body(name=name + "/cup", pos=origin, mocap=name == "receiver")
        if name == "source":
            body.add_freejoint(name="source/dofs")
        volume = sum(8 * a * b * c for _, (a, b, c) in panels)
        for i, (position, half) in enumerate(panels):
            body.add_geom(
                name=f"{name}/panel{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=position, size=half,
                density=0.05 / volume if name == "source" else 600.0, friction=(friction, 0.005, 0.001), rgba=color,
                margin=0.004, gap=0.002,
            )  # fmt: skip
    rng = np.random.default_rng(0)
    spacing = 0.006
    xy = (np.arange(6) - 2.5) * (0.035 / 6)
    z = 0.014 + np.arange(13) * (0.075 / 13)
    fill = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), axis=-1).reshape(-1, 3)
    fill += rng.uniform(-0.0009, 0.0009, size=fill.shape)
    spec.add_numeric(name="pour/fill", data=fill.ravel())  # for `Transfer`'s resets
    model = spec.compile()
    home = np.array((*_HOME, 0.04, 0.04))
    initial = {"qpos": np.r_[home, model.qpos0[9:]], "ctrl": home}
    medium = ParticleMaterial(
        fill + np.array((0.5, 0, 0)), 0.5 * spacing, 1500.0, 0.015, ("spill_floor",), ("source/cup", "receiver/cup"),
        proxy_mass_scale=1000.0, proxy_mode="staggered", substeps=2, max_active_cells=2048,
    )  # fmt: skip
    return Scene(model, data=initial, deformable=medium, njmax=2560, nconmax=400)


class Transfer(Component):
    """Track delayed finger targets, media occupancy, and terminal pouring outcomes, with resets from a local bank."""

    def __init__(self, env: Env):
        path = os.environ.get("ROBOKIT_FRANKA_POUR_RESET_DATASET")
        if not path:
            raise ValueError("Set ROBOKIT_FRANKA_POUR_RESET_DATASET to a local Franka Pour reset dataset file")
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("format") != "franka_pour_reset_dataset" or payload.get("schema_version") != 12:
            raise ValueError("Franka Pour expects a schema 12 reset dataset")
        values = payload["states"]
        widths = {
            "arm_joint_position": 7, "arm_joint_velocity": 7, "finger_joint_position": 2, "finger_joint_velocity": 2,
            "finger_joint_target": 2, "source_root_pose": 7, "source_root_velocity": 6, "target_root_pose": 7,
        }  # fmt: skip
        count = len(values["arm_joint_position"])
        if not count or any(
            values[k].shape != (count, d) or not torch.isfinite(values[k]).all() for k, d in widths.items()
        ):
            raise ValueError("Franka Pour reset rows must have matching counts and finite robot and cup states")
        sim, reference = env.sim, env.sim.data.torch.qpos
        self.rows: Dict[str, torch.Tensor] = {k: values[k].to(reference) for k in widths}
        """The bank's robot, cup and finger-target states, a row per start."""
        self.robot, self.source = env.sim.entity("robot"), env.sim.entity("source")
        self.positions = wp.to_torch(sim.deformable.positions)
        self.velocities = wp.to_torch(sim.deformable.velocities)
        self.fill = reference.new_tensor(sim.mjm.numeric("pour/fill").data.reshape(-1, 3))
        """The particles' offsets in the source cup."""
        q = self.robot.data.joint_pos
        self.arm_filter = torch.zeros_like(q[:, :7])
        self.grip = torch.full_like(q[:, 7:8], 0.04)
        self.cost = q.new_zeros(len(q))
        self.outcome = torch.zeros_like(self.cost)
        self.success = torch.zeros_like(self.cost, dtype=torch.bool)
        self.failure = torch.zeros_like(self.success)
        self.release = torch.zeros_like(self.cost)
        self.home = q.new_tensor(_HOME)
        self.grasp_offset = q.new_tensor((0, 0, 0.083))
        turns = torch.arange(4, device=q.device, dtype=q.dtype) * (math.pi / 4)
        rotations = torch.stack((turns.cos(), torch.zeros_like(turns), torch.zeros_like(turns), turns.sin()), dim=1)
        grasp = q.new_tensor((2**-0.5, 0, 2**-0.5, 0)).expand_as(rotations)
        self.grasp_rotations = quaternion_multiply(rotations, grasp.contiguous())
        self.delivered = torch.zeros_like(self.cost)
        self.spilled = torch.zeros_like(self.cost)

    def reset_scene(self, env: Env, mask: torch.Tensor):
        """Restore selected cup, robot and fluid states from the external bank."""
        mdp.reset_sim(env, mask)
        keys, target_id = self.rows, int(env.sim.mjm.body("receiver/cup").mocapid[0])
        indices = torch.randint(len(keys["arm_joint_position"]), mask.shape, device=mask.device)
        states = {k: values[indices] for k, values in keys.items()}
        q = torch.cat((states["arm_joint_position"], states["finger_joint_position"]), dim=-1)
        qd = torch.cat((states["arm_joint_velocity"], states["finger_joint_velocity"]), dim=-1)
        self.robot.write_joint_state_to_sim(q, qd, mask)
        source, target = (states[key][:, [0, 1, 2, 6, 3, 4, 5]] for key in ("source_root_pose", "target_root_pose"))
        self.source.write_root_link_pose_to_sim(source, mask)
        self.source.write_root_link_velocity_to_sim(states["source_root_velocity"], mask)
        data = env.sim.data.torch
        for output, value in ((data.mocap_pos[:, target_id], target[:, :3]),
                              (data.mocap_quat[:, target_id], target[:, 3:])):  # fmt: skip
            output.copy_(torch.where(mask[:, None], value, output))
        fingers = states["finger_joint_target"]
        data.ctrl.copy_(torch.where(mask[:, None], torch.cat((q[:, :7], fingers), dim=1), data.ctrl))
        self.grip.copy_(torch.where(mask[:, None], fingers[:, :1], self.grip))
        particles = (
            quaternion_apply(
                source[:, None, 3:].expand(-1, len(self.fill), -1).contiguous(),
                self.fill.expand(len(mask), -1, -1).contiguous(),
            )
            + source[:, None, :3]
        )
        self.positions.copy_(torch.where(mask[:, None, None], particles, self.positions))
        self.arm_filter.masked_fill_(mask[:, None], 0)
        for value in (self.success, self.failure, self.release, self.cost, self.outcome, self.delivered, self.spilled):
            value.masked_fill_(mask, 0)

    def apply(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Filter relative joint targets and the binary gripper command."""
        action = torch.nan_to_num(action, nan=0.0).clamp(-1.0, 1.0)
        self.arm_filter.lerp_(action[:, :7] * 0.03, 0.2)
        self.grip.lerp_(torch.where(action[:, 7:] < 0.0, 0.021, 0.04), 1.0 - 0.8 ** (1.0 / 3.0))
        q = self.robot.data.joint_pos
        limits = self.robot.data.soft_joint_pos_limits[:7]
        target = (q[:, :7] + self.arm_filter).clamp(limits[:, 0], limits[:, 1])
        self.cost.copy_(1.0e-4 * (action.square() + (action - env.last_action).square()).sum(dim=1))
        return torch.cat((target, self.grip.expand(-1, 2)), dim=1)

    def _cup_data(
        self, env: Env
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        data, target = env.sim.data.torch, int(env.sim.mjm.body("receiver/cup").mocapid[0])
        p = torch.stack((data.xpos[:, self.source.root_body], data.mocap_pos[:, target]), dim=1)
        q_wxyz = torch.stack((data.xquat[:, self.source.root_body], data.mocap_quat[:, target]), dim=1)
        points = self.positions[:, None] - p[:, :, None]
        inverse = quaternion_invert(q_wxyz.contiguous())
        local = quaternion_apply(inverse[:, :, None].expand(*points.shape[:-1], 4).contiguous(), points.contiguous())
        lower = local.new_tensor(((-0.021, -0.021, 0.009), (-0.070, -0.070, 0.009)))
        upper = local.new_tensor(((0.021, 0.021, 0.119), (0.070, 0.070, 0.074)))
        contained = ((local >= lower[:, None] - 0.003) & (local <= upper[:, None] + 0.003)).all(-1)
        source, target = contained.unbind(1)
        target = target & ~source
        spill = (self.positions[..., 2] <= 0.004) & ~source & ~target
        return p, q_wxyz, inverse, local, source, target, spill

    def step(self, env: Env):
        """Score immediate transfer and unsafe spills using simulated material positions."""
        p, q_wxyz, _, local, _, target, spill = self._cup_data(env)
        data = env.sim.data.torch
        limits = self.robot.data.soft_joint_pos_limits
        q, qd = self.robot.data.joint_pos, self.robot.data.joint_vel
        bounds_lo = self.positions.new_tensor((-1.0, -1.0, -1.10))
        bounds_hi = self.positions.new_tensor((1.50, 1.0, 1.50))
        escaped = ~((self.positions >= bounds_lo) & (self.positions <= bounds_hi)).flatten(1).all(1)
        invalid = ~((q >= limits[:, 0] - 0.05) & (q <= limits[:, 1] + 0.05) & (qd.abs() <= 20)).all(1)
        speed = self.source.data.root_link_vel_w
        invalid |= (speed[:, :3].norm(dim=1) > 10) | (speed[:, 3:].norm(dim=1) > 50)
        invalid |= ~torch.isfinite(speed).all(1) | ~torch.isfinite(self.velocities).flatten(1).all(1)

        # Separate the outer boxes on either cup axis or any cross product of the six axes.
        basis = quaternion_to_matrix(q_wxyz).transpose(-1, -2)
        cross = torch.linalg.cross(
            basis[:, 0, :, None].expand(-1, 3, 3, -1), basis[:, 1, None, :].expand(-1, 3, 3, -1), dim=-1
        )
        directions = torch.cat((basis.flatten(1, 2), cross.flatten(1, 2)), dim=1)
        half = p.new_tensor(((0.028, 0.028, 0.0595), (0.079, 0.079, 0.037)))
        centers = p + basis[:, :, 2] * half[:, 2, None]
        offset = torch.einsum("ni,nai->na", centers[:, 1] - centers[:, 0], directions).abs()
        radius = torch.einsum("ncji,nai->ncaj", basis, directions).abs() * (half[:, None] + 0.0005)
        overlap = (offset <= radius.sum(dim=(1, 3))).all(1)
        self.delivered.copy_(target.float().mean(1))
        self.spilled.copy_(spill.float().mean(1))
        self.failure.copy_(
            escaped | invalid | overlap | (self.spilled > 0.10) | ~torch.isfinite(local).flatten(1).all(1)
        )
        self.success.copy_((self.delivered >= _SUCCESS) & ~self.failure)
        self.outcome.copy_(5.0 * self.success.float() - self.failure.float())
        grasp = p[:, 0] + quaternion_apply(q_wxyz[:, 0].contiguous(), self.grasp_offset.expand(len(q), -1).contiguous())
        gap = (data.xpos[:, env.sim.mjm.body("robot/tcp").id] - grasp).norm(dim=1)
        released = (p[:, 0, 2] > 0.05) & ((gap > 0.018) | (self.grip[:, 0] > 0.027))
        self.release.copy_(torch.where(released, self.release + env.dt, 0.0))

    def policy(self, env: Env) -> torch.Tensor:
        """Return robot state, cup poses, grasp alignment and the previous applied action."""
        data = env.sim.data.torch
        q, qd = self.robot.data.joint_pos, self.robot.data.joint_vel
        p, orient, inverse, _, _, _, _ = self._cup_data(env)
        tip = env.sim.mjm.body("robot/tcp").id
        tip_p, tip_q = data.xpos[:, tip], data.xquat[:, tip]
        grasp_p = self.grasp_offset - quaternion_apply(inverse[:, 0].contiguous(), tip_p - p[:, 0])
        cup_q = orient[:, 0:1].expand(-1, 4, -1).contiguous()
        aim = quaternion_multiply(cup_q, self.grasp_rotations.expand_as(cup_q).contiguous())
        orientations = quaternion_multiply(quaternion_invert(aim), tip_q[:, None].expand_as(aim).contiguous())
        row = orientations[..., 0].abs().argmax(1, keepdim=True)
        error = orientations.gather(1, row[..., None].expand(-1, 1, 4)).squeeze(1)
        to_target = quaternion_apply(inverse[:, 0].contiguous(), p[:, 1] - p[:, 0])
        time = (1 - env.steps[:, None].float() / round(12 / env.dt)).clamp(0, 1)
        orient = torch.cat((tip_q[:, None], orient, error[:, None]), dim=1)
        orient = torch.where(orient[..., :1] < 0, -orient, orient).roll(-1, dims=-1)
        state = torch.cat((
            0.3 * (q[:, :7] - self.home), 0.05 * qd[:, :7], time, torch.full_like(time, _SUCCESS),
            tip_p, orient[:, 0], p[:, 0], orient[:, 1], p[:, 1], orient[:, 2],
            10 * grasp_p, orient[:, 3], 5 * to_target, 25 * q[:, 7:], 5 * qd[:, 7:],
            25 * self.grip, 250 * (q[:, 7:] - self.grip).clamp_min(0), 0.2 * env.action,
        ), dim=1)  # fmt: skip
        return torch.nan_to_num(state, nan=0.0, posinf=2.0, neginf=-2.0)

    def media(self, env: Env) -> torch.Tensor:
        """Summarize contained and airborne material without ordering the particles."""
        _, _, inverse, local, source, target, spill = self._cup_data(env)
        data = env.sim.data.torch
        airborne = ~(source | target | spill)
        count = torch.stack((source.sum(1), airborne.sum(1)), dim=1)
        weights = torch.stack((source, airborne), dim=1)[..., None] / count[..., None, None].clamp_min(1)
        centroid = (local * weights).sum(2)
        velocity = (self.velocities[:, None] * weights).sum(2)
        rigid = self.source.data.root_link_vel_w
        linear, angular = rigid[:, :3], rigid[:, 3:]
        offset = quaternion_apply(data.xquat[:, self.source.root_body].contiguous(), centroid[:, 0].contiguous())
        rigid_velocity = linear + torch.cross(angular, offset, dim=1)
        velocity[:, 0] -= rigid_velocity
        velocity = quaternion_apply(inverse.contiguous(), velocity)
        velocity = torch.where(count[..., None] > 0, velocity, 0)
        fractions = torch.stack((source, target, spill), dim=1).float().mean(2)
        ratios = torch.cat(((2 * linear).clamp(-2, 2), (0.26 * angular).clamp(-2, 2), fractions,
                           centroid[:, 0] / 0.12, velocity[:, 0] / 2, centroid[:, 1] / 0.30,
                           velocity[:, 1] / 2, airborne.float().mean(1, keepdim=True)), dim=1)  # fmt: skip
        return torch.nan_to_num(ratios, nan=0.0, posinf=2.0, neginf=-2.0).clamp(-2, 2)

    def privileged(self, env: Env) -> torch.Tensor:
        """Report the fraction of each privileged dwell period already elapsed."""
        success = self.success.float() / max(1, math.ceil(0.15 / env.dt))
        return torch.stack((success, (self.release / 0.05).clamp(0, 1)), dim=1)

    def reward(self, env: Env) -> torch.Tensor:
        """Return sparse terminal rewards and action penalties."""
        return self.outcome / env.dt - self.cost

    def done(self, env: Env) -> torch.Tensor:
        """Terminate when pouring succeeds or a material or robot safety limit is crossed."""
        return self.success | self.failure


FRANKA_POUR = EnvConfig(
    num_envs=2,
    dt=1 / 30,
    devices={"robot": PourDriver},
    scene=build_scene,
    physics=NewtonConfig(substeps=3),
    components={"transfer": Transfer},
    actions=Action(Transfer.apply, device="robot", bound=1.0),
    observations={
        "policy": [Observation(Transfer.policy, pure=True)],
        "media": [Observation(Transfer.media, pure=True)],
        "privileged": [Observation(Transfer.privileged, pure=True)],
    },
    rewards={"pour": Reward(Transfer.reward, weight=1.0)},
    terminations={"finished": Termination(Transfer.done), "timeout": Termination.after_steps(12 * 30)},
    resets={"scene": Reset(Transfer.reset_scene)},
)
