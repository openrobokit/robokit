"""Two Franka arms loosen pre-threaded laces by gripping and pulling both free tails."""

import math
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import NewtonConfig, Rod, Rods, Sim, SimDriver, mjcf_scene
from robokit.tasks.gripper.panda_tabletop import add_panda_drives


_SIDES = ("left", "right")
_OPEN, _CLOSED = 0.010, 0.001
_STARTS = (
    (0.267, -0.277, -0.510, -2.681, 0.871, 2.543, -0.080, _OPEN, _OPEN),
    (-0.379, -0.307, 0.462, -2.726, -0.931, 2.646, 1.577, _OPEN, _OPEN),
)


def _shoe(fixture: mujoco.MjsBody) -> Rods:
    """Form leather panels with enclosed circular eyelets and add independently routed flexible laces."""
    capsule, box = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_BOX
    body_color = (0.19, 0.29, 0.38, 1)
    eyelet_color = (0.51, 0.49, 0.45, 1)
    fixture.add_geom(type=box, pos=(0, -0.019, 0.031), size=(0.060, 0.120, 0.016), rgba=(0.09, 0.12, 0.16, 1))
    fixture.add_geom(
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=(0, -0.077, 0.054), size=(0.059, 0.067, 0.048), rgba=body_color
    )
    fixture.add_geom(type=box, pos=(0, 0.025, 0.074), size=(0.023, 0.060, 0.009), rgba=body_color)
    angles = np.linspace(0.0, math.tau, 13)
    ring = np.stack((0.0065 * np.cos(angles), 0.0065 * np.sin(angles), np.zeros_like(angles)), axis=1)
    cables = {}
    for side, sign in zip(_SIDES, (-1, 1)):
        fixture.add_geom(type=box, pos=(sign * 0.050, 0.013, 0.045), size=(0.012, 0.090, 0.019), rgba=body_color)
        for row, y in enumerate(np.linspace(-0.068, 0.064, 7)):
            eyelet = ring + np.array((-sign * 0.033, y, 0.101))
            for segment, (a, b) in enumerate(zip(eyelet[:-1], eyelet[1:])):
                fixture.add_geom(
                    name=f"{side}_eyelet_{row}_{segment}", type=capsule, fromto=(*a, *b), size=(0.0013, 0, 0),
                    friction=(0.45, 0.01, 0.0001), rgba=eyelet_color,
                )  # fmt: skip
        # The anchored end enters the fourth eyelet below its lip and crosses the throat before ending on the far side.
        t = np.array([
            (-0.033, -0.002, 0.087), (-0.033, -0.002, 0.124), (-0.019, 0.009, 0.130),
            (0.012, 0.021, 0.121), (0.020, 0.008, 0.112), (0.014, -0.002, 0.119),
            (-0.006, 0.005, 0.128), (-0.006, -0.013, 0.131), (0.021, -0.022, 0.116),
            (0.036, -0.027, 0.095), (0.055, -0.026, 0.076),
        ])  # fmt: skip
        t[:, 0] *= sign
        t[2:, 1] += sign * 0.004
        t[2:-1, 2] += sign * 0.003
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))]
        samples = np.linspace(0, distance[-1], 80)
        points = np.stack([np.interp(samples, distance, column) for column in t.T], axis=1)
        cables[side] = Rod(
            points=[(float(x), float(y), float(z)) for x, y, z in points],
            radius=0.0015,
            density=1200.0,
            anchor_first=True,
            tip_length=0.050,
            inertia_regularization=1.0e-6,
        )
    return Rods(cables)


def build_scene() -> Scene:
    """Two existing Panda arms and a procedural shoe for coupled Newton MJWarp and VBD physics (10 substeps)."""
    robots = [
        (mjcf_scene.build_robot_spec(franka_panda.URDF_PATH, prefix=f"{side}/"), frame)
        for side, frame in zip(_SIDES, ((-0.525, 0.023, -0.09, 1, 0, 0, 0), (0.508, -0.002, -0.089, 0, 0, 0, 1)))
    ]
    spec = mjcf_scene.build_scene_spec(robots, floor=True, timestep=1 / 120)
    fixture = spec.worldbody.add_body(name="shoe", pos=(0, 0, 0), mocap=True)
    rods = _shoe(fixture)
    for side in _SIDES:
        prefix = f"{side}/"
        add_panda_drives(spec, prefix)
        for body in spec.bodies:
            if body.name.startswith(prefix):
                body.gravcomp = 1.0
        for i in range(1, 8):
            drive = spec.actuator(f"{prefix}panda_joint{i}_drive")
            kp, kd = ((600, 50), (600, 50), (600, 50), (600, 50), (250, 30), (150, 25), (50, 15))[i - 1]
            drive.set_to_position(kp=kp, kv=kd)
        for finger, local in enumerate(_SIDES, start=1):
            drive = spec.actuator(f"{prefix}panda_finger_joint{finger}_drive")
            drive.set_to_position(kp=8000, kv=100)
            for geom in spec.body(f"{prefix}panda_{local}finger").geoms:
                if geom.contype or geom.conaffinity:
                    geom.friction = (40.0, 0.005, 0.0001)
        spec.body(f"{prefix}panda_hand").add_site(name=f"{prefix}lace_tcp", pos=(0, 0, 0.1034))
    spec.add_key(name="home", qpos=[*_STARTS[0], *_STARTS[1]], ctrl=[*_STARTS[0], *_STARTS[1]])
    spec.worldbody.add_camera(name="shoe", pos=(0.45, -0.56, 0.43), xyaxes=(0.80, 0.60, 0, -0.35, 0.47, 0.81), fovy=42)
    return Scene(spec, key="home", deformable=rods, njmax=512, nconmax=256)


class _Driver(SimDriver):
    def __init__(self, sim: Sim):
        super().__init__(sim)
        self.joint_names = tuple(
            f"{side}/{channel}" for side in _SIDES for channel in ("x", "y", "z", "rx", "ry", "rz", "grip")
        )


class Cartesian(Component):
    """Apply planar-independent Cartesian increments to two 7-DoF arms and rate-limit their grippers."""

    def __init__(self, env: Env):
        model, q = env.sim.mjm, env.sim.data.torch.qpos
        self.home = q.new_tensor(_STARTS).reshape(18)
        """Both arms' starting joints and fingers."""
        self.arms = torch.as_tensor(
            [[model.joint(f"{side}/panda_joint{i}").id for i in range(1, 8)] for side in _SIDES], device=q.device
        )
        """Each arm's seven joints `(2, 7)`."""
        self.tips = (model.site("left/lace_tcp").id, model.site("right/lace_tcp").id)
        self.hands = (model.body("left/panda_hand").id, model.body("right/panda_hand").id)
        self.hand_roots = (int(model.body_rootid[self.hands[0]]), int(model.body_rootid[self.hands[1]]))
        self.scales = q.new_tensor(((0.005, 0.005, 0.005, 0.01, 0.01, 0.01),
                                    (-0.005, -0.005, 0.005, -0.01, -0.01, 0.01)))  # fmt: skip
        self.damping = 0.0025 * torch.eye(6, device=q.device)
        self.low, self.high = q.new_tensor(env.sim.mjm.actuator_ctrlrange).T

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """One six-axis increment and one binary close/open command for each arm."""
        sim = env.sim
        sim.kinematics()
        data = sim.data.torch
        action = action.reshape(env.num_envs, 2, 7)
        tcp = data.site_xpos[:, self.tips]
        axis, anchor = data.xaxis[:, self.arms], data.xanchor[:, self.arms]
        jacobian = torch.cat((torch.linalg.cross(axis, tcp[:, :, None] - anchor), axis), dim=-1)
        increment = self.scales * action[..., :6]
        system = jacobian.transpose(-1, -2) @ jacobian + self.damping
        task_step, _ = torch.linalg.solve_ex(system, increment[..., None])
        dq = (jacobian @ task_step).squeeze(-1)
        q = data.qpos.reshape(env.num_envs, 2, 9)
        previous = data.ctrl.reshape_as(q)[..., 7:]
        goal = torch.where(action[..., 6:] < 0, _CLOSED, _OPEN)
        finger_goal = previous + (goal - previous).clamp(-0.04 * env.dt, 0.04 * env.dt)
        return torch.cat((q[..., :7] + dq, finger_goal), dim=-1).flatten(1).clamp(self.low, self.high)


def _tail_state(env: Env) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data, arms = env.sim.data.torch, env.component(Cartesian)
    rods = env.sim.deformable
    centers = torch.stack([rods.positions(side) for side in _SIDES], dim=1)
    velocities = torch.stack([rods.velocities(side)[:, -3:, :3].mean(dim=1) for side in _SIDES], dim=1)
    tcp = data.site_xpos[:, arms.tips]
    ang, lin = data.cvel[:, arms.hands].split(3, dim=-1)
    lin = lin + torch.linalg.cross(ang, tcp - data.subtree_com[:, arms.hand_roots])
    return centers, centers[:, :, -3:].mean(dim=2) - tcp, velocities - lin


def _reset(env: Env, mask: torch.Tensor):
    if not mask.is_cuda and not mask.any():
        return
    mdp.reset_sim(env, mask)
    data = env.sim.data.torch
    q = env.component(Cartesian).home.expand(env.num_envs, -1).clone().reshape(env.num_envs, 2, 9)
    q[..., :7] += 0.04 * (torch.rand_like(q[..., :7]) - 0.5)
    data.qpos.copy_(torch.where(mask[:, None], q.flatten(1), data.qpos))
    data.ctrl.copy_(torch.where(mask[:, None], q.flatten(1), data.ctrl))
    shoe = data.mocap_pos[:, int(env.sim.mjm.body("shoe").mocapid[0])]
    offset = torch.cat((0.04 * (torch.rand_like(shoe[:, :2]) - 0.5), torch.zeros_like(shoe[:, 2:])), dim=1)
    shoe.copy_(torch.where(mask[:, None], offset, shoe))
    env.sim.deformable.translate(mask, offset)


class Pull(Component):
    """Score cooperative physical grasps and outward travel without crediting passive motion."""

    def __init__(self, env: Env):
        q = env.sim.data.torch.qpos
        pads = [(f"{side}/panda_{finger}finger", side, slice(-3, None)) for side in _SIDES for finger in _SIDES]
        self.contacts = env.sim.deformable.contact_sensor(pads)
        """Each arm's two finger bodies' distances to its lace's last three segments."""
        self.sides = q.new_tensor((-1.0, 1.0))
        self.gaps = q.new_full((env.num_envs, 3, 4), 0.002)
        self.filtered = q.new_zeros((env.num_envs, 2))
        self.best = q.new_full((env.num_envs, 2), -torch.inf)
        self.loaded = q.new_zeros((env.num_envs, 2))
        self.best_alignment = q.new_zeros((env.num_envs, 2))
        self.previous_grasp = torch.zeros(env.num_envs, dtype=torch.bool, device=q.device)
        self.reached = torch.zeros_like(self.previous_grasp)
        self.score = q.new_zeros(env.num_envs)

    def reset(self, mask: torch.Tensor):
        self.gaps.masked_fill_(mask[:, None, None], 0.002)
        self.filtered.masked_fill_(mask[:, None], 0.0)
        self.best.masked_fill_(mask[:, None], -torch.inf)
        self.loaded.masked_fill_(mask[:, None], 0.0)
        self.best_alignment.masked_fill_(mask[:, None], 0.0)
        self.previous_grasp.masked_fill_(mask, False)
        self.reached.masked_fill_(mask, False)
        self.score.masked_fill_(mask, 0.0)

    def step(self, env: Env):
        centers, separation, relative_velocity = _tail_state(env)
        hand = env.sim.data.torch.qpos.reshape(env.num_envs, 2, 9)[..., 7:]
        close = ((_OPEN - hand).mean(dim=2) / (_OPEN - _CLOSED)).clamp(0, 1)
        gaps = self.contacts.read()
        self.gaps.copy_(torch.roll(self.gaps, shifts=-1, dims=1))
        self.gaps[:, -1].copy_(gaps)
        distance_from_contact = gaps.clamp_min(0.0) + (-gaps - 0.001).clamp_min(0.0)
        contact = ((distance_from_contact.reshape(-1, 2, 2) / 0.0005).square().sum(dim=-1)).neg().exp()
        slip = 1 - (relative_velocity.norm(dim=-1) / 0.08).tanh()
        grasp = contact * close * slip
        self.filtered.lerp_(grasp, 1.0 - math.exp(-env.dt / 0.10))
        bilateral = ((grasp >= 0.2) & (self.filtered >= 0.2)).all(dim=1)
        seam = centers[:, :, 0].mean(dim=1)
        tails = centers[:, :, -3:, 0].mean(dim=2)
        outward = (tails - seam[:, None, 0]) * self.sides
        progress = (outward - torch.where(self.best.isfinite(), self.best, outward)).clamp_min(0.0)
        self.best.copy_(torch.maximum(self.best, outward))
        advance = progress * (bilateral & self.previous_grasp)[:, None]
        self.loaded.add_(advance)
        self.previous_grasp.copy_(bilateral)
        throat = ((centers[:, :, 1:] - seam[:, None, None]).norm(dim=-1) < 0.025).sum(dim=2)
        self.reached.copy_((throat <= 15).all(dim=1) & (outward >= 0.09).all(dim=1) & (self.loaded >= 0.025).all(dim=1))
        distance = separation.norm(dim=-1)
        position = (-(distance / 0.015).square()).exp()
        approach = 0.75 * position + 0.25 * close * (distance < 0.01)
        alignment = (approach - self.best_alignment).clamp_min(0.0)
        self.best_alignment.copy_(torch.maximum(self.best_alignment, approach))
        action = env.action.reshape(env.num_envs, 2, 7)[..., :6]
        change = action - env.last_action.reshape(env.num_envs, 2, 7)[..., :6]
        self.score.copy_(
            10 * advance.mean(dim=1) / (0.025 * env.dt) + alignment.mean(dim=1) / env.dt
            + 0.5 * (self.filtered.mean(dim=1) + self.filtered.amin(dim=1)) + 5 * self.reached / env.dt
            - 0.001 * (action.square() + change.square()).sum(dim=(1, 2))
        )  # fmt: skip

    def success(self, env: Env) -> torch.Tensor:
        """Both tails were pulled under load and left the knot throat."""
        return self.reached

    def reward(self, env: Env) -> torch.Tensor:
        """The current task reward rate."""
        return self.score

    def observation(self, env: Env) -> torch.Tensor:
        """The arms' proprioception, tip-to-tail state, three contact frames, and last control."""
        data = env.sim.data.torch
        arms = env.component(Cartesian)
        q = data.qpos.reshape(env.num_envs, 2, 9) - arms.home.reshape(1, 2, 9)
        qd = data.qvel.reshape(env.num_envs, 2, 9)[..., :7]
        grip = env.action.reshape(env.num_envs, 2, 7)[..., 6]
        grip_target = torch.where(grip < 0, _CLOSED, _OPEN)
        grip_error = ((data.qpos.reshape_as(q)[..., 7] - grip_target) / (_OPEN - _CLOSED)).clamp(0, 1)
        _, separation, relative_speed = _tail_state(env)
        R_world_base = data.xmat[:, arms.hand_roots].reshape(env.num_envs, 2, 3, 3)
        separation = (R_world_base.mT @ separation[..., None]).squeeze(-1)
        return mdp.pack_observation(
            env.num_envs, q[..., :7], 0.05 * qd, grip_error, 10 * separation, self.gaps / 0.002, 10 * relative_speed.norm(dim=-1),
            env.action,
        )  # fmt: skip


PANDA_SHOELACE = EnvConfig(
    num_envs=32,
    dt=1 / 30,
    physics=NewtonConfig(substeps=10),
    scene=build_scene,
    devices={"arms": _Driver},
    components={"cartesian": Cartesian, "pull": Pull},
    actions=Action(Cartesian.targets, device="arms", clip=1.0),
    observations={
        "policy": [Observation(Pull.observation, pure=True)],
        "critic": [Observation(Pull.observation, pure=True)],
    },
    rewards={"pull": Reward(Pull.reward, weight=1.0)},
    terminations={"success": Termination(Pull.success), "timeout": Termination.after_steps(300)},
    resets={"scene": Reset(_reset)},
)


__all__ = ["PANDA_SHOELACE"]
