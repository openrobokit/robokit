"""Rotate a valve around its vertical axle with a three-finger D'Claw."""

import math
from dataclasses import replace
from typing import Optional

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import RenderConfig, SimDriver, mjcf_scene


JOINTS = tuple(f"joint_f{finger}_{index}" for index in range(3) for finger in range(1, 4))
"""The claw's joints, joint-major."""
TIPS = tuple(f"hand/link_f{finger}_head" for finger in range(1, 4))


def build_scene(*, level: int) -> Scene:
    """Place a fixed D'Claw above a configurable set of valve handles; numeric `dclaw_valve/level`: `level`."""
    from robokit.assets.robots.end_effectors.dclaw_gripper import URDF_PATH

    rng = np.random.default_rng(0)
    spokes = 3 if level == 0 else int(rng.integers(3, 6))
    spacing = 2 * math.pi / spokes
    angles = np.arange(spokes) * spacing
    if level >= 2:
        # A bounded perturbation keeps every handle at least 30 degrees from the next.
        jitter = (spacing - math.pi / 6) / 2
        angles += rng.uniform(-jitter, jitter, size=spokes)
    length, radius = 0.0617, 0.0195
    if level >= 3:
        length, radius = np.array([length, radius]) * np.maximum(rng.normal(1, 0.1, size=2), 0.5)

    robot = mjcf_scene.build_robot_spec(URDF_PATH, prefix="hand/")
    for mesh in robot.meshes:
        mesh.file = str(URDF_PATH.parent / mesh.file)
    for body in robot.bodies[1:]:
        body.gravcomp = 1
    spec = mjcf_scene.build_scene_spec([(robot, (0, 0, 0.28, 0, 0, 1, 0))], timestep=0.01)
    for name in JOINTS:
        joint = f"hand/{name}"
        motor = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.set_to_position(kp=100, kv=10)
        motor.forcerange = (-20, 20)
        spec.joint(joint).armature = 0.01  # kp dt^2: MuJoCo's explicit stiffness stays stable on the light links
    for tip in TIPS:
        spec.body(tip).add_site(name=tip, size=(0.002, 0, 0), group=5)
    mount = spec.worldbody.add_body(name="mount", mocap=True)
    mount.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, 0, 0.015), size=(0.02, 0.02, 0.015))
    mount.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.046), size=(0.007, 0.016, 0))
    valve = mount.add_body(name="valve", pos=(0, 0, 0.07))
    valve.add_joint(name="turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1), damping=2, frictionloss=0.02)
    for i, angle in enumerate(angles):
        valve.add_geom(
            name=f"handle_{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(radius, 0, 0),
            fromto=(0, 0, 0, length * math.cos(angle), length * math.sin(angle), 0),
            rgba=(1, 0, 0, 1) if i == 0 else (0.95, 0.95, 0.95, 1), friction=(0.8, 0.005, 0.0001),
        )  # fmt: skip
    spec.worldbody.add_camera(name="policy", pos=(0.3, 0, 0.3), xyaxes=(0, 1, 0, -0.25, 0, 0.4), fovy=90)
    spec.add_numeric(name="dclaw_valve/level", data=[level])
    model = mjcf_scene.compile_with_lighting(spec)
    return Scene(model, cpu_state=True, step_refresh=True, njmax=208)


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """Spread the fingers around their start and turn the valve to a random angle."""
    valve = env.component(Valve)
    fingers = q.new_empty((len(q), len(valve.q_adr))).normal_(std=0.02, generator=rng)
    q[:, valve.q_adr] = valve.fingers + fingers
    q[:, valve.handle_q].uniform_(-math.pi, math.pi, generator=rng)
    return q


class Valve(Component):
    """The valve angle at reset and its requested rotation direction; the claw's and valve's coordinates."""

    def __init__(self, env: Env):
        model, q = env.sim.mjm, env.sim.data.torch.qpos
        self.initial_angle = q.new_zeros(env.num_envs)
        self.direction = q.new_ones(env.num_envs)
        self.q_adr = torch.tensor([int(model.joint(f"hand/{name}").qposadr[0]) for name in JOINTS], device=q.device)
        self.qd_adr = torch.tensor([int(model.joint(f"hand/{name}").dofadr[0]) for name in JOINTS], device=q.device)
        self.handle_q, self.handle_v = int(model.joint("turn").qposadr[0]), int(model.joint("turn").dofadr[0])
        self.tip_ids = torch.tensor([model.body(tip).id for tip in TIPS], device=q.device)
        self.radius = float(2 * model.geom("handle_0").size[1] - 0.01)
        """The fingertips' target distance from the axle: 1 cm inside the handles' ends."""
        self.level = int(model.numeric("dclaw_valve/level").data[0])
        self.fingers = q.new_tensor((0.7, -0.7, -0.7, 0, 0, 0, 0, 0, 0))
        """The fingers' start."""

    def initialize(self, env: Env, mask: torch.Tensor):
        """Place the valve station, record its initial angle, and sample its rotation direction."""
        data = env.sim.data.torch
        rand = torch.rand((env.num_envs, 4), device=env.device, dtype=data.qpos.dtype)
        pos, q_wxyz = data.mocap_pos[:, 0], data.mocap_quat[:, 0]
        yaw = (rand[:, 2] * 2 / 3 + 1 / 6) * math.pi
        q_wxyz[:, 0].copy_(torch.where(mask, (yaw / 2).cos(), q_wxyz[:, 0]))
        q_wxyz[:, 3].copy_(torch.where(mask, (yaw / 2).sin(), q_wxyz[:, 3]))
        pos[:, :2].copy_(torch.where(mask[:, None], 0.04 * rand[:, :2] - 0.02, pos[:, :2]))
        initial, direction = self.initial_angle, self.direction
        initial.copy_(torch.where(mask, data.qpos[:, self.handle_q], initial))
        if self.level == 4:
            direction.copy_(torch.where(mask, 2 * (rand[:, 3] > 0.5) - 1, direction))

    def position_target(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Command a finger offset of up to 0.1 radians from each current angle."""
        return env.sim.data.torch.qpos[:, self.q_adr] + 0.1 * action

    def observe(self, env: Env) -> torch.Tensor:
        """Read finger state, valve angle and rotation direction, and the station's world transform."""
        data = env.sim.data.torch
        angle = data.qpos[:, self.handle_q]
        tip = self.tip_ids
        T_world_tips = torch.cat([data.xpos[:, tip], data.xquat[:, tip]], dim=2)
        return mdp.pack_observation(
            env.num_envs, data.qpos[:, self.q_adr], data.qvel[:, self.qd_adr], T_world_tips,
            self.direction, angle, data.qvel[:, self.handle_v], angle.cos(), angle.sin(),
            data.mocap_pos[:, 0], data.mocap_quat[:, 0],
        )  # fmt: skip

    def reward(self, env: Env) -> torch.Tensor:
        """Reward fingertip placement, commanded rotation speed, and accumulated valve rotation."""
        data = env.sim.data.torch
        radial = (data.xpos[:, self.tip_ids, :2] - data.mocap_pos[:, :1, :2]).norm(dim=2)
        close = 1 - (10 * (radial - self.radius).norm(dim=1)).tanh()
        motion = (data.qpos[:, self.handle_q] - self.initial_angle) / (2 * math.pi)
        speed = data.qvel[:, self.handle_v] * self.direction
        return ((close + 4 * (5 * speed).tanh() + motion.clamp(-1, 1)) / 6).float()

    def success(self, env: Env) -> torch.Tensor:
        """The valve turned through the required angle in the requested direction."""
        turn = env.sim.data.torch.qpos[:, self.handle_q] - self.initial_angle
        threshold = math.pi * (0.5, 1, 1, 1, 2)[self.level]
        return turn * self.direction > threshold


LEVEL0 = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=Build(build_scene, level=0),
    devices={"hand": SimDriver},
    actions=Action(Valve.position_target, device="hand", clip=1),
    observations={"policy": [Observation(Valve.observe, pure=True)], "critic": [Observation(Valve.observe, pure=True)]},
    rewards={"rotation": Reward(Valve.reward, weight=20)},
    terminations={"timeout": Termination.after_steps(80), "success": Termination(Valve.success)},
    components={"joints": Use(mdp.SampleJointState, positions=_positions), "valve": Valve},
    resets={"joint_state": Reset(mdp.SampleJointState.sample), "valve": Reset(Valve.initialize)},
    skip_empty_reset=True,
)
LEVEL1 = replace(
    LEVEL0,
    scene=Build(build_scene, level=1),
    terminations={**LEVEL0.terminations, "timeout": Termination.after_steps(150)},
)
LEVEL2 = replace(LEVEL1, scene=Build(build_scene, level=2))
LEVEL3 = replace(LEVEL1, scene=Build(build_scene, level=3))
LEVEL4 = replace(
    LEVEL0,
    scene=Build(build_scene, level=4),
    terminations={**LEVEL0.terminations, "timeout": Termination.after_steps(300)},
)
LEVEL0_RGB = replace(  # the policy sees the camera
    LEVEL0,
    cameras={"camera": RenderConfig("policy")},
    observations={"policy": [Observation(mdp.rgb)], "critic": [Observation(Valve.observe, pure=True)]},
)
