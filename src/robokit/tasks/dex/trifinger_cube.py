"""A three-finger table robot moves a cube to a tabletop, lifted, or rotated target."""

import math
from dataclasses import replace
from typing import Literal, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SceneConfig


ARENA_RADIUS, HALF_CUBE = 0.195, 0.0325
"""The arena's inner radius and the cube's half size (m)."""


def build_scene(*, cpu_state: bool = True) -> Scene:
    """Build the three radial 3-DoF fingers and arena from rigid primitives."""
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    world = spec.worldbody
    box, capsule = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
    world.add_geom(name="table", type=box, size=[0.355, 0.38, 0.005], pos=[0, 0, -0.005], rgba=[0.29, 0.27, 0.24, 1])
    sections = 24
    for i in range(sections):
        angle, radius = math.tau * i / sections, ARENA_RADIUS + 0.015
        world.add_geom(
            name=f"rail_{i}", type=box, pos=[radius * math.cos(angle), radius * math.sin(angle), 0.0875],
            quat=[math.cos(angle / 2), 0, 0, math.sin(angle / 2)], size=[0.015, 0.03, 0.0875], rgba=[0.26, 0.24, 0.21, 1],
        )  # fmt: skip
    mount = world.add_body(name="robot/mount", pos=[0, 0, 0.3445])
    mount.add_geom(  # the first finger links start inside it: a picture only
        type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.043, 0.013], contype=0, conaffinity=0, rgba=[0.18, 0.19, 0.20, 1]
    )
    links = (
        ((0, 0, 0), (0, 1, 0), (-0.33, 1.0), (0, 0.046, 0, 0, 0.216, 0), 0.023, 0.267),
        ((0.01685, 0.0505, 0), (1, 0, 0), (0, 1.57), (0.025, 0, 0, 0.025, 0, -0.16), 0.022, 0.272),
        ((0.05015, 0, -0.16), (1, 0, 0), (-2.7, 0), (0.015, 0, 0, 0.015, 0, -0.118), 0.018, 0.056),
    )
    for finger in range(3):
        angle = math.tau * ((-finger) % 3) / 3
        body = mount.add_body(name=f"robot/anchor_{finger}", quat=[math.cos(angle / 2), 0, 0, math.sin(angle / 2)])
        for joint, (pos, axis, limits, profile, radius, mass) in enumerate(links):
            name = f"robot/finger_{finger}_{joint}"
            body = body.add_body(name=name, pos=pos, gravcomp=1.0)
            body.add_joint(  # armature kp dt^2: MuJoCo's explicit stiffness stays stable
                name=name, axis=axis, range=limits, limited=True, solref_limit=[0.02, 1.0], armature=0.01
            )
            body.add_geom(type=capsule, fromto=profile, size=[radius, 0, 0], mass=mass, rgba=[0.78, 0.76, 0.74, 1])
            actuator = spec.add_actuator(
                name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, forcelimited=True, forcerange=[-20, 20]
            )
            actuator.set_to_position(kp=100, kv=10)
        tip = body.add_body(name=f"robot/tip_{finger}", pos=[0.019, 0, -0.16], gravcomp=1.0)
        tip.add_geom(
            type=capsule, fromto=[0, 0, 0, 0, 0, 0.0115], size=[0.01, 0, 0], mass=0.031,
            friction=[2.0, 0.005, 0.0001], rgba=[0.26, 0.31, 0.33, 1],
        )  # fmt: skip
    cube_body = world.add_body(name="cube", pos=[0, 0, HALF_CUBE + 0.005])
    cube_body.add_freejoint(name="cube")
    cube_body.add_geom(type=box, size=[HALF_CUBE] * 3, density=1000, friction=[1.65, 0.005, 0.0001], rgba=[0.72, 0.18, 0.06, 1])  # fmt: skip
    world.add_light(pos=[-0.35, -0.25, 0.9], dir=[0.35, 0.25, -0.9])
    world.add_camera(name="arena", pos=[0.7, 0, 0.7], xyaxes=[0, 1, 0, -1, 0, 1], fovy=90)
    scene = SceneConfig(timestep=0.01, integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    return Scene(
        scene.apply(spec), torch_stream=True, step_refresh=True, cpu_state=cpu_state
    )  # entities "robot" (the fingers) and "cube"


def _joint_major(values: torch.Tensor) -> torch.Tensor:
    """Transpose between finger-major controls and joint-major proprioception."""
    return values.reshape(-1, 3, 3).transpose(1, 2).reshape(-1, 9)


class Goal(Component):
    """The cube transform sampled for the current episode, and the fingertips that score it."""

    def __init__(self, env: Env):
        robot = env.sim.entity("robot")
        self.T_world_goal = torch.zeros(env.num_envs, 7, device=env.device)
        self.tips = robot.find_bodies([f"tip_{i}" for i in range(3)])
        """The fingertips among the robot's bodies."""
        self.tip_bodies = [env.sim.mjm.body(f"robot/tip_{i}").id for i in range(3)]
        """The fingertips' body ids."""
        self.reference_center = torch.tensor([0.0, 0.0, 0.032], device=robot.device)

    def initialize(self, env: Env, mask: torch.Tensor, goals: Literal["table", "yaw", "lift", "move", "orient"]):
        """Restore the cube and fingers, then draw the selected goal distribution for each reset world."""
        mdp.reset_sim(env, mask)
        robot, data = env.sim.entity("robot"), env.sim.data.torch
        q = 0.02 * _joint_major(torch.randn_like(robot.data.joint_pos, dtype=torch.float32))
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
        data.ctrl.copy_(torch.where(mask[:, None], q, data.ctrl))

        draw = torch.rand(env.num_envs, 6, device=env.device, dtype=torch.float32)
        cube_radius = math.sqrt(3.0) * HALF_CUBE
        radius = (ARENA_RADIUS - cube_radius) * draw[:, 0].sqrt()
        angle = math.tau * draw[:, 1]
        x, y = radius * angle.cos(), radius * angle.sin()
        zero = torch.zeros_like(radius)
        z = torch.full_like(radius, HALF_CUBE)
        if goals == "lift":
            x = y = zero
            z = z + 0.05
        elif goals in ("move", "orient"):
            floor = cube_radius if goals == "orient" else HALF_CUBE
            z = floor + (0.1 - floor) * draw[:, 2]

        half_angles = math.pi * draw[:, 3:]
        yaw = half_angles[:, 2] if goals in ("yaw", "orient") else zero
        roll = half_angles[:, 0] if goals == "orient" else zero
        pitch = half_angles[:, 1] if goals == "orient" else zero
        cr, cp, cy = roll.cos(), pitch.cos(), yaw.cos()
        sr, sp, sy = roll.sin(), pitch.sin(), yaw.sin()
        goal = torch.stack(
            [x, y, z, cr * cp * cy - sr * sp * sy, sr * cp * cy + cr * sp * sy,
             cr * sp * cy - sr * cp * sy, cr * cp * sy + sr * sp * cy], dim=1,
        )  # fmt: skip
        # Use the positive scalar representative of each rotation for observations.
        goal[:, 3:] = torch.where(goal[:, 3:4] < 0, -goal[:, 3:], goal[:, 3:])
        live = self.T_world_goal
        live.copy_(torch.where(mask[:, None], goal, live))

    def observe(self, env: Env, state: bool = True) -> torch.Tensor:
        """Read joint and fingertip proprioception, the target, and optionally the cube transform."""
        robot, cube, data = env.sim.entity("robot").data, env.sim.entity("cube").data, env.sim.data.torch
        tips, tip_bodies = self.tips, self.tip_bodies
        tip_transform = torch.cat([data.xpos[:, tip_bodies], data.xquat[:, tip_bodies]], dim=2).transpose(1, 2)
        tip_velocity = robot.body_link_lin_vel_w[:, tips].transpose(1, 2)
        parts = [
            _joint_major(robot.joint_pos),
            _joint_major(robot.joint_vel),
            tip_transform,
            tip_velocity,
            self.T_world_goal,
        ]
        if state:
            parts.append(data.qpos[:, cube.root_q_adr : cube.root_q_adr + 7])
        return mdp.pack_observation(env.num_envs, *parts)

    def pose_error(self, env: Env) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cube minus target translation and the shortest rotation angle to the target."""
        cube, goal = env.sim.entity("cube").data, self.T_world_goal
        cube_transform = env.sim.data.torch.qpos[:, cube.root_q_adr : cube.root_q_adr + 7]
        q_wxyz_world_cube = cube_transform[:, 3:]
        q_wxyz_world_cube = q_wxyz_world_cube / q_wxyz_world_cube.norm(dim=1, keepdim=True)
        cos_half = (q_wxyz_world_cube * goal[:, 3:]).sum(dim=1).abs().clamp(max=1.0)
        return cube_transform[:, :3] - goal[:, :3], 2.0 * cos_half.acos()

    def success(self, env: Env) -> torch.Tensor:
        """End at the target, within 2 cm translation and 0.1 rad rotation."""
        error, angle = self.pose_error(env)
        return (error.norm(dim=1) < 0.02) & (angle < 0.1)

    def reward(self, env: Env) -> torch.Tensor:
        """Reward reaching the cube, moving and lifting it toward the target, and reducing its angular error."""
        cube, data, goal = env.sim.entity("cube").data, env.sim.data.torch, self.T_world_goal
        error, angle = self.pose_error(env)
        cube_center = data.qpos[:, cube.root_q_adr : cube.root_q_adr + 3]
        tips = data.xpos[:, self.tip_bodies]
        reach = 5 * (1 - (5 * (tips - cube_center[:, None]).norm(dim=2)).tanh()).mean(dim=1)
        start = self.reference_center - goal[:, :3]
        distance = error.norm(dim=1)
        movement = 5 * ((5 * start.norm(dim=1)).tanh() - (5 * distance).tanh())
        lift = 25 * ((5 * start[:, 2].abs()).tanh() - (5 * error[:, 2].abs()).tanh())
        total = (reach + movement + lift - 5 * angle).clamp(-15.0, 15.0)
        return torch.where((distance < 0.02) & (angle < 0.1), 1.0, 0.5 + total / 30.0)


TRIFINGER_TABLE = EnvConfig(
    num_envs=2048,
    dt=0.05,
    scene=build_scene,
    devices={"hand": mdp.joint_driver},
    actions=Action(mdp.relative_target, device="hand", clip=1.0, bound=1.0, scale=0.1),
    components={"goal": Goal},
    observations={"policy": [Observation(Goal.observe, pure=True)]},
    rewards={"cube": Reward(Goal.reward, weight=20.0)},  # normalized per control step
    terminations={"success": Termination(Goal.success), "timeout": Termination.after_steps(250)},
    resets={"scene": Reset(Goal.initialize, goals="table")},
)
TRIFINGER_YAW = replace(TRIFINGER_TABLE, resets={"scene": Reset(Goal.initialize, goals="yaw")})
TRIFINGER_LIFT = replace(TRIFINGER_TABLE, resets={"scene": Reset(Goal.initialize, goals="lift")})
TRIFINGER_MOVE = replace(TRIFINGER_TABLE, resets={"scene": Reset(Goal.initialize, goals="move")})
TRIFINGER_ORIENT = replace(TRIFINGER_TABLE, resets={"scene": Reset(Goal.initialize, goals="orient")})
