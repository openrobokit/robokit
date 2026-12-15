"""H1 gait: a Unitree H1 learns to walk at joystick commands with a given step rate and swing height; `H1_GAIT`."""

import math
import re
from typing import List, Literal, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.humanoids import unitree_h1
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, SimDriver, mjcf_scene


# home joint angles: each leg's hip yaw, roll, pitch, knee and ankle, then the torso and the arms
HOME = (0.0, 0.0, -0.267, 0.8, -0.543) * 2 + (0.0, 0.0, 0.2, 0.0, 1.14, 0.0, -0.2, 0.0, 1.14)


def build_scene(home_joint_pos: Tuple[float, ...] = HOME, visuals: bool = False) -> Scene:
    """The H1 URDF with position actuators, optional visual meshes, foot capsule collisions and 4 ms Euler steps."""
    robot_spec = mjcf_scene.build_robot_spec(unitree_h1.URDF_PATH, prefix="robot/")
    for geom in list(robot_spec.geoms):
        if visuals and geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            geom.contype = geom.conaffinity = 0
            geom.mass = 0.0
        else:
            robot_spec.delete(geom)
    for mesh in list(robot_spec.meshes):
        if visuals:
            mesh.file = str((unitree_h1.URDF_PATH.parent / mesh.file).resolve())
        else:
            robot_spec.delete(mesh)
    for joint in robot_spec.joints:
        joint.damping = [1.0, 0.0, 0.0]
        joint.armature = 0.1
        leg = any(part in joint.name for part in ("hip", "knee", "ankle"))
        actuator = robot_spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.ctrlrange = joint.range
        actuator.forcerange = joint.actfrcrange
        actuator.set_to_position(kp=800.0 if leg else 400.0, dampratio=1.0)  # the legs, then the torso and arms
    robot_spec.body("robot/pelvis").add_freejoint(name="robot/root")
    robot_spec.body("robot/imu_link").add_site(name="robot/imu")
    capsules = (  # heel, sole, toe in the ankle frame
        (-0.035, 0, -0.056, 0.02, 0, -0.045),
        (0.02, 0, -0.045, 0.115, 0, -0.056),
        (0.14, -0.03, -0.056, 0.14, 0.03, -0.056),
    )
    for side in ("left", "right"):
        ankle = robot_spec.body(f"robot/{side}_ankle_link")
        ankle.add_site(name=f"robot/{side}_foot", pos=[0.02, 0.0, -0.045])
        for i, fromto in enumerate(capsules):
            ankle.add_geom(
                name=f"robot/{side}_foot{i + 1}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[0.014, 0, 0],
                fromto=fromto,
                contype=0,
                conaffinity=1,
                mass=0.0,
            )
    scene_spec = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))])
    scene_spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    floor = (mujoco.mjtObj.mjOBJ_GEOM, "floor")
    for side in ("left", "right"):  # each foot capsule's contact flag against the floor
        for i in (1, 2, 3):
            capsule = (mujoco.mjtObj.mjOBJ_GEOM, f"robot/{side}_foot{i}")
            mjcf_scene.build_contact_sensor(
                scene_spec, f"foot_contact_{side}_foot{i}_found", capsule, floor, reduce="mindist"
            )
    scene_spec.add_key(
        name="home", qpos=np.concatenate([[0.0, 0.0, 0.97, 1.0, 0.0, 0.0, 0.0], home_joint_pos]), ctrl=home_joint_pos
    )
    physics = SceneConfig(timestep=0.004, integrator=mujoco.mjtIntegrator.mjINT_EULER, iterations=1, ls_iterations=5)
    return Scene(
        physics.apply(scene_spec), torch_stream=True, key="home", njmax=51, nconmax=12
    )  # sensor "foot_contact": each foot capsule's floor contact, the left foot's 3, then the right's


class Delta(Component):
    """Joint targets moved by `scale` x the action clipped to [-1, 1] each step, within range; zero after a reset."""

    def __init__(self, env: Env, scale: float = 0.3):
        self.robot = env.sim.entity("robot")
        self.low, self.high = self.robot.data.soft_joint_pos_limits.T  # the actuators' control ranges
        self.scale, self.target = scale, torch.zeros_like(env.action)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action's targets, moved in place."""
        return self.target.copy_((self.target + self.scale * env.action).clamp(self.low, self.high))  # in place

    def reset(self, mask: torch.Tensor):
        self.target.masked_fill_(mask[:, None], 0.0)

    def error(self, env: Env) -> torch.Tensor:
        """The joints' angles minus their targets (rad)."""
        return self.robot.data.joint_pos - self.target


class Gait(Component):
    """Each world's command, drawn at a reset and once more at step 502, its gait, its feet's phases; the `rewards`."""

    def __init__(self, env: Env):
        n, device = env.num_envs, env.device
        self.robot = robot = env.sim.entity("robot")
        self.foot_sites = torch.tensor(robot.find_sites(["left_foot", "right_foot"]), device=device)
        self.imu_body = robot.find_bodies(["imu_link"])[0]  # on the torso; the IMU site's frame is its
        self.imu_site = robot.find_sites(["imu"])[0]
        self.scale = torch.tensor([1.5, 0.5, 1.0], device=env.device)  # each command's range
        self.start = torch.tensor([0.0, math.pi], device=env.device)  # the left foot's phase, the right's
        self.command, self.phase = torch.zeros(n, 3, device=device), torch.zeros(n, 2, device=device)
        self.gait = torch.zeros(n, 3, device=device)  # step rate (Hz), 0 (a walk), swing height (m)
        names = robot.joint_names
        posed = [i for i, name in enumerate(names) if not re.search("hip_pitch|knee", name)]
        self.posed = torch.tensor(posed, device=env.device)  # device indices: no host syncs
        self.weights = torch.tensor([5.0] * 6 + [2.0] + [1.0] * 8, device=env.device)
        self.rewards = {
            name: torch.zeros(n, device=device)
            for name in ("feet_phase", "tracking_lin_vel", "tracking_ang_vel", "pose")
        }

    @torch.compile
    def sample(self, env: Env, mask: torch.Tensor):
        """The reset: new commands, gaits and phases in the worlds `mask` marks."""
        n, device, m = env.num_envs, env.device, mask[:, None]
        self.command.copy_(torch.where(m, self.draw(n), self.command))  # in place, as all state: CUDA graphs replay
        step_rate = 0.5 + 1.5 * torch.rand(n, device=device)  # Hz
        swing_height = 0.08 + 0.32 * torch.rand(n, device=device)  # m
        self.gait.copy_(
            torch.where(m, torch.stack([step_rate, torch.zeros_like(step_rate), swing_height], 1), self.gait)
        )
        self.phase.copy_(torch.where(m, self.start, self.phase))

    def draw(self, n: int) -> torch.Tensor:
        """A command per world, each component zeroed under 0.1."""
        command = self.scale * (2 * torch.rand(n, 3, device=self.scale.device) - 1)
        return torch.where(command.abs() < 0.1, 0.0, command)

    @torch.compile
    def step(self, env: Env):
        self.command.copy_(torch.where((env.steps == 502)[:, None], self.draw(env.num_envs), self.command))
        phase = self.phase + 2 * math.pi * env.dt * self.gait[:, :1]
        phase = torch.remainder(phase + math.pi, 2 * math.pi) - math.pi  # wrapped to [-pi, pi)
        self.phase.copy_(torch.where((env.steps > 1)[:, None], phase, self.phase))
        robot = self.robot.data
        swing, height = (self.phase + math.pi) / (2 * math.pi), self.gait[:, 2:]
        up, down = 2 * swing, 2 * swing - 1
        rising = height * (up**3 + 3 * up**2 * (1 - up))
        falling = height - height * (down**3 + 3 * down**2 * (1 - down))
        foot_z = robot.site_pos_w[:, self.foot_sites, 2]
        R_world_imu = robot.body_link_mat_w[:, self.imu_body]
        imu_lin_vel_b = torch.einsum("nji,nj->ni", R_world_imu, robot.site_lin_vel_w[:, self.imu_site])
        imu_ang_vel_b = torch.einsum("nji,nj->ni", R_world_imu, robot.body_link_ang_vel_w[:, self.imu_body])
        rewards = {  # each foot's height along its swing, a cubic Bezier up to the swing height, then down
            "feet_phase": torch.exp(-((foot_z - torch.where(swing <= 0.5, rising, falling)) ** 2).sum(1) / 0.01),
            # the commanded - the IMU's horizontal velocity and yaw rate, in its frame
            "tracking_lin_vel": torch.exp(-((self.command[:, :2] - imu_lin_vel_b[:, :2]) ** 2).sum(1) / 0.5),
            "tracking_ang_vel": torch.exp(-((self.command[:, 2] - imu_ang_vel_b[:, 2]) ** 2) / 0.5),
            # the joint errors from home but the hip pitches' and knees', weighted 5 (legs), 2 (torso), 1 (arms)
            "pose": ((robot.joint_pos - robot.default_joint_pos)[:, self.posed] ** 2 * self.weights).sum(1),
        }
        for name, value in rewards.items():
            self.rewards[name].copy_(value)

    def reward(
        self, env: Env, name: Literal["feet_phase", "tracking_lin_vel", "tracking_ang_vel", "pose"]
    ) -> torch.Tensor:
        """Reward `name`, from this step."""
        return self.rewards[name]

    def twist(self, env: Env) -> torch.Tensor:
        """The command `(num_envs, 3)`: x, y (m/s) and yaw (rad/s)."""
        return self.command

    @torch.compile
    def gyro(self, env: Env) -> torch.Tensor:
        """The IMU's angular velocity in its frame (rad/s); zero right after a reset, when the sim's is stale."""
        robot, imu = self.robot.data, self.imu_body
        gyro = torch.einsum("nji,nj->ni", robot.body_link_mat_w[:, imu], robot.body_link_ang_vel_w[:, imu])
        return torch.where(env.steps.eq(0)[:, None], 0.0, gyro)

    def up(self, env: Env) -> torch.Tensor:
        """The IMU's up axis in the world frame."""
        return self.robot.data.body_link_mat_w[:, self.imu_body, :, 2]

    @torch.compile
    def feet(self, env: Env) -> torch.Tensor:
        """Each foot's contact, left then right; both down right after a reset, when the contacts are stale."""
        found = (env.sim.contact("foot_contact").data.found > 0).view(env.num_envs, 2, 3).any(2)
        return (found | env.steps.eq(0)[:, None]).float()

    @torch.compile
    def clock(self, env: Env) -> torch.Tensor:
        """Each foot's phase's cosine, then its sine, then the gait."""
        return torch.cat([self.phase.cos(), self.phase.sin(), self.gait], 1)


def observations(scale: float = 0.6) -> List[Observation]:
    """The IMU, the joints from home and their velocities, each with U(-n, n) noise, n x `scale`; then exact state."""
    return [
        Observation(Gait.gyro, noise=scale * 0.2),
        Observation(Gait.up, noise=scale * 0.05),
        Observation(mdp.joint_pos, noise=scale * 0.01),
        Observation(mdp.joint_vel, noise=scale * 1.5),
        Observation(mdp.last_action, previous=True),
        Observation(Gait.twist),
        Observation(mdp.joint_vel),
        Observation(Delta.error),
        Observation(Gait.feet),
        Observation(Gait.clock),
    ]


class ActionRate(Component):
    """The last action's squared change, plus the squared last - 2 x before last + this action."""

    def __init__(self, env: Env):
        self.last, self.before_last = torch.zeros_like(env.action), torch.zeros_like(env.action)

    @torch.compile
    def penalty(self, env: Env) -> torch.Tensor:
        """The penalty `(num_envs,)`."""
        change = env.last_action - 2 * self.before_last + env.action
        return ((env.last_action - self.before_last) ** 2).sum(1) + (change**2).sum(1)

    def step(self, env: Env):
        self.before_last.copy_(self.last)  # in place, as all state: CUDA graphs may replay the step
        self.last.copy_(env.last_action)

    def reset(self, mask: torch.Tensor):
        self.last.masked_fill_(mask[:, None], 0.0)


H1_GAIT = EnvConfig(
    num_envs=8192,
    dt=0.02,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(Delta.targets, device="robot", clip=1.0),
    observations={"policy": observations(), "critic": observations()},
    components={"action": Use(Delta, scale=0.3), "action_rate": ActionRate, "gait": Gait},
    rewards={
        "feet_phase": Reward(Gait.reward, weight=5.0, name="feet_phase"),
        "tracking_lin_vel": Reward(Gait.reward, weight=3.5, name="tracking_lin_vel"),
        "tracking_ang_vel": Reward(Gait.reward, weight=0.75, name="tracking_ang_vel"),
        "pose": Reward(Gait.reward, weight=-2.5, name="pose"),
        "action_rate": Reward(ActionRate.penalty, weight=-0.01),
    },
    terminations={
        "fell": Termination(mdp.tilted, up=0.85, body="imu_link"),  # the torso's up vector tilted over 32 degrees
        "out_of_range": Termination(mdp.joint_pos_limits),  # a joint past its range
        "diverged": Termination(mdp.diverged),
        "timeout": Termination(mdp.time_out, time_out=True, steps=1000),
    },
    resets={
        "base": Reset(mdp.reset_base),
        "joints": Reset(mdp.reset_joints),
        "gait": Reset(Gait.sample),
    },  # home, at rest
    reward_clip=(0.0, None),
)
"""20 s episodes from home at rest; the reward clipped at 0 per step."""


__all__ = ["H1_GAIT", "HOME", "build_scene", "observations"]
