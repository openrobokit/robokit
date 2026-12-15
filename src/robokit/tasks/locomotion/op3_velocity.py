"""The OP3 humanoid tracks a planar velocity command with a short proprioceptive history."""

import math
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene


def _link(
    spec: mujoco.MjSpec,
    parent: mujoco.MjsBody,
    name: str,
    pos: Tuple[float, float, float],
    axis: Tuple[float, float, float],
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    mass: float,
    sole: bool = False,
) -> mujoco.MjsBody:
    name = f"robot/{name}"
    body = parent.add_body(name=f"{name}_link", pos=pos)
    body.add_joint(name=name, axis=axis, damping=1.084, armature=0.045, frictionloss=0.03)
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=center,
        size=size,
        mass=mass,
        rgba=(0.74, 0.78, 0.81, 1.0),
        contype=int(sole),
        conaffinity=int(sole),
    )
    driver = spec.add_actuator(
        name=name,
        target=name,
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
        ctrlrange=(-math.pi, math.pi),
        forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE,
        forcerange=(-5.0, 5.0),
    )
    driver.set_to_position(kp=21.1)
    return body


def build_scene() -> Scene:
    """Build the 20-actuator OP3 using the documented joint centers and primitive links (sensor "feet")."""
    spec = mjcf_scene.build_scene_spec(timestep=0.004)
    spec.compiler.degree = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.iterations, spec.option.ls_iterations, spec.option.ccd_iterations = 1, 5, 10
    floor = spec.geom("floor")
    floor.friction = (0.6, 0.005, 0.0001)
    trunk = spec.worldbody.add_body(name="robot/body")
    trunk.add_freejoint(name="robot/root")
    trunk.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(-0.015, 0, 0.066),
        size=(0.053, 0.065, 0.067),
        mass=1.35,
        rgba=(0.21, 0.24, 0.29, 1.0),
        contype=0,
        conaffinity=0,
    )

    neck = _link(spec, trunk, "head_pan", (-0.001, 0, 0.1365), (0, 0, 1), (0, 0, 0.008), (0.018, 0.018, 0.013), 0.012)
    _link(
        spec, neck, "head_tilt", (0.01, 0.019, 0.0285), (0, -1, 0), (0.005, -0.019, 0.028), (0.042, 0.034, 0.033), 0.136
    )
    for side, sign in (("l", 1), ("r", -1)):
        shoulder = _link(
            spec,
            trunk,
            f"{side}_sho_pitch",
            (-0.001, sign * 0.06, 0.111),
            (0, sign, 0),
            (0, sign * 0.01, 0),
            (0.016, 0.018, 0.018),
            0.012,
        )
        arm = _link(
            spec,
            shoulder,
            f"{side}_sho_roll",
            (0.019, sign * 0.0285, -0.01),
            (-1, 0, 0),
            (0, sign * 0.044, 0),
            (0.021, 0.051, 0.023),
            0.178,
        )
        _link(
            spec,
            arm,
            f"{side}_el",
            (0, sign * 0.0904, -0.0001),
            (1, 0, 0),
            (0, sign * 0.041, 0),
            (0.022, 0.052, 0.025),
            0.041,
        )
    for side, sign in (("l", 1), ("r", -1)):
        hip = _link(
            spec,
            trunk,
            f"{side}_hip_yaw",
            (0, sign * 0.035, 0),
            (0, 0, -1),
            (-0.015, 0, -0.014),
            (0.023, 0.02, 0.021),
            0.012,
        )
        hip = _link(
            spec,
            hip,
            f"{side}_hip_roll",
            (-0.024, 0, -0.0285),
            (-1, 0, 0),
            (0.015, sign * 0.009, 0),
            (0.024, 0.021, 0.021),
            0.179,
        )
        thigh = _link(
            spec,
            hip,
            f"{side}_hip_pitch",
            (0.0241, sign * 0.019, 0),
            (0, sign, 0),
            (0, 0, -0.056),
            (0.023, 0.021, 0.058),
            0.115,
        )
        shank = _link(
            spec,
            thigh,
            f"{side}_knee",
            (0, 0, -0.11015),
            (0, sign, 0),
            (0, 0, -0.052),
            (0.021, 0.02, 0.057),
            0.040,
        )
        ankle = _link(
            spec,
            shank,
            f"{side}_ank_pitch",
            (0, 0, -0.11),
            (0, -sign, 0),
            (-0.012, -sign * 0.01, -0.004),
            (0.026, 0.02, 0.021),
            0.179,
        )
        foot = _link(
            spec,
            ankle,
            f"{side}_ank_roll",
            (-0.0241, -sign * 0.019, 0),
            (1, 0, 0),
            (0.024, sign * 0.013, -0.0265),
            (0.060, 0.036, 0.004),
            0.069,
            sole=True,
        )
        foot.add_site(name=f"robot/{side}_foot", pos=(0.024, sign * 0.013, -0.03))
        kind = mujoco.mjtObj.mjOBJ_GEOM
        mjcf_scene.build_contact_sensor(
            spec, f"feet_{side}_found", (kind, f"robot/{side}_ank_roll_geom"), (kind, "floor"), data=("found",)
        )
    arm = (-0.5341, 0.8796, -0.6283)
    leg = (0.0, 0.0, -0.5969, 1.131, 0.5341, 0.0)
    home = (0, 0, *arm, *(-q for q in arm), *leg, *(-q for q in leg))
    spec.add_key(name="home", qpos=(0, 0, 0.2436, 1, 0, 0, 0, *home), ctrl=home)
    return Scene(spec, key="home", nconmax=16, njmax=144)


class History(Component):
    """Sample the command and retain three successive observations and the second action difference."""

    def __init__(self, env: Env):
        self.feet = torch.tensor(env.sim.entity("robot").find_sites(["l_foot", "r_foot"]), device=env.device)
        self.command = torch.zeros(env.num_envs, 3, device=env.device)
        self.next_command = torch.zeros_like(self.command)
        self.frames = torch.zeros(env.num_envs, 3, 49, device=env.device)
        self.action_change = torch.zeros(env.num_envs, device=env.device)
        self.previous_action = torch.zeros_like(env.action)
        self.noise = 0.05

    def draw(self, env: Env) -> torch.Tensor:
        """Sample forward, lateral and yaw commands, including a stop."""
        sample = torch.rand(env.num_envs, 4, device=env.device)
        return torch.where(
            sample[:, 3:] < 0.1,
            0.0,
            torch.stack((2.1 * sample[:, 0] - 0.6, 1.6 * sample[:, 1] - 0.8, 1.4 * sample[:, 2] - 0.7), dim=1),
        )

    def frame(self, env: Env) -> torch.Tensor:
        """Read gyro, tilt, command, home-relative joint angles and the previous action."""
        data = env.sim.entity("robot").data
        frame = torch.cat(
            (
                data.root_link_ang_vel_b,
                data.body_link_mat_w[:, 0, :, 2],
                self.command,
                mdp.joint_pos(env),
                env.last_action,
            ),
            dim=1,
        )
        return frame.clamp(-100.0, 100.0) + self.noise * (2 * torch.rand_like(frame) - 1)

    def sample(self, env: Env, mask: torch.Tensor):
        select = mask[:, None]
        self.command.copy_(torch.where(select, self.draw(env), self.command))
        self.next_command.copy_(torch.where(select, self.command, self.next_command))
        self.frames.masked_fill_(select[:, :, None], 0.0)
        first = self.noise * (2 * torch.rand_like(self.frames[:, 0]) - 1)
        first[:, 5] += 1.0
        first[:, 6:9] += self.command
        self.frames[:, 0].copy_(torch.where(select, first, self.frames[:, 0]))
        self.action_change.masked_fill_(mask, 0.0)
        self.previous_action.masked_fill_(select, 0.0)

    def step(self, env: Env):
        self.command.copy_(self.next_command)
        self.next_command.copy_(torch.where(env.steps[:, None] % 501 == 0, self.draw(env), self.command))
        delta = env.action - env.last_action
        accel = delta - env.last_action + self.previous_action
        self.action_change.copy_(delta.square().sum(1) + accel.square().sum(1))
        self.previous_action.copy_(env.last_action)
        self.frames.copy_(torch.cat((self.frame(env)[:, None], self.frames[:, :2]), dim=1))

    def observe(self, _env: Env) -> torch.Tensor:
        """The last three proprioceptive readings, latest first."""
        return self.frames.flatten(1)


def target(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Offset the crouched home angles by up to 0.3 rad per unit action."""
    robot = env.sim.entity("robot").data
    return (robot.default_joint_pos + 0.3 * action).clamp(-math.pi, math.pi)


def fallen(env: Env) -> torch.Tensor:
    """End the episode if the body tips, drops, or a joint leaves its commanded travel."""
    robot = env.sim.entity("robot").data
    return mdp.tilted(env, 0.85) | (robot.root_link_pos_w[:, 2] < 0.21) | (robot.joint_pos.abs() > math.pi).any(1)


def track_velocity(env: Env) -> torch.Tensor:
    """Reward commanded speed while discouraging tilt, foot slip, and excess actuator effort."""
    history = env.component(History)
    robot = env.sim.entity("robot").data
    command = history.command
    linear, angular = robot.root_link_vel_w.split(3, dim=1)
    xy_error = (command[:, :2] - robot.root_link_lin_vel_b[:, :2]).square().sum(1)
    yaw_error = (command[:, 2] - robot.root_link_ang_vel_b[:, 2]).square()
    torque = robot.qfrc_actuator
    contact = env.sim.contact("feet").data.found > 0
    foot_speed = robot.site_lin_vel_w[:, history.feet, :2].square().sum(2)
    costs = (
        2.0 * linear[:, 2].square()
        + 0.05 * angular[:, :2].square().sum(1)
        + 5.0 * robot.projected_gravity_b[:, :2].square().sum(1)
        + 0.0002 * (torque.norm(dim=1) + torque.abs().sum(1))
        + 0.01 * history.action_change
        + 0.5 * env.action.square().sum(1) * (command.norm(dim=1) < 0.1)
        + (fallen(env) & (env.steps <= 500))
        + 0.1 * (contact * foot_speed).sum(1)
        + 0.0001 * (torque * robot.joint_vel).abs().sum(1)
    )
    return 1.5 * torch.exp(-4 * xy_error) + 0.8 * torch.exp(-4 * yaw_error) - costs


POLICY = [Observation(History.observe, pure=True)]
OP3_VELOCITY = EnvConfig(
    num_envs=8192,
    dt=0.02,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(target, device="robot"),
    observations={"policy": POLICY, "critic": POLICY},
    rewards={"track_velocity": Reward(track_velocity, weight=1.0)},
    terminations={"fallen": Termination(fallen), "timeout": Termination.after_steps(1000)},
    components={"history": History},
    resets={"sim": Reset(mdp.reset_sim), "history": Reset(History.sample)},
    reward_clip=(0.0, 1e4),
    skip_empty_reset=True,
)

__all__ = ["OP3_VELOCITY"]
