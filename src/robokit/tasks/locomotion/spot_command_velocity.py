"""Command Spot's body-frame planar speed and yaw rate over mixed ground."""

from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, Reset, Reward, Scene, Termination
from robokit.sim import mjcf_scene
from robokit.tasks.locomotion.spot_velocity import add_spot
from robokit.tasks.locomotion.velocity import GO2_VELOCITY, Command, Terrain, build_velocity_scene, joint_targets


def _cobbles(spec: mujoco.MjSpec) -> np.ndarray:
    """Build flat tiles and shallow cobbles with at most five centimeters of relief."""
    origins = mjcf_scene.build_terrain(spec, kinds=("flat", "random_rough"), rows=6)
    for field in spec.hfields:
        field.size[2:] *= 0.5
    origins[..., 2] *= 0.5
    return origins


def build_scene() -> Scene:
    """Use the authored Spot frames with position drives, foot forces and leg contact sensors."""
    robot = mujoco.MjSpec()
    robot.compiler.degree = False
    foot_names = tuple(name.removeprefix("robot/") for name in add_spot(robot, 60.0, 0.0, True, servo_damping=1.5))
    geom_type = mujoco.mjtObj.mjOBJ_GEOM
    legs = []
    for geom in robot.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            geom.name = f"{geom.parent.name}_shell"
            legs.append((geom_type, geom.name.removeprefix("robot/")))
    for joint in robot.joints:
        joint.armature = joint.frictionloss = 0.0
    home = {}
    for actuator in robot.actuators:
        name = actuator.name.removeprefix("robot/")
        leg, axis = name.split("_")
        home[name] = {"hx": 0.1 if leg.endswith("l") else -0.1, "hy": 0.9 if leg.startswith("f") else 1.1, "kn": -1.5}[
            axis
        ]
        effort = 115.0 if axis == "kn" else 45.0
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange = (-effort, effort)
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    feet = tuple((geom_type, name) for name in foot_names)
    return build_velocity_scene(
        robot, "body", feet, home, 0.5, True, timestep=0.001, terrain_builder=_cobbles,
        undesired=tuple(legs), foot_force=True, mass_scale=None,
    )  # fmt: skip


class Arena(Terrain):
    """`Terrain` with the feet's sites (`add_spot`'s) and the arena's half size less 3 m, the base's x and y bound."""

    def __init__(self, env: Env):
        super().__init__(env)
        feet = [f"{leg}_foot" for leg in ("fl", "fr", "hl", "hr")]
        self.feet = torch.as_tensor(env.sim.entity("robot").find_sites(feet), device=env.device)
        self.bounds = self.origins[..., :2].abs().amax(dim=(0, 1)) + (8.0 / 2 + 20.0 - 3.0)

    def reward(self, env: Env) -> torch.Tensor:
        """Score velocity tracking, foot clearance and motion regularization in a common pass."""
        data = env.sim.entity("robot").data
        command = env.component(SpotCommand).command
        lin, ang = mdp.base_lin_vel(env), mdp.base_ang_vel(env)
        horizontal = (lin[:, :2] - command[:, :2]).norm(dim=1)
        yaw = (ang[:, 2] - command[:, 2]).abs()
        tracking = 5 * (
            (-horizontal).exp() * (0.5 + 0.5 * command[:, :2].norm(dim=1)).clamp(min=1) + (-0.5 * yaw).exp()
        )
        moving = (command.norm(dim=1) > 0) | (lin[:, :2].norm(dim=1) > 0.5)
        feet = self.feet
        speed = data.site_lin_vel_w[:, feet, :2].norm(dim=-1)
        clearance = ((data.site_pos_w[:, feet, 2] - 0.1).square() * (2 * speed).tanh()).sum(1)
        contact = (env.sim.contact("foot_contact").data.force_history[1::2][-3:].norm(dim=-1) > 1.0).any(0)
        joint_acc = env.sim.data.torch.qacc[:, data.joint_v_adr].norm(dim=1)
        joint_pos = (data.joint_pos - data.default_joint_pos).norm(dim=1) * torch.where(moving, 1.0, 5.0)
        smooth = (env.action - env.last_action).norm(dim=1)
        return (
            tracking + 0.5 * (-clearance / 0.05).exp()
            - 1.6 * lin[:, 2].square() - 0.4 * ang[:, :2].abs().sum(1) - 3 * mdp.projected_gravity(env)[:, :2].norm(dim=1)
            - 0.5 * (contact * speed).sum(1) - smooth - 1.0e-4 * joint_acc - 0.7 * joint_pos
            - 5.0e-4 * data.qfrc_actuator.norm(dim=1) - 0.01 * data.joint_vel.norm(dim=1)
        )  # fmt: skip

    def at_edge(self, env: Env) -> torch.Tensor:
        """End an episode three meters from the edge of the shared terrain arena."""
        return (env.sim.entity("robot").data.root_link_pos_w[:, :2].abs() > self.bounds).any(dim=1)

    def place(self, env: Env, mask: torch.Tensor):
        """Randomize Spot's joints and body velocity around a spawn tile."""
        origin = self.origins
        row = torch.randint(origin.shape[0], (env.num_envs,), device=env.device)
        col = torch.arange(env.num_envs, device=env.device) % origin.shape[1]
        mdp.reset_base(env, mask, xy=0.5, yaw=3.14, origin=origin[row, col])
        robot = env.sim.entity("robot")
        limit = robot.data.joint_pos.new_tensor((1.5, 1.0, 0.5, 0.7, 0.7, 1.0))
        velocity = limit * (2.0 * torch.rand((env.num_envs, 6), device=env.device) - 1.0)
        robot.write_root_link_velocity_to_sim(velocity, mask)
        mdp.reset_joints(env, mask, offset=(0.2,) * 12, velocity=2.5, clamp=True, ctrl=True, soft=0.9)


class SpotCommand(Command):
    """Sample a body-frame yaw rate with planar speed every ten seconds."""

    def __init__(self, env: Env):
        super().__init__(env, x=(-2, 3), y=(-1.5, 1.5), yaw=(-2, 2), standing_fraction=0.1)
        self.low[2], self.span[2] = -2, 4

    def _steer(self):
        self.command[:, 2].copy_(self.heading)
        self.command.masked_fill_(self.standing[:, None], 0.0)


class FootTiming(Component):
    """Measure alternating diagonal foot phases and rolling stance duration at 500 Hz."""

    def __init__(self, env: Env, command: SpotCommand):
        self.command = command
        shape = env.sim.contact("foot_contact").data.found.shape
        self.duration = torch.zeros((*shape, 2), device=env.device)
        self.previous = torch.zeros_like(self.duration)
        self.diagonal = torch.as_tensor([[0, 3], [1, 2]], device=env.device)

    def step(self, env: Env):
        feet = env.sim.contact("foot_contact").data
        for force in feet.force_history[1::2]:
            stance = force.norm(dim=-1) > 1.0
            phase = torch.stack((~stance, stance), dim=-1)
            self.previous.copy_(torch.where(~phase & (self.duration > 0), self.duration, self.previous))
            self.duration.copy_(torch.where(phase, self.duration + 0.002, 0.0))

    def reset(self, mask: torch.Tensor):
        self.duration.masked_fill_(mask[:, None, None], 0.0)
        self.previous.masked_fill_(mask[:, None, None], 0.0)

    def score(self, env: Env) -> torch.Tensor:
        """Reward matched diagonal foot phases and clean swing and stance durations."""
        phases = self.duration[:, self.diagonal]
        same = phases[:, :, 0] - phases[:, :, 1]
        opposite = phases[:, 0, :, None] - phases[:, 1, None, :].flip(-1)
        mismatch = same.square().clamp(max=0.04).sum((1, 2)) + opposite.square().clamp(max=0.04).sum((1, 2, 3))
        moving = (self.command.command.norm(dim=1) > 0) | (mdp.base_lin_vel(env)[:, :2].norm(dim=1) > 0.5)
        intervals = self.duration.amax(dim=-1)
        gait = torch.where(moving, 10 * (-mismatch / 0.1).exp(), 0.0)
        air, contact = self.duration.unbind(-1)
        time = torch.where(
            moving[:, None], torch.where(intervals < 0.3, intervals, 0.0), (contact - air).clamp(-0.3, 0.3)
        )
        return gait + 5 * time.sum(1) - self.previous.clamp(max=0.5).var(dim=1).sum(1)


def body_contact(env: Env) -> torch.Tensor:
    """End on a sustained ground impact at any capsule or at the torso."""
    sensors = (env.sim.contact("body_contact"), env.sim.contact("undesired_contact"))
    return (
        torch.cat([sensor.data.force_history[1::2][-3:] for sensor in sensors], dim=2).norm(dim=-1).gt(1.0).any((0, 2))
    )


SPOT_COMMAND_VELOCITY = replace(
    GO2_VELOCITY,
    scene=build_scene,
    actions=Action(joint_targets, device="robot", scale=0.2),
    observations={"policy": GO2_VELOCITY.observations["critic"], "critic": GO2_VELOCITY.observations["critic"]},
    rewards={
        "tracking_and_costs": Reward(Arena.reward, weight=1.0),
        "foot_timing": Reward(FootTiming.score, weight=1.0),
    },
    terminations={
        "body_contact": Termination(body_contact),
        "terrain_edge": Termination(Arena.at_edge, time_out=True),
        "timeout": Termination.after_steps(1000),
    },
    resets={"state": Reset(Arena.place)},
    components={
        "terrain": Arena,
        "command": SpotCommand,
        "foot_timing": FootTiming,
        "push": GO2_VELOCITY.components["push"],
    },
)
