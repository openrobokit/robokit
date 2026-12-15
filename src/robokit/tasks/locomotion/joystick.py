"""Joystick: a Unitree Go1 or G1 learns to track twist commands on flat ground; `GO1` and `G1` are its configs."""

import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.humanoids import unitree_g1
from robokit.assets.robots.quadrupeds import unitree_go1
from robokit.env import (
    Action,
    Build,
    Component,
    Env,
    EnvConfig,
    Event,
    Observation,
    Reset,
    Reward,
    Scene,
    Termination,
    Use,
)
from robokit.sim import SceneConfig, Sim, mjcf_scene


# --- scene ------------------------------------------------------------------
def build_scene(
    mjcf_path: Path,
    physics: SceneConfig,
    home: Sequence[float],
    foot_contact_type: mujoco.mjtObj,
    foot_contacts: Sequence[str],
    torso: str,
    foot_geoms: str,
    foot_friction: Sequence[Tuple[float, float]],
    terrains: Optional[Mapping[str, float]] = None,
    tile: float = 8.0,
    rows: int = 10,
    border: float = 20.0,
    contacts: Mapping[str, str] = {},
    self_collision: Optional[str] = None,
    njmax: int = 300,
    nconmax: Optional[int] = None,
    maxmatch: int = 64,
) -> Scene:
    """The robot on a plane (or a grid of `terrains`), its contact sensors and its randomized physics.

    Args:
        mjcf_path: The robot's MJCF.
        physics: The physics (`SceneConfig.apply`).
        home: The initial qpos: the base's pose, then the joint angles.
        foot_contact_type: The feet's terrain contacts are those of geoms or of body subtrees.
        foot_contacts: Their names.
        torso: The body levelled by the upright reward, its center of mass randomized.
        foot_geoms: Foot collision geoms, a pattern; their friction is randomized.
        foot_friction: Ranges: sliding uniform, torsional and rolling log-uniform.
        terrains: The terrain's columns and the share of robots spawning on each; None: a plane.
        tile: Each sub-terrain's square (m).
        rows: The terrain's rows, of difficulty 0 to 1.
        border: The flat border around the grid (m).
        contacts: Sensors by name, each the terrain contacts of the robot's geoms matching a pattern.
        self_collision: The body whose subtree's self-contacts count, if the MJCF has no self-collision sensors.
        njmax: Constraints per world.
        nconmax: Contacts per world.
        maxmatch: Contacts a contact sensor can match.

    Returns:
        A `Scene`: sensors "foot_contact", "robot/self_collision", `contacts`'s; on a terrain, `terrain/*` numerics.
    """
    robot_spec = mjcf_scene.build_robot_spec(mjcf_path, prefix="robot/")
    spec = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))], floor=False)
    origins = np.zeros((1, 1, 3))
    if terrains is None:
        terrain = spec.worldbody.add_body(name="terrain")
        terrain.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.01])
    else:  # the body "terrain": a column of tiles per kind, a row per difficulty; each tile's spawn origin
        origins = mjcf_scene.build_terrain(spec, list(terrains), rows=rows, tile=tile, border=border)
        spec.add_numeric(name="terrain/origins", data=np.ravel(origins))
        spec.add_numeric(name="terrain/shape", data=origins.shape[:2])
        spec.add_numeric(name="terrain/shares", data=list(terrains.values()))  # of the worlds, by column
        bounds = (rows * tile / 2 + border, len(terrains) * tile / 2 + border)  # m: the base's x and y
        spec.add_numeric(name="terrain/size", data=(tile, *bounds))
    # the initial state: each actuator holds its joint's home angle
    q = np.array(home)
    model = spec.compile()
    spec.add_key(name="init_state", qpos=q, ctrl=q[model.jnt_qposadr[model.actuator_trnid[:, 0]]])
    for part in foot_contacts:  # each foot's contact flag and net force against the terrain
        mjcf_scene.build_contact_sensor(
            spec,
            f"foot_contact_{part}",
            (foot_contact_type, f"robot/{part}"),
            (mujoco.mjtObj.mjOBJ_BODY, "terrain"),
            data=("found", "force"),
            reduce="netforce",
        )
    for name, pattern in contacts.items():  # each matching geom's contact flag and force against the terrain
        for geom in [geom.name for geom in spec.geoms if re.fullmatch(f"robot/{pattern}", geom.name)]:
            for reading in ("found", "force"):
                mjcf_scene.build_contact_sensor(
                    spec,
                    f"{name}_{geom.removeprefix('robot/')}_{reading}",
                    (mujoco.mjtObj.mjOBJ_GEOM, geom),
                    (mujoco.mjtObj.mjOBJ_BODY, "terrain"),
                    data=(reading,),
                )
    if self_collision and not any(sensor.name.startswith("robot/self_collision_") for sensor in spec.sensors):
        subtree = (mujoco.mjtObj.mjOBJ_XBODY, f"robot/{self_collision}")
        for reading in ("found", "force"):  # its contacts with itself
            name = f"robot/self_collision_{self_collision}_{reading}"
            mjcf_scene.build_contact_sensor(spec, name, subtree, subtree, data=(reading,))
    spec.add_numeric(name="contact_sensor_maxmatch", data=[maxmatch])  # MuJoCo Warp's contacts a sensor matches
    spec.add_text(name="joystick/foot_geoms", data=foot_geoms)  # for `_setup`'s randomization
    spec.add_numeric(name="joystick/foot_friction", data=np.ravel(foot_friction))
    spec.add_text(name="joystick/torso", data=torso)
    return Scene(physics.apply(spec), setup=_setup, torch_stream=True, key="init_state", njmax=njmax, nconmax=nconmax)


def _setup(sim: Sim) -> None:
    """Randomize the encoder bias, the feet's friction (one draw per world for all) and the torso's center of mass."""
    mjm, robot = sim.mjm, sim.entity("robot")
    robot.data.encoder_bias.uniform_(-0.015, 0.015)  # rad
    pattern = f"robot/{sim.text('joystick/foot_geoms')}"
    feet = [g for g in range(mjm.ngeom) if re.fullmatch(pattern, mjm.geom(g).name)]
    friction = mjm.numeric("joystick/foot_friction").data.reshape(-1, 2)
    for axis, (lo, hi) in enumerate(friction):  # sliding uniform, torsional and rolling log-uniform
        sim.set_random("geom_friction", (feet, axis), lo, hi, log=axis > 0)
    torso_id = robot.find_bodies([sim.text("joystick/torso")])[0]
    sim.set_random("body_ipos", (robot.body_ids[torso_id],), (-0.025, -0.025, -0.03), (0.025, 0.025, 0.03), add=True)


# --- components ---------------------------------------------------------------
class Command(Component):
    """Twist commands (x, y m/s; yaw rad/s), new on reset and every 3 to 8 s, steered to their target headings.

    Args:
        std: The `pose` reward's widths by joint name for standing, walking and running (rad).

    Attributes:
        pose: exp(-mean (joint - home)^2 / std^2), with the commanded gait's widths.
    """

    def __init__(self, env: Env, std: Mapping[str, Tuple[float, float, float]]):
        n, device = env.num_envs, env.device
        self.env, self.stage, self.robot = env, None, env.sim.entity("robot")
        names = self.robot.joint_names
        widths = [next(s for key, s in std.items() if key in name) for name in names]
        self.std = torch.tensor(widths, device=device).T  # (standing, walking, running) x joint
        self.pose = torch.zeros(n, device=device)
        self.ranges = torch.zeros(3, 2, device=device)  # x, y and yaw, set by `widen`
        self.command = torch.zeros(n, 3, device=device)
        self.time_left = torch.zeros(n, device=device)
        self.heading = torch.zeros(n, device=device)
        self.is_heading = torch.zeros(n, dtype=torch.bool, device=device)
        self.is_standing = torch.zeros(n, dtype=torch.bool, device=device)
        self.widen(0)

    def update(self, env: Env):
        """The event: new commands where theirs ran out."""
        self.time_left -= env.dt
        self.resample(self.time_left <= 0)

    def reset(self, mask: torch.Tensor):
        self.resample(mask)

    @torch.compile
    def step(self, env: Env):
        robot, speed = self.robot.data, self.speed()
        gait = (speed >= 0.05).long() + (speed >= 1.5).long()
        self.pose.copy_(torch.exp(-((robot.joint_pos - robot.default_joint_pos) ** 2 / self.std[gait] ** 2).mean(1)))

    def speed(self) -> torch.Tensor:
        """The commanded speed: linear (m/s) + yaw (rad/s)."""
        return self.command[:, :2].norm(dim=1) + self.command[:, 2].abs()

    def twist(self, env: Env) -> torch.Tensor:
        """The commands `(num_envs, 3)`: x, y (m/s) and yaw (rad/s)."""
        return self.command

    def posture(self, env: Env) -> torch.Tensor:
        """The `pose` reward, from this step."""
        return self.pose

    def track_lin_vel(self, env: Env) -> torch.Tensor:
        """exp(-(the base's x, y velocity's error from the command's and its z velocity)^2 / 0.5^2)."""
        target, v = self.command, self.robot.data.root_link_lin_vel_b
        return torch.exp(-(((target[:, :2] - v[:, :2]) ** 2).sum(1) + v[:, 2] ** 2) / 0.5**2)

    def track_ang_vel(self, env: Env) -> torch.Tensor:
        """exp(-(the base's yaw rate's error from the command's and its roll and pitch rates)^2 / 0.5)."""
        target, w = self.command, self.robot.data.root_link_ang_vel_b
        return torch.exp(-((target[:, 2] - w[:, 2]) ** 2 + (w[:, :2] ** 2).sum(1)) / 0.5)

    @staticmethod
    def curriculum(env: Env, step: int):
        """The command curriculum (`widen`)."""
        env.component(Command).widen(step)

    def widen(self, step: int):
        """The curriculum: the x and yaw speed ranges widen after 5000 and 10000 iterations of 24 env steps."""
        ranges = [(-1.0, 1.0), (-1.0, 1.0), (-0.5, 0.5)]
        if step >= 5000 * 24:
            ranges[0] = (-1.5, 2.0)
            ranges[2] = (-0.7, 0.7)
        if step >= 10000 * 24:
            ranges[0] = (-2.0, 3.0)
        if ranges != self.stage:  # a copy to the GPU only when they change
            self.stage = ranges
            self.ranges.copy_(torch.tensor(ranges))

    @torch.compile
    def resample(self, new: torch.Tensor):
        """New commands in the `new` worlds, then each heading command's yaw speed toward its target heading."""
        n, device = self.env.num_envs, self.env.device
        low, high = self.ranges.T
        sampled = low + (high - low) * torch.rand(n, 3, device=device)
        forward_only = torch.rand(n, device=device) <= 0.2  # 20%: walk forward at 0.3 m/s or more
        forward = torch.zeros_like(sampled)
        forward[:, 0] = sampled[:, 0].abs().clamp(min=0.3)
        command = torch.where(forward_only[:, None], forward, sampled)
        self.command.copy_(torch.where(new[:, None], command, self.command))
        heading = math.pi * (2 * torch.rand(n, device=device) - 1)
        self.heading.copy_(torch.where(new, heading, self.heading))
        is_heading = (torch.rand(n, device=device) <= 0.3) & ~forward_only  # 30%: turn to a heading
        self.is_heading.copy_(torch.where(new, is_heading, self.is_heading))
        is_standing = torch.rand(n, device=device) <= 0.1  # 10%: stand still
        self.is_standing.copy_(torch.where(new, is_standing, self.is_standing))
        self.time_left.copy_(torch.where(new, 3.0 + 5.0 * torch.rand(n, device=device), self.time_left))  # s
        error = self.heading - self.robot.data.heading_w
        error = torch.atan2(error.sin(), error.cos())  # wrapped to [-pi, pi]
        yaw_speed = (0.5 * error).clamp(self.ranges[2, 0], self.ranges[2, 1])  # rad/s
        self.command[:, 2] = torch.where(self.is_heading, yaw_speed, self.command[:, 2])
        self.command.masked_fill_(self.is_standing[:, None], 0.0)


class Feet(Component):
    """The feet's terrain contacts, touchdowns, speeds, heights and swing peaks; their penalties and observation.

    Args:
        sites: The feet's sites.

    Attributes:
        clearance: |foot height - 0.1 m| x horizontal foot speed, while commanded to move.
        swing_height: (swing peak / 0.1 m - 1)^2 at each touchdown, while commanded to move.
        slip: The squared horizontal speed of the feet in contact, while commanded to move.
        landing: The contact force at each touchdown (N), while commanded to move.
        state: The heights, air times, contacts and log contact forces; no contact in a world just reset.
    """

    def __init__(self, env: Env, command: Command, sites: Sequence[str]):
        self.env, self.command, n = env, command, env.num_envs
        self.contact = env.sim.build_contact_sensor("foot_contact", track_air_time=True)  # with air times
        self.robot = env.sim.entity("robot")
        self.sites = torch.tensor(self.robot.find_sites(sites), device=env.device)  # a tensor: a list index copies
        self.in_contact = torch.zeros(n, len(sites), dtype=torch.bool, device=env.device)
        self.landed = torch.zeros_like(self.in_contact)
        self.speed = torch.zeros(n, len(sites), device=env.device)
        self.height, self.peak = torch.zeros_like(self.speed), torch.zeros_like(self.speed)
        self.clearance, self.swing_height, self.slip, self.landing = torch.zeros(4, n, device=env.device)
        self.state = torch.zeros(n, len(sites) * 3 + self.contact.data.force[0].numel(), device=env.device)

    def update(self, env: Env):
        """The event, after the rewards: the heights the observation and the next step read."""
        self.peak.copy_(torch.where(self.landed, 0.0, self.peak))  # a touchdown starts a new swing
        self.height.copy_(self.heights(env))
        self.state.copy_(self.observe(env))  # in place, as is all state here: CUDA graphs replay it

    @torch.compile
    def step(self, env: Env):
        self.contact.update()
        self.in_contact.copy_(self.contact.data.found > 0)
        self.landed.copy_(self.contact.compute_first_contact(env.dt))  # touched down during this step
        self.peak.copy_(torch.where(self.in_contact, self.peak, torch.maximum(self.peak, self.height)))
        self.speed.copy_(self.robot.data.site_lin_vel_w[:, self.sites, :2].norm(dim=-1))  # horizontal
        moving = self.command.speed() > 0.05
        self.clearance.copy_(((self.height - 0.1).abs() * self.speed).sum(1) * moving)
        self.swing_height.copy_(((self.peak / 0.1 - 1) ** 2 * self.landed).sum(1) * moving)
        self.slip.copy_((self.speed**2 * self.in_contact).sum(1) * moving)
        self.landing.copy_((self.contact.data.force.norm(dim=-1) * self.landed).sum(1) * moving)

    def reset(self, mask: torch.Tensor):
        self.contact.reset(mask)
        self.peak.copy_(torch.where(mask[:, None], 0.0, self.peak))
        self.height.copy_(self.heights(self.env))
        self.state.copy_(self.observe(self.env))

    def heights(self, env: Env) -> torch.Tensor:
        """Each foot's height above the plane (m), within [0, 1]."""
        return self.robot.data.site_pos_w[:, self.sites, 2].clamp(0.0, 1.0)

    @torch.compile
    def observe(self, env: Env) -> torch.Tensor:
        """The feet's heights, air times, contacts and log contact forces; no contact in a world just reset."""
        contact = self.contact.data
        fresh = env.steps.eq(0)[:, None]  # contact sensors are stale after a reset; the feet start in the air
        in_contact = (contact.found > 0) & ~fresh
        force = (contact.force * ~fresh[..., None]).flatten(1)
        return torch.cat(
            [self.height, contact.current_air_time, in_contact.float(), force.sign() * force.abs().log1p()], 1
        )

    def observation(self, env: Env) -> torch.Tensor:
        """`state`, the critic's observation."""
        return self.state

    def penalty(self, env: Env, name: Literal["clearance", "swing_height", "slip", "landing"]) -> torch.Tensor:
        """Penalty `name` (an attribute), from this step."""
        return getattr(self, name)


# --- rewards ----------------------------------------------------------------
def upright(env: Env, body: str) -> torch.Tensor:
    """exp(-|the z components of body `body`'s (the torso's) x and y axes|^2 / 0.2)."""
    robot = env.sim.entity("robot")
    tilt = robot.data.body_link_mat_w[:, robot.find_bodies([body])[0], 2, :2]
    return torch.exp(-(tilt**2).sum(1) / 0.2)


def sensor_l2(env: Env, sensor: str) -> torch.Tensor:
    """Sensor `sensor`'s squared reading, summed, such as a G1's angular momentum."""
    return (env.sim.get_sensor(sensor) ** 2).sum(1)


# --- configs ----------------------------------------------------------------
GO1_SCENE: Dict[str, Any] = {
    "mjcf_path": unitree_go1.MJCF_PATH,
    "physics": SceneConfig(
        timestep=0.005,
        cone=mujoco.mjtCone.mjCONE_ELLIPTIC,
        impratio=10.0,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=50,
    ),
    "home": [0, 0, 0.278, 1, 0, 0, 0, *[0.1, 0.9, -1.8, -0.1, 0.9, -1.8] * 2],
    "foot_contact_type": mujoco.mjtObj.mjOBJ_GEOM,
    "foot_contacts": [f"{leg}_foot_collision" for leg in ("FR", "FL", "RR", "RL")],
    "torso": "trunk",
    "foot_geoms": r"(FR|FL|RR|RL)_foot_collision",
    "foot_friction": [(0.3, 1.5), (1e-4, 2e-2), (1e-5, 5e-3)],
}
"""The Go1's `build_scene` arguments."""
G1_SCENE: Dict[str, Any] = {
    "mjcf_path": unitree_g1.MJCF_PATH,
    "physics": SceneConfig(
        timestep=0.005,
        cone=mujoco.mjtCone.mjCONE_PYRAMIDAL,
        impratio=1.0,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=50,
    ),
    # each leg: hip pitch, roll and yaw, knee, ankle pitch and roll
    "home": [
        *[0, 0, 0.76, 1, 0, 0, 0],
        *([-0.312, 0, 0, 0.669, -0.363, 0] * 2),
        *[0, 0, 0, 0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0],
    ],
    "foot_contact_type": mujoco.mjtObj.mjOBJ_XBODY,
    "foot_contacts": ["left_ankle_roll_link", "right_ankle_roll_link"],
    "torso": "torso_link",
    "foot_geoms": r"(left|right)_foot[1-7]_collision",
    "foot_friction": [(0.3, 1.2)],
}
"""The G1's `build_scene` arguments."""


def observations(imu: str) -> Dict[str, List[Observation]]:
    """The actor's (noisy, encoder-biased) and the critic's observations, the base's velocity at site `imu`."""
    return {
        "policy": [
            Observation(mdp.base_lin_vel, noise=0.5, point=imu, pure=True),
            Observation(mdp.base_ang_vel, noise=0.2, pure=True),
            Observation(mdp.projected_gravity, noise=0.05, pure=True),
            Observation(mdp.joint_pos, biased=True, noise=0.01, pure=True),
            Observation(mdp.joint_vel, noise=1.5, pure=True),
            Observation(mdp.last_action, pure=True),
            Observation(Command.twist, pure=True),
        ],
        "critic": [
            Observation(mdp.base_lin_vel, point=imu, pure=True),
            Observation(mdp.base_ang_vel, pure=True),
            Observation(mdp.projected_gravity, pure=True),
            Observation(mdp.joint_pos, pure=True),
            Observation(mdp.joint_vel, pure=True),
            Observation(mdp.last_action, pure=True),
            Observation(Command.twist, pure=True),
            Observation(Feet.observation, pure=True),
        ],
    }


GO1 = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=Build(build_scene, **GO1_SCENE),
    devices={"robot": mdp.joint_driver},
    actions=Action(mdp.JointTarget.targets, device="robot"),
    observations=observations("robot/imu"),
    components={
        "action": Use(mdp.JointTarget, biased=True, soft=0.9),  # 90% of each joint's range is penalty-free
        "push": Use(mdp.Push, push=(0.5, 0.5, 0.4, 0.52, 0.52, 0.78)),
        "command": Use(Command, std={"hip": (0.05, 0.3, 0.3), "thigh": (0.05, 0.3, 0.3), "calf": (0.1, 0.6, 0.6)}),
        "feet": Use(Feet, sites=("FR", "FL", "RR", "RL")),
    },
    rewards={  # per second
        "track_linear_velocity": Reward(Command.track_lin_vel, weight=2.0),
        "track_angular_velocity": Reward(Command.track_ang_vel, weight=2.0),
        "upright": Reward(upright, weight=1.0, body="trunk"),
        "pose": Reward(Command.posture, weight=1.0),
        "dof_pos_limits": Reward(mdp.joint_pos_limits, weight=-1.0, soft=0.9),
        "action_rate_l2": Reward(mdp.action_rate_l2, weight=-0.1),
        "foot_clearance": Reward(Feet.penalty, weight=-2.0, name="clearance"),
        "foot_swing_height": Reward(Feet.penalty, weight=-0.25, name="swing_height"),
        "foot_slip": Reward(Feet.penalty, weight=-0.1, name="slip"),
        "soft_landing": Reward(Feet.penalty, weight=-1e-5, name="landing"),
    },
    terminations={
        "diverged": Termination(mdp.diverged, max_speed=100.0),
        "fell": Termination(mdp.tilted, up=math.cos(math.radians(70.0))),  # the base past 70 degrees
        "timeout": Termination(mdp.time_out, time_out=True, steps=1000),  # 20 s
    },
    resets={  # the base at home, moved, raised 1 to 5 cm and turned; the joints at home; at rest
        "base": Reset(mdp.reset_base, xy=0.5, z=(0.01, 0.05), yaw=3.14),
        "joints": Reset(mdp.reset_joints, clamp=True, soft=0.9),
    },
    events={"push": Event(mdp.Push.apply), "command": Event(Command.update), "feet": Event(Feet.update)},
    curriculum=Command.curriculum,
)
"""The Go1 on 4096 worlds."""
G1_POSE_STD = {
    "hip_pitch": (0.05, 0.3, 0.5),
    "hip_roll": (0.05, 0.15, 0.2),
    "hip_yaw": (0.05, 0.15, 0.2),
    "knee": (0.05, 0.35, 0.6),
    "ankle_pitch": (0.05, 0.25, 0.35),
    "ankle_roll": (0.05, 0.1, 0.15),
    "waist_yaw": (0.05, 0.2, 0.3),
    "waist_roll": (0.05, 0.08, 0.08),
    "waist_pitch": (0.05, 0.1, 0.2),
    "wrist": (0.05, 0.3, 0.3),
    "shoulder_pitch": (0.05, 0.15, 0.5),
    "shoulder_roll": (0.05, 0.15, 0.2),
    "shoulder_yaw": (0.05, 0.1, 0.15),
    "elbow": (0.05, 0.15, 0.35),
}
"""The G1's pose reward widths by joint name (rad): standing, walking, running."""
G1 = replace(
    GO1,
    scene=Build(build_scene, **G1_SCENE),
    observations=observations("robot/imu_in_pelvis"),
    components={
        **GO1.components,
        "command": Use(Command, std=G1_POSE_STD),
        "feet": Use(Feet, sites=("left_foot", "right_foot")),
    },
    rewards={
        **GO1.rewards,
        "upright": Reward(upright, weight=1.0, body="torso_link"),
        "body_ang_vel": Reward(mdp.body_ang_vel_xy, weight=-0.05, body="torso_link"),
        "angular_momentum": Reward(sensor_l2, weight=-0.02, sensor="robot/root_angmom"),
        "self_collisions": Reward(mdp.contact_force, weight=-1.0, sensor="robot/self_collision"),
    },
)
"""The G1 on 4096 worlds."""


__all__ = ["G1", "G1_SCENE", "GO1", "GO1_SCENE", "Command", "Feet", "build_scene", "observations"]
