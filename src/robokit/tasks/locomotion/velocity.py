"""Track planar velocity commands with legged robots on flat or uneven ground."""

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp

from robokit import mdp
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
from robokit.sim import Sim, mjcf_scene


def build_scene(*, robot: Literal["go2", "go1"] = "go2", rough: bool = False) -> Scene:
    """The Go2 or Go1 in a velocity-tracking stance, with position servos and terrain contact sensors."""
    if robot == "go2":
        from robot_descriptions import go2_mj_description

        path, body, calf_effort = Path(go2_mj_description.MJCF_PATH), "base", 45.43
    else:
        from robokit.assets.robots.quadrupeds import unitree_go1

        path, body, calf_effort = Path(unitree_go1.MJCF_PATH), "trunk", 35.55
    spec = mjcf_scene.build_robot_spec(path, prefix="robot/")
    for actuator in spec.actuators:
        effort = calf_effort if "calf" in actuator.target else 23.7
        actuator.set_to_position(kp=25.0, kv=0.5)
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange[:] = (-effort, effort)
    for geom in spec.geoms:
        if geom.group == 3 or geom.name.endswith("_collision"):
            geom.name = geom.name or f"{geom.parent.name}_collision_{geom.id}"
            geom.contype, geom.conaffinity = 0, 1
            geom.friction[0] = 0.6
    home = {}
    for joint in spec.joints:
        name = joint.name.removeprefix("robot/")
        if joint.type != mujoco.mjtJoint.mjJNT_FREE and name.endswith("_joint"):
            side, part, _ = name.split("_")
            home[name] = {
                "hip": 0.1 if side.endswith("L") else -0.1,
                "thigh": 0.8 if side.startswith("F") else 1.0,
                "calf": -1.5,
            }[part]
    legs = ("FL", "FR", "RL", "RR")
    names = legs if body == "base" else tuple(f"{leg}_foot_collision" for leg in legs)
    feet = tuple((mujoco.mjtObj.mjOBJ_GEOM, name) for name in names)
    flat_go2 = robot == "go2" and not rough  # its caps: 1.5x what 64 random worlds reach
    return build_velocity_scene(
        spec, body, feet, home, 0.4, rough, com_range=(0.05, 0.05, 0.01),
        njmax=416 if flat_go2 else None, nconmax=112 if flat_go2 else None,
    )  # fmt: skip


def build_velocity_scene(
    robot: Any,
    body: str,
    feet: Tuple[Tuple[Any, str], ...],
    home_angles: Dict[str, float],
    height: float,
    rough: bool,
    *,
    com_range: Optional[Tuple[float, float, float]] = None,
    timestep: float = 0.005,
    terrain_builder: Optional[Callable[[Any], np.ndarray]] = None,
    undesired: Tuple[Tuple[Any, str], ...] = (),
    foot_force: bool = False,
    mass_scale: Optional[Tuple[float, float]] = (0.8, 1.25),
    njmax: Optional[int] = None,
    nconmax: Optional[int] = None,
) -> Scene:
    """Attach `robot` to flat or rough ground with trunk, foot and `undesired` contact sensors and a home keyframe."""
    for key in list(robot.keys):
        robot.delete(key)
    spec = mjcf_scene.build_scene_spec([(robot, (0, 0, 0, 1, 0, 0, 0))], floor=False, timestep=timestep)
    if rough:
        origins = (
            terrain_builder(spec)
            if terrain_builder is not None
            else mjcf_scene.build_terrain(
                spec, kinds=("stairs", "stairs_inv", "random_rough", "slope", "slope_inv"), rows=6
            )
        )
    else:
        terrain = spec.worldbody.add_body(name="terrain")
        terrain.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.1), contype=1, conaffinity=0)
        origins = np.zeros((1, 1, 3))
    for geom in spec.body("terrain").geoms:
        geom.contype, geom.conaffinity = 1, 0
    spec.add_numeric(name="terrain/shape", data=origins.shape[:2])  # the tiles' rows and columns, for `Terrain`
    spec.add_numeric(name="terrain/origins", data=np.ravel(origins))  # each tile's spawn origin
    ground = (mujoco.mjtObj.mjOBJ_BODY, "terrain")
    mjcf_scene.build_contact_sensor(
        spec,
        "body_contact_trunk",
        (mujoco.mjtObj.mjOBJ_BODY, f"robot/{body}"),
        ground,
        data=("found", "force"),
        reduce="netforce",
    )
    for kind, foot in feet:
        name = f"foot_contact_{foot}"
        mjcf_scene.build_contact_sensor(
            spec, name if foot_force else f"{name}_found", (kind, f"robot/{foot}"), ground,
            data=("found", "force") if foot_force else ("found",), reduce="netforce" if foot_force else "none",
        )  # fmt: skip
    for kind, name in undesired:
        mjcf_scene.build_contact_sensor(
            spec,
            f"undesired_contact_{name}",
            (kind, f"robot/{name}"),
            ground,
            data=("found", "force"),
            reduce="netforce",
        )
    model = spec.compile()
    home = model.qpos0.copy()
    home[2] = height
    for name, value in home_angles.items():
        home[model.joint(f"robot/{name}").qposadr[0]] = value
    spec.add_key(name="home", qpos=home, ctrl=home[model.jnt_qposadr[model.actuator_trnid[:, 0]]])
    spec.add_text(name="velocity/trunk", data=f"robot/{body}")  # for `_setup`'s randomization
    if mass_scale is not None:
        spec.add_numeric(name="velocity/mass_scale", data=mass_scale)
    if com_range is not None:
        spec.add_numeric(name="velocity/com_range", data=com_range)
    # entity "robot" (soft limits 0.9), sensors "body_contact", "foot_contact", "undesired_contact"
    return Scene(spec, setup=_setup, torch_stream=True, key="home", njmax=njmax, nconmax=nconmax)


def _setup(sim: Sim) -> None:
    """Randomize the trunk's mass (log-uniform scale) and center of mass per world, as numerics `velocity/*` ask."""
    mjm = sim.mjm
    trunk = mjm.body(sim.text("velocity/trunk"))
    numerics = [mjm.numeric(i).name for i in range(mjm.nnumeric)]
    if "velocity/mass_scale" in numerics:
        low, high = mjm.numeric("velocity/mass_scale").data * trunk.mass[0]
        sim.set_random("body_mass", (trunk.id,), low, high, log=True)
    if "velocity/com_range" in numerics:
        com_range = mjm.numeric("velocity/com_range").data
        sim.set_random("body_ipos", (trunk.id,), -com_range, com_range, add=True)


class Terrain(Component):
    """The tiles' spawn origins `(rows, columns, 3)`, which the scene holds as numerics `terrain/shape`, `/origins`."""

    def __init__(self, env: Env):
        mjm = env.sim.mjm
        rows, columns = mjm.numeric("terrain/shape").data.astype(int)
        origins = mjm.numeric("terrain/origins").data.reshape(rows, columns, 3)
        self.origins = torch.as_tensor(origins, dtype=torch.float32, device=env.device)

    def spawn(self, env: Env, mask: torch.Tensor, scale: Tuple[float, float] = (0.5, 1.5)):
        """Reset the base around a terrain spawn and scale the standing joint angles independently."""
        robot, origins = env.sim.entity("robot", 0.9), self.origins
        lo, hi = scale
        rows, cols = origins.shape[:2]
        level = torch.randint(rows, (env.num_envs,), device=env.device)
        column = torch.arange(env.num_envs, device=env.device) % cols
        mdp.reset_base(env, mask, xy=0.5, yaw=3.14, velocity=0.5, origin=origins[level, column])
        home = robot.data.default_joint_pos
        q = home * (lo + (hi - lo) * torch.rand_like(robot.data.joint_pos))
        q = q.clamp(*robot.data.soft_joint_pos_limits.T)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
        ctrl = env.sim.data.torch.ctrl
        ctrl.copy_(torch.where(mask[:, None], home[robot.actuated_ids], ctrl))
        warmstart = env.sim.data.torch.qacc_warmstart
        warmstart.masked_fill_(mask[:, None], 0.0)


class VelocityCommand(Component):
    """A per-world command for planar velocity and yaw rate."""

    command: torch.Tensor

    def observe(self, env: Env) -> torch.Tensor:
        """Read the commanded twist in the centered robot frame."""
        return self.command


class Command(VelocityCommand):
    """Sample planar velocity and a target heading for each ten-second interval."""

    def __init__(
        self,
        env: Env,
        x: Tuple[float, float] = (-1, 1),
        y: Tuple[float, float] = (-1, 1),
        yaw: Tuple[float, float] = (-1, 1),
        standing_fraction: float = 0.02,
    ):
        self.env = env
        self.command = torch.zeros((env.num_envs, 3), device=env.device)
        self.low = self.command.new_tensor((x[0], y[0], -math.pi))
        self.span = self.command.new_tensor((x[1], y[1], math.pi)) - self.low
        self.yaw = yaw
        self.standing_fraction = standing_fraction
        self.heading = torch.zeros_like(env.steps, dtype=torch.float32)
        self.standing = torch.zeros_like(env.steps, dtype=torch.bool)
        self.age = torch.zeros_like(env.steps)

    def reset(self, mask: torch.Tensor):
        target = self.low + self.span * torch.rand_like(self.command)
        self.command[:, :2].copy_(torch.where(mask[:, None], target[:, :2], self.command[:, :2]))
        self.heading.copy_(torch.where(mask, target[:, 2], self.heading))
        self.standing.copy_(torch.where(mask, torch.rand_like(self.heading) < self.standing_fraction, self.standing))
        self.age.masked_fill_(mask, 0)
        self._steer()

    def advance(self, env: Env):
        """Resample each expired command after scoring the previous one."""
        self.age.add_(1)
        self.reset(self.age >= round(10 / env.dt))

    def _steer(self):
        error = self.heading - self.env.sim.entity("robot").data.heading_w
        self.command[:, 2].copy_((0.5 * torch.atan2(error.sin(), error.cos())).clamp(*self.yaw))
        self.command.masked_fill_(self.standing[:, None], 0.0)


class FootAirTime(Component):
    """Reward each completed swing's air time above 0.5 seconds when moving."""

    def __init__(
        self, env: Env, command: VelocityCommand, biped: bool = False, threshold: float = 0.5, sensor_stride: int = 1
    ):
        self.command = command
        self.sensor = env.sim.contact("foot_contact")
        self.biped, self.threshold, self.sensor_stride = biped, threshold, sensor_stride
        self.air_time = torch.zeros_like(self.sensor.data.found, dtype=torch.float32)
        self.last_air_time = torch.zeros_like(self.air_time)
        self.last_contact_time = torch.zeros_like(self.air_time)
        self.contact_time = torch.zeros_like(self.air_time)
        self.reward = torch.zeros(env.num_envs, device=env.device)

    def step(self, env: Env):
        stride = self.sensor_stride
        dt = env.dt * stride / env.sim.substeps
        for found in self.sensor.data.found_history[stride - 1 :: stride]:
            touching = found > 0
            self.last_air_time.copy_(torch.where(touching & (self.air_time > 0), self.air_time, self.last_air_time))
            if self.biped:
                last_touch = ~touching & (self.contact_time > 0)
                self.last_contact_time.copy_(torch.where(last_touch, self.contact_time, self.last_contact_time))
            self.air_time.copy_(torch.where(touching, 0.0, self.air_time + dt))
            self.contact_time.copy_(torch.where(touching, self.contact_time + dt, 0.0))
        landed = (self.contact_time > 0) & (self.contact_time <= env.dt + 1e-6)
        moving = torch.linalg.vector_norm(self.command.command[:, :2], dim=1) > 0.1
        if self.biped:
            contact = self.contact_time > 0
            duration = torch.where(contact, self.contact_time, self.air_time)
            swing = duration.amin(1).clamp(max=self.threshold)
            reward = swing * (contact.sum(1) == 1)
        else:
            reward = ((self.last_air_time - self.threshold) * landed).sum(1)
        self.reward.copy_(reward * moving)

    def score(self, env: Env) -> torch.Tensor:
        """Read the swing reward computed at the end of the latest step."""
        return self.reward

    def reset(self, mask: torch.Tensor):
        self.air_time.masked_fill_(mask[:, None], 0.0)
        self.last_air_time.masked_fill_(mask[:, None], 0.0)
        self.last_contact_time.masked_fill_(mask[:, None], 0.0)
        self.contact_time.masked_fill_(mask[:, None], 0.0)
        self.reward.masked_fill_(mask, 0.0)


class HeightScan(Component):
    """A yaw-aligned grid measuring the height of the base above nearby ground."""

    def __init__(self, env: Env, body: Optional[str] = None):
        self.env = env
        n, device = env.num_envs, env.device
        self.body = None if body is None else env.sim.entity("robot").find_bodies([body])[0]
        x, y = torch.meshgrid(torch.linspace(-0.8, 0.8, 17), torch.linspace(-0.5, 0.5, 11), indexing="xy")
        self.offset = torch.stack((x.flatten(), y.flatten()), 0).to(device)
        size = len(self.offset[0])
        self.points = torch.zeros(n, size, 3, device=device)
        self.direction = torch.zeros_like(self.points)
        self.direction[..., 2] = -1
        self.distance = torch.zeros(n, size, device=device)
        self.values = torch.zeros_like(self.distance)
        self.height = torch.zeros(n, device=device)
        self.rays = wp.from_torch(self.points, dtype=wp.vec3), wp.from_torch(self.direction, dtype=wp.vec3)
        self.hits = wp.from_torch(self.distance), wp.empty((n, size), dtype=wp.vec3, device=env.sim.device)  # pyright: ignore[reportArgumentType]
        self.hits += (wp.empty((n, size), dtype=int, device=env.sim.device),)

    def step(self, env: Env):
        robot = env.sim.entity("robot").data
        heading = robot.heading_w[:, None]
        t_world_scan = robot.root_link_pos_w if self.body is None else robot.body_link_pos_w[:, self.body]
        x, y = self.offset
        self.points[..., 0].copy_(t_world_scan[:, 0:1] + heading.cos() * x - heading.sin() * y)
        self.points[..., 1].copy_(t_world_scan[:, 1:2] + heading.sin() * x + heading.cos() * y)
        self.points[..., 2].copy_(t_world_scan[:, 2:3] + 20.0)
        env.sim.cast_rays(*self.rays, self.hits, groups=[0])  # geom group 0: the terrain
        hit = self.distance >= 0
        height = torch.where(hit, self.distance - 20.0, 0.0)
        self.values.copy_(torch.where(hit, (height - 0.5).clamp(-1.0, 1.0), -1.0))
        fallback = robot.root_link_pos_w[:, 2]
        self.height.copy_(torch.where(hit.any(1), height.sum(1) / hit.sum(1).clamp(min=1), fallback))

    def reset(self, mask: torch.Tensor):
        self.step(self.env)

    def observe(self, env: Env) -> torch.Tensor:
        """Read the normalized terrain samples."""
        return self.values


def joint_targets(env: Env, action: torch.Tensor, scale: float = 0.25) -> torch.Tensor:
    """Position targets are a fixed offset in radians from the standing configuration."""
    robot = env.sim.entity("robot")
    return robot.data.default_joint_pos[robot.actuated_ids] + scale * action


def track_planar_velocity(env: Env) -> torch.Tensor:
    """Reward matching the commanded forward and lateral velocity with a Gaussian of width 0.5 m/s."""
    command = env.component(VelocityCommand).command[:, :2]
    return torch.exp(-(command - mdp.base_lin_vel(env)[:, :2]).square().sum(1) / 0.25)


def track_yaw_rate(env: Env) -> torch.Tensor:
    """Reward matching the commanded yaw rate with a Gaussian of width 0.5 rad/s."""
    return torch.exp(-(env.component(VelocityCommand).command[:, 2] - mdp.base_ang_vel(env)[:, 2]).square() / 0.25)


def planar_base_cost(env: Env, term: str) -> torch.Tensor:
    """Penalize vertical speed, roll and pitch rates or horizontal gravity."""
    if term == "vertical_speed":
        value = mdp.base_lin_vel(env)[:, 2:]
    elif term == "roll_pitch_rate":
        value = mdp.base_ang_vel(env)[:, :2]
    else:
        value = mdp.projected_gravity(env)[:, :2]
    return value.square().sum(1)


def joint_effort(env: Env) -> torch.Tensor:
    """Sum the squared torques applied at the joints."""
    return env.sim.entity("robot").data.qfrc_actuator.square().sum(1)


def height_error(env: Env, target: float = 0.4, rough: bool = False) -> torch.Tensor:
    """Squared error of the standing height above the terrain."""
    height = env.component(HeightScan).height if rough else env.sim.entity("robot").data.root_link_pos_w[:, 2]
    return (height - target).square()


def velocity_observations(rough: bool = False) -> Dict[str, Any]:
    """The policy's noisy proprioception, command and last action (and height scan), and the critic's clean copy."""
    terms = [
        Observation(mdp.base_lin_vel, noise=0.1, pure=True),
        Observation(mdp.base_ang_vel, noise=0.2, pure=True),
        Observation(mdp.projected_gravity, noise=0.05, pure=True),
        Observation(VelocityCommand.observe, pure=True),
        Observation(mdp.joint_pos, noise=0.01, pure=True),
        Observation(mdp.joint_vel, noise=1.5, pure=True),
        Observation(mdp.last_action, pure=True),
    ]
    if rough:
        terms.append(Observation(HeightScan.observe, noise=0.1, pure=True))
    critic = [Observation(term.fn, pure=True, **term.params) for term in terms]
    return {"policy": terms, "critic": critic}


GO2_VELOCITY = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"robot": mdp.joint_driver},
    actions=Action(joint_targets, device="robot"),
    observations=velocity_observations(),
    rewards={
        "linear_tracking": Reward(track_planar_velocity, weight=1.5),
        "yaw_tracking": Reward(track_yaw_rate, weight=0.75),
        "vertical_speed": Reward(planar_base_cost, weight=-2.0, term="vertical_speed"),
        "roll_pitch_rates": Reward(planar_base_cost, weight=-0.05, term="roll_pitch_rate"),
        "flat_orientation": Reward(planar_base_cost, weight=-2.5, term="horizontal_gravity"),
        "joint_effort": Reward(joint_effort, weight=-0.0002),
        "joint_acceleration": Reward(mdp.joint_acc_l2, weight=-2.5e-7),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.005),
        "swing_air_time": Reward(FootAirTime.score, weight=0.25),
        "standing_height": Reward(height_error, weight=-30.0),
    },
    terminations={
        "base_contact": Termination(mdp.contact_force, sensor="body_contact", force=1.0),
        "timeout": Termination.after_steps(1000),
    },
    resets={"state": Reset(Terrain.spawn)},
    components={
        "terrain": Terrain,
        "command": Command,
        "swing_air_time": FootAirTime,
        "push": Use(mdp.Push, push=(0.5, 0.5, 0, 0, 0, 0), period=(10.0, 15.0)),
    },
    events={"command": Event(Command.advance), "push": Event(mdp.Push.apply)},
)

GO2_ROUGH_VELOCITY = replace(
    GO2_VELOCITY,
    scene=Build(build_scene, rough=True),
    observations=velocity_observations(rough=True),
    components={**GO2_VELOCITY.components, "scan": HeightScan},
    rewards={
        **GO2_VELOCITY.rewards,
        "flat_orientation": Reward(planar_base_cost, weight=0.0, term="horizontal_gravity"),
        "swing_air_time": Reward(FootAirTime.score, weight=0.01),
        "standing_height": Reward(height_error, weight=-30.0, rough=True),
    },
)


GO1_VELOCITY = replace(
    GO2_VELOCITY,
    scene=Build(build_scene, robot="go1"),
    rewards={
        **{name: value for name, value in GO2_VELOCITY.rewards.items() if name != "standing_height"},
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.01),
    },
)

GO1_ROUGH_VELOCITY = replace(
    GO2_ROUGH_VELOCITY,
    scene=Build(build_scene, robot="go1", rough=True),
    rewards={
        **GO1_VELOCITY.rewards,
        "flat_orientation": Reward(planar_base_cost, weight=0.0, term="horizontal_gravity"),
        "swing_air_time": Reward(FootAirTime.score, weight=0.01),
    },
)
