"""Torque-controlled Ant walking toward a distant target on flat ground, and the walking terms Humanoid shares."""

import math
from typing import Optional, Sequence, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch
from mujoco import mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene


_LEGS = (
    ("front_left", 1, 1, 1),
    ("front_right", -1, 1, -1),
    ("left_back", -1, -1, -1),
    ("right_back", 1, -1, 1),
)
JOINT_NAMES = tuple(f"{leg}_{link}" for leg, *_ in _LEGS for link in ("leg", "foot"))
FEET = JOINT_NAMES[1::2]
HOME = tuple(q for _, _, _, bend in _LEGS for q in (0.0, bend * math.pi / 4))


def build_spec() -> mujoco.MjSpec:
    """Build a four-legged ant with axial hips, diagonal knees, and force-sensing feet."""
    spec = mjcf_scene.procedural_spec("ant", 1 / 120)
    world = spec.worldbody
    world.add_light(pos=(0, -2, 4), dir=(0, 1, -2))
    world.add_geom(name="floor", type=mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.1), conaffinity=2, rgba=(0.29, 0.32, 0.33, 1))
    torso = world.add_body(name="torso", pos=(0, 0, 0.5))
    torso.add_freejoint(name="base")
    parts = {"density": 5, "contype": 2, "conaffinity": 1, "friction": (1, 0.005, 0.0001)}
    torso.add_geom(type=mjtGeom.mjGEOM_SPHERE, size=(0.25, 0, 0), rgba=(0.22, 0.31, 0.37, 1), **parts)
    for name, sx, sy, bend in _LEGS:
        dx, dy = 0.2 * sx, 0.2 * sy
        upper = (0, 0, 0, dx, dy, 0)
        torso.add_geom(
            type=mjtGeom.mjGEOM_CAPSULE, size=(0.08, 0, 0), fromto=upper, rgba=(0.22, 0.31, 0.37, 1), **parts
        )
        leg = torso.add_body(name=f"{name}_leg", pos=(dx, dy, 0))
        foot = leg.add_body(name=f"{name}_foot", pos=(dx, dy, 0))
        leg.add_geom(type=mjtGeom.mjGEOM_CAPSULE, size=(0.08, 0, 0), fromto=upper, rgba=(0.40, 0.55, 0.60, 1), **parts)
        foot.add_geom(
            type=mjtGeom.mjGEOM_CAPSULE,
            size=(0.08, 0, 0),
            fromto=(0, 0, 0, 2 * dx, 2 * dy, 0),
            rgba=(0.28, 0.67, 0.61, 1),
            **parts,
        )
        axis = (-bend * sy / math.sqrt(2), bend * sx / math.sqrt(2), 0)
        limits = (30, 100) if bend > 0 else (-100, -30)
        leg.add_joint(
            name=leg.name,
            type=mjtJoint.mjJNT_HINGE,
            axis=(0, 0, 1),
            range=(-40, 40),
            limited=mjtLimited.mjLIMITED_TRUE,
            armature=0.05,
        )
        foot.add_joint(
            name=foot.name,
            type=mjtJoint.mjJNT_HINGE,
            axis=axis,
            range=limits,
            limited=mjtLimited.mjLIMITED_TRUE,
            armature=0.05,
        )
        for joint in (leg.name, foot.name):
            mjcf_scene.motor(spec, joint, joint, gear=7.5, limits=(-1, 1))
        theta = math.atan2(axis[1], axis[0]) / 2
        foot.add_site(name=foot.name, quat=(math.cos(theta), 0, 0, math.sin(theta)), size=(0.008, 0, 0))
        for measure, kind in (("force", mjtSensor.mjSENS_FORCE), ("torque", mjtSensor.mjSENS_TORQUE)):
            spec.add_sensor(name=f"{foot.name}_{measure}", type=kind, objtype=mjtObj.mjOBJ_SITE, objname=foot.name)
    return spec


def build_walk_scene(model: mujoco.MjModel, *, device: Optional[str] = None) -> Scene:
    """Build a floating-base scene, its feet's force and torque sensors named `<foot>_force`, `<foot>_torque`."""
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return Scene(model, torch_stream=True, step_refresh=True, cpu_state=True, device=device)


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the Ant walking scene on the environment's selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    model.dof_damping[6:] = 0.1
    return build_walk_scene(model, device=device)


class Walk(Component):
    """The joints' home, limits and normalization, the feet's wrench readings, the effort ratios (gears / the largest).

    Args:
        feet: The feet, whose sensors `<foot>_force` and `<foot>_torque` the policy reads.
        home: The joints' start angles; None: zeros.
    """

    def __init__(self, env: Env, feet: Sequence[str], home: Optional[Sequence[float]]):
        sim, mjm = env.sim, env.sim.mjm
        data = sim.data.torch
        limits = data.qpos.new_tensor(mjm.jnt_range[1:]).float()
        center = limits.mean(dim=1)
        gears = mjm.actuator_gear[:, 0]
        self.home = data.qpos.new_tensor(home) if home is not None else data.qpos.new_zeros(mjm.nu)
        self.joint_limits = limits[:, 0], limits[:, 1]
        self.joint_center = center
        self.joint_scale = 2.0 / (limits[:, 1] - limits[:, 0])
        self.feet_wrench = tuple(sim.get_sensor(f"{foot}_{part}") for foot in feet for part in ("force", "torque"))
        self.effort_ratios = center.new_tensor(gears / gears.max())
        self.walk_target = center.new_tensor((1000, 0))
        self.torso_com = center.new_tensor(mjm.body_ipos[1])

    def state(self, env: Env) -> Tuple[torch.Tensor, ...]:
        """The distance to the target, torso rotation, its up and heading alignment, and normalized joint angles."""
        data = env.sim.data.torch
        q = data.qpos.float()
        to_target = self.walk_target - q[:, :2]
        distance = torch.linalg.vector_norm(to_target, dim=1)
        R_world_torso = data.xmat[:, 1].float()
        up = R_world_torso[:, 2, 2]
        heading = (R_world_torso[:, :2, 0] * to_target).sum(dim=1) / distance.clamp_min(1e-6)
        angles = (q[:, 7:] - self.joint_center) * self.joint_scale
        return distance, R_world_torso, up, heading, angles

    def restart(self, env: Env, mask: torch.Tensor):
        """The reset: the masked worlds' joints near home, slowly moving."""
        mdp.reset_sim(env, mask)
        q = env.sim.data.torch.qpos[:, 7:]
        v = env.sim.data.torch.qvel[:, 6:]
        low, high = self.joint_limits
        start = (self.home + 0.4 * torch.rand_like(q) - 0.2).clamp(low, high)
        q.copy_(torch.where(mask[:, None], start, q))
        v.copy_(torch.where(mask[:, None], 0.2 * torch.rand_like(v) - 0.1, v))
        env.sim.forward()

    def observe(self, env: Env, velocity_scale: float, angular_scale: float, wrench_scale: float) -> torch.Tensor:
        """Local root and joint state, scaled foot wrenches and the last action."""
        data = env.sim.data.torch
        q, v = data.qpos.float(), data.qvel.float()
        _, R_world_torso, up, heading, joint_pos = self.state(env)
        v_linear = (R_world_torso.transpose(1, 2) @ v[:, :3, None]).squeeze(2)
        v_angular = v[:, 3:6]
        com = self.torso_com.expand_as(v_angular)
        v_com = v_linear + torch.linalg.cross(v_angular, com)
        yaw = torch.atan2(R_world_torso[:, 1, 0], R_world_torso[:, 0, 0])
        roll = torch.atan2(R_world_torso[:, 2, 1], up)
        to_target = self.walk_target - q[:, :2]
        aim = torch.atan2(to_target[:, 1], to_target[:, 0]) - yaw
        aim = torch.atan2(aim.sin(), aim.cos())
        geometry = torch.stack((yaw, roll, aim, up, heading), dim=1)
        feet_wrench = torch.cat(self.feet_wrench, dim=1).float()
        return torch.cat(
            (
                q[:, 2:3],
                v_com,
                v_angular * angular_scale,
                geometry,
                joint_pos,
                v[:, 6:] * velocity_scale,
                feet_wrench * wrench_scale,
                env.action,
            ),
            dim=1,
        )

    def reward(
        self, env: Env, alive: float, effort: float, energy: float, limit_cost: float, limit_threshold: float
    ) -> torch.Tensor:
        """Reward staying alive, upright and headed to the target, minus effort, energy and joint-limit costs."""
        _, _, up, heading, angles = self.state(env)
        v = env.sim.data.torch.qvel[:, 6:].float()
        ratios = self.effort_ratios
        energy_used = (env.action.abs() * v.abs() * ratios).sum(dim=1)
        joint_limit = ((angles.abs() - limit_threshold).clamp_min(0) * ratios).sum(dim=1) / (1 - limit_threshold)
        return (
            alive * ~env.terminated
            + 0.1 * (up > 0.93)
            + 0.5 * (heading / 0.8).clamp_max(1)
            - effort * env.action.square().sum(dim=1)
            - energy * energy_used
            - limit_cost * joint_limit
        )


class Progress(Component):
    """Change in distance to the target per second."""

    def __init__(self, env: Env, walk: Walk):
        self.env, self.walk = env, walk
        self.previous = torch.full((env.num_envs,), 1000.0, device=env.device)

    def reset(self, mask: torch.Tensor):
        """Set the distance at the start of each newly reset episode."""
        distance, *_ = self.walk.state(self.env)
        self.previous.copy_(torch.where(mask, distance, self.previous))

    def score(self, env: Env) -> torch.Tensor:
        distance, *_ = self.walk.state(env)
        speed = (self.previous - distance) / env.dt
        self.previous.copy_(distance)
        return speed


def fallen(env: Env, height: float) -> torch.Tensor:
    """The torso is below `height`."""
    return env.sim.data.torch.qpos[:, 2] < height


def failure_cost(env: Env) -> torch.Tensor:
    """The termination flag per second, so a fall costs its full weight."""
    return env.terminated.float() / env.dt


ANT = EnvConfig(
    num_envs=4096,
    dt=1 / 60,
    scene=build_scene,
    devices={"motor": MotorDriver},
    actions=Action(mdp.raw_action, device="motor", clip=None),
    observations={
        "policy": [Observation(Walk.observe, pure=True, velocity_scale=0.2, angular_scale=1.0, wrench_scale=0.1)],
        "critic": [Observation(Walk.observe, pure=True, velocity_scale=0.2, angular_scale=1.0, wrench_scale=0.1)],
    },
    components={"walk": Use(Walk, feet=FEET, home=HOME), "progress": Progress},
    rewards={
        "progress": Reward(Progress.score, weight=1.0),
        "walking": Reward(
            Walk.reward, weight=1.0, alive=0.5, effort=0.005, energy=0.05, limit_cost=0.1, limit_threshold=0.99
        ),
        "fall": Reward(failure_cost, weight=-2.0),
    },
    terminations={"fall": Termination(fallen, height=0.31), "timeout": Termination.after_steps(960)},
    resets={"joints": Reset(Walk.restart)},
    reset_kinematics=False,
)
