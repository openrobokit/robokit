"""Swing a pendulum upright from the middle of a driven four-bar linkage."""

import math
from typing import Any

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import MotorDriver, mjcf_scene


_JOINTS = ("drive", "crossbar", "pendulum", "follow")
"""The crank, coupler, pole and rocker hinges."""


def build_scene(*, device: Any = None) -> Scene:
    """Build a closed parallelogram with a separate pendulum hinge."""
    spec = mjcf_scene.procedural_spec("fourbar", 1 / 120, disabled=("contact",))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(3, 3, 0.05), material="grid")
    spec.worldbody.add_light(pos=(0, 0, 4))
    spec.worldbody.add_camera(name="side", pos=(3.2, 0, 1.9), xyaxes=(0, 1, 0, 0, 0, 1))
    base = spec.worldbody.add_body(name="base", pos=(0, 0, 1.5))
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.07, 0.24, 0.035), rgba=(0.24, 0.26, 0.30, 1))
    link_inertia = {
        "explicitinertial": True,
        "mass": 1,
        "ipos": (0, 0, 0.25),
        "inertia": (0.0209083, 0.0209083, 0.00015),
    }
    crank = base.add_body(name="crank", pos=(0, -0.2, 0), **link_inertia)
    rocker = base.add_body(name="rocker", pos=(0, 0.2, 0), **link_inertia)
    for body, name, damping in ((crank, "drive", 10.0), (rocker, "follow", 0.0)):
        body.add_joint(
            name=name,
            axis=(1, 0, 0),
            range=(-math.pi / 3, math.pi / 3),
            limited=mujoco.mjtLimited.mjLIMITED_TRUE,
            damping=damping,
        )
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=(0, 0, 0, 0, 0, 0.5),
            size=(0.018, 0, 0),
            rgba=(0.18, 0.42, 0.53, 1),
        )
    coupler = crank.add_body(
        name="coupler",
        pos=(0, 0, 0.5),
        mass=1,
        ipos=(0, 0.2, 0),
        inertia=(0.0134083, 0.00015, 0.0134083),
        explicitinertial=True,
    )
    coupler.add_joint(name="crossbar", axis=(1, 0, 0))
    coupler.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(0, 0, 0, 0, 0.4, 0), size=(0.022, 0, 0), rgba=(0.18, 0.42, 0.53, 1)
    )
    coupler.add_site(name="left_pin", pos=(0, 0.4, 0), size=(0.012, 0, 0))
    rocker.add_site(name="right_pin", pos=(0, 0, 0.5), size=(0.012, 0, 0))
    closure = spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, name1="coupler", name2="rocker", solref=(0.015, 1.0))
    closure.data[:3] = (0, 0.4, 0)
    if tuple(int(v) for v in mujoco.__version__.split(".")[:3]) >= (3, 2, 3):
        closure.objtype = mujoco.mjtObj.mjOBJ_BODY

    pole = coupler.add_body(
        name="pole",
        pos=(0, 0.2, 0),
        mass=1,
        ipos=(0, 0, 0.47),
        inertia=(0.0836333, 0.0834667, 0.0004333),
        explicitinertial=True,
    )
    pole.add_joint(name="pendulum", axis=(1, 0, 0))
    pole.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(0, 0, 0, 0, 0, 1), size=(0.025, 0, 0), rgba=(0.79, 0.43, 0.20, 1)
    )
    mjcf_scene.motor(spec, "crank", "drive", gear=50, limits=(-8, 8))
    return Scene(spec.compile(), device=device, cpu_state=True)


def state(env: Env) -> torch.Tensor:
    """Pole orientation and velocity, then the crank angle and velocity."""
    crank, pole = (int(env.sim.mjm.joint(name).qposadr[0]) for name in ("drive", "pendulum"))
    q, v = env.sim.data.torch.qpos, env.sim.data.torch.qvel
    angle = q[:, pole]
    return torch.stack((angle.cos(), angle.sin(), v[:, pole], q[:, crank], v[:, crank]), dim=1).float()


class Upright(Component):
    """Reward the pole's uprightness and track half a second continuously within the target cone."""

    def __init__(self, env: Env):
        self.pole = int(env.sim.mjm.joint("pendulum").qposadr[0])
        self.hold_steps = round(0.5 / env.dt)
        self.steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reward(self, env: Env) -> torch.Tensor:
        """The pole angle's cosine; also counts each world's steps held within the cone."""
        upright = env.sim.data.torch.qpos[:, self.pole].cos()
        self.steps.add_(1)
        self.steps.masked_fill_(upright <= 0.9, 0)
        self.success.copy_(self.steps >= self.hold_steps)
        return upright

    def reset(self, mask: torch.Tensor):
        self.steps.masked_fill_(mask, 0)
        self.success.masked_fill_(mask, False)


def speed(env: Env, axis: int) -> torch.Tensor:
    """Return absolute angular speed for the crank or pole."""
    return env.sim.data.torch.qvel[:, int(env.sim.mjm.joint(_JOINTS[axis]).qposadr[0])].abs()


def effort(env: Env) -> torch.Tensor:
    """Return squared effort in normalized action coordinates."""
    return env.action[:, 0].square()


def _edit_linkage(sim: Any, ids: torch.Tensor):
    """Sample the crank and pole in `sim`'s first `len(ids)` worlds, the other two hinges on the closed loop."""
    crank, coupler, pole, rocker = (int(sim.mjm.joint(name).qposadr[0]) for name in _JOINTS)
    q, v = sim.data.torch.qpos[: len(ids)], sim.data.torch.qvel[: len(ids)]
    q[:, crank].uniform_(-math.pi / 4, math.pi / 4)
    q[:, pole].uniform_(-math.pi, math.pi)
    v[:, crank].uniform_(-0.5, 0.5)
    v[:, pole].uniform_(-0.5, 0.5)
    q[:, coupler], q[:, rocker] = -q[:, crank], q[:, crank]
    v[:, coupler], v[:, rocker] = -v[:, crank], v[:, crank]


def reset_linkage(env: Env, mask: torch.Tensor):
    """Sample the two independent coordinates and put all four hinges on the closed loop."""
    ids = mask.nonzero(as_tuple=True)[0]
    if ids.numel() == 0:
        return
    env.sim.reset_batch(_edit_linkage, ids, (), 0, True)


SWINGUP = EnvConfig(
    num_envs=4096,
    dt=1 / 60,
    scene=build_scene,
    devices={"crank": MotorDriver},
    actions=Action(mdp.raw_action, device="crank"),
    observations={"policy": [Observation(state, pure=True)], "critic": [Observation(state, pure=True)]},
    components={"upright": Upright},
    rewards={
        "upright": Reward(Upright.reward, weight=1),
        "pole_speed": Reward(speed, weight=-0.01, axis=2),
        "crank_speed": Reward(speed, weight=-0.05, axis=0),
        "effort": Reward(effort, weight=-0.01),
    },
    resets={"linkage": Reset(reset_linkage)},
    terminations={"timeout": Termination.after_steps(300)},
    reset_kinematics=False,
    skip_empty_reset=True,
)
