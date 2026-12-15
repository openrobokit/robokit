"""CartPole balancing and swing-up with a relative position drive."""

import math
from dataclasses import replace
from typing import Optional

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, RenderConfig, mjcf_scene
from robokit.tasks.classic_control import cartpole


def build_scene() -> Scene:
    """Build the cart, position servo, pole velocity sensors, and fixed camera."""
    spec = cartpole.build_spec(1)
    for name, sensor in (
        ("pole_velocity", mujoco.mjtSensor.mjSENS_FRAMELINVEL),
        ("pole_angular_velocity", mujoco.mjtSensor.mjSENS_FRAMEANGVEL),
    ):
        spec.add_sensor(name=name, type=sensor, objtype=mujoco.mjtObj.mjOBJ_BODY, objname="pole_1")
    model = mjcf_scene.compile_with_lighting(spec)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.actuator_gear[0, 0] = 1
    model.actuator_ctrllimited[0] = False
    model.actuator_biastype[0] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_gainprm[0, 0] = 2000
    model.actuator_biasprm[0, :3] = (0, -2000, -200)
    model.cam_fovy[model.camera("fixed").id] = 90
    return Scene(model, cpu_state=True, step_refresh=True)


def balance_positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """The cart near the center and the pole near upright."""
    q[:, 0].uniform_(-0.1, 0.1, generator=rng)
    q[:, 1].uniform_(-0.034, 0.034, generator=rng)
    return q


def swingup_positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """The cart near the center and the pole near hanging down."""
    q.normal_(std=0.01, generator=rng)
    q[:, 1].add_(math.pi)
    return q


def position_target(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Convert the normalized action to a meter of target offset from the cart."""
    return env.sim.data.torch.qpos[:, :1] + action


def state(env: Env) -> torch.Tensor:
    """Read the cart and pole coordinates, rates, and world-frame pole velocities."""
    sim = env.sim
    data = sim.data.torch
    return mdp.pack_observation(
        env.num_envs, data.qpos, data.qvel, sim.get_sensor("pole_velocity"), sim.get_sensor("pole_angular_velocity")
    )


def upright_reward(env: Env) -> torch.Tensor:
    """Score a centered, upright pole held with slow motion and small actions."""
    data = env.sim.data.torch
    upright = (1 + data.qpos[:, 1].cos()) / 2
    centered = (1 + mdp.gaussian(data.qpos[:, 0], 2)) / 2
    slow = (1 + mdp.gaussian(data.qvel[:, 1], 5)) / 2
    control = 1 - 0.2 * env.action[:, 0].square()
    return (upright * centered * slow * control).float()


def fell(env: Env) -> torch.Tensor:
    """The pole has fallen below horizontal."""
    return env.sim.data.torch.qpos[:, 1].cos() < 0


SWINGUP = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=build_scene,
    devices={"drive": MotorDriver},
    actions=Action(position_target, device="drive", clip=1.0),
    observations={"policy": [Observation(state, pure=True)], "critic": [Observation(state, pure=True)]},
    rewards={"upright": Reward(upright_reward, weight=20)},
    terminations={"timeout": Termination.after_steps(1000)},
    components={"joint_state": Use(mdp.SampleJointState, positions=swingup_positions, velocity=0.01)},
    resets={"joint_state": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
)
BALANCE = replace(
    SWINGUP,
    components={"joint_state": Use(mdp.SampleJointState, positions=balance_positions, velocity=0.01)},
    terminations={**SWINGUP.terminations, "fell": Termination(fell)},
)
BALANCE_RGB = replace(
    BALANCE,
    cameras={"camera": RenderConfig("fixed")},
    observations={"policy": [Observation(mdp.rgb)], "critic": [Observation(state, pure=True)]},
)
SWINGUP_RGB = replace(
    BALANCE_RGB,
    components=SWINGUP.components,
    terminations=SWINGUP.terminations,
)
