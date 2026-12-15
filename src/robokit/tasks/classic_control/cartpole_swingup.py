"""Cartpole: a cart swings up (or balances) a pole on MuJoCo Warp worlds; `SWINGUP` and `BALANCE`."""

import math
from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SceneConfig, SimDriver, mjcf_scene


def build_scene() -> Scene:
    """A 1 kg cart on a 3.6 m slider, a 1 m pole of 0.1 kg, a 10 N motor and 10 ms steps, in `num_envs` worlds."""
    spec = mjcf_scene.build_scene_spec(floor=False)
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    cart = spec.worldbody.add_body(name="cartpole/cart", pos=[0.0, 0.0, 1.0])
    cart.add_joint(
        name="cartpole/slider",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1.0, 0.0, 0.0],
        limited=mujoco.mjtLimited.mjLIMITED_TRUE,
        range=[-1.8, 1.8],
        solref_limit=[0.08, 1.0],
        damping=5e-4,
    )
    cart.add_geom(name="cart", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.15, 0.1], mass=1.0)
    pole = cart.add_body(name="cartpole/pole")
    pole.add_joint(name="cartpole/hinge", axis=[0.0, 1.0, 0.0], damping=2e-6)
    pole.add_geom(
        name="pole", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, 1], size=[0.045, 0, 0], mass=0.1
    )
    spec.add_actuator(
        name="slide",
        target="cartpole/slider",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        gear=[10.0, 0, 0, 0, 0, 0],
        ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
        ctrlrange=[-1.0, 1.0],
    )
    return Scene(
        SceneConfig(timestep=0.01).apply(spec), torch_stream=True
    )  # entity "cartpole": joints the slider, then the hinge


def state(env: Env) -> torch.Tensor:
    """Cart position, the pole angle's cosine and sine, cart and pole velocities."""
    data = env.sim.entity("cartpole").data
    joint_pos, joint_vel = data.joint_pos, data.joint_vel
    angle = joint_pos[:, 1]
    return torch.stack([joint_pos[:, 0], angle.cos(), angle.sin(), joint_vel[:, 0], joint_vel[:, 1]], 1)


def smooth(env: Env) -> torch.Tensor:
    """Upright x centered x small control x small pole velocity, in [0, 1]."""
    data = env.sim.entity("cartpole").data
    centered = (1 + 0.1 ** ((data.joint_pos[:, 0] / 2.0) ** 2)) / 2  # Gaussian: 0.1 at the margin
    slow = (1 + 0.1 ** ((data.joint_vel[:, 1] / 5.0) ** 2)) / 2
    control = env.action[:, 0]
    return (data.joint_pos[:, 1].cos() + 1) / 2 * centered * (4 + (1 - control**2).clamp(min=0.0)) / 5 * slow


def spread(env: Env, step: int):
    """Spread episodes that are in step, as after a full reset, over their length (the `timeout` termination's)."""
    episode = env.config.terminations["timeout"].params["steps"]
    env.steps.copy_(torch.where((env.steps == env.steps[0]).all(), torch.randint_like(env.steps, episode), env.steps))


SWINGUP = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=build_scene,
    devices={"cart": SimDriver},  # the slider's motor: the action pushes with action x 10 N, clamped to [-1, 1]
    actions=Action(mdp.raw_action, device="cart"),
    observations={"policy": [Observation(state)], "critic": [Observation(state)]},
    rewards={"smooth_reward": Reward(smooth, weight=1.0)},
    terminations={"timeout": Termination(mdp.time_out, time_out=True, steps=1000)},  # 50 s
    resets={
        "joints": Reset(mdp.reset_joints, entity="cartpole", home=(0.0, math.pi), offset=(0.0, 0.034), velocity=0.01)
    },
    curriculum=spread,
)
BALANCE = replace(  # upright
    SWINGUP,
    resets={"joints": Reset(mdp.reset_joints, entity="cartpole", home=(0.0, 0.0), offset=(0.1, 0.034), velocity=0.01)},
)


__all__ = ["BALANCE", "SWINGUP", "build_scene", "smooth", "state"]
