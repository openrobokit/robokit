"""Planar Hopper standing and hopping with relative position drives."""

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Optional

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene
from robokit.tasks.classic_control.hopper import build_spec


if TYPE_CHECKING:
    from robokit.sim import Sim


_JOINTS = ("hip", "knee", "waist", "ankle")


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Reuse the planar hopper with proportional-derivative drives and partial contact readings."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    model.opt.timestep = 0.01
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.jnt_range[model.joint("hip").id, 0] = math.radians(-144)
    model.actuator_gear[:, 0] = 1
    model.actuator_ctrllimited[:] = False
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_gainprm[:, 0] = 100
    model.actuator_biasprm[:, :3] = (0, -100, -10)
    return Scene(model, device=device, cpu_state=True, step_refresh=True)


def _drives(sim: "Sim") -> SimDriver:
    """The hip, knee, waist and ankle drives."""
    return SimDriver(sim, _JOINTS)


class Drives(Component):
    """The drives' joint positions' addresses and their target offsets' scales, in `_JOINTS` order."""

    def __init__(self, env: Env):
        qpos = env.sim.data.torch.qpos
        self.joints = torch.tensor([int(env.sim.mjm.joint(joint).qposadr[0]) for joint in _JOINTS], device=qpos.device)
        self.scale = qpos.new_tensor((2.0, 2.0, 2.0, 0.8))

    def position_targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Add the requested hip, knee, waist, and ankle offsets to current angles."""
        return env.sim.data.torch.qpos[:, self.joints] + self.scale * action


def state(env: Env) -> torch.Tensor:
    """Read the joint state and the toe and heel contact forces."""
    sim = env.sim
    data = sim.data.torch
    return mdp.pack_observation(
        env.num_envs,
        data.qpos[:, 1:],
        data.qvel,
        sim.get_sensor("touch_toe").log1p(),
        sim.get_sensor("touch_heel").log1p(),
    )


def standing(env: Env) -> torch.Tensor:
    """Score torso height above the foot frame."""
    pos, mjm = env.sim.data.torch.xpos, env.sim.mjm
    height = pos[:, mjm.body("torso").id, 2] - pos[:, mjm.body("foot").id, 2]
    return ((0.6 <= height) & (height <= 2)).float()


def hopping(env: Env) -> torch.Tensor:
    """Score standing with forward speed between zero and two meters per second."""
    speed = env.sim.get_sensor("torso_subtreelinvel")[:, 0]
    return (standing(env) * (speed / 2).clamp(0, 1)).float()


STAND = EnvConfig(
    num_envs=4096,
    dt=0.04,
    scene=build_scene,
    devices={"drives": _drives},
    actions=Action(Drives.position_targets, device="drives", clip=1.0),
    observations={"policy": [Observation(state, pure=True)], "critic": [Observation(state, pure=True)]},
    rewards={"standing": Reward(standing, weight=25)},
    terminations={"timeout": Termination.after_steps(600)},
    components={"drives": Drives, "joint_state": mdp.SampleJointState},
    resets={"joint_state": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
)
HOP = replace(STAND, rewards={"hopping": Reward(hopping, weight=25)})
