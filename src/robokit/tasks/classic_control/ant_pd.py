"""Walk or run a four-legged Ant with relative position drives."""

import math
from dataclasses import replace
from typing import Any, Optional

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import RenderConfig, Sim, SimDriver, mjcf_scene


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Use the shared Ant geometry with compliant drives, foot touch, and a tracking camera."""
    from robokit.tasks.locomotion.ant import JOINT_NAMES, build_spec

    joints = JOINT_NAMES[::2] + JOINT_NAMES[1::2]
    feet = joints[4:]
    bodies = ("torso", *joints)
    spec = build_spec()
    for body in bodies:
        for prefix, kind in (
            ("linear", mujoco.mjtSensor.mjSENS_FRAMELINVEL),
            ("angular", mujoco.mjtSensor.mjSENS_FRAMEANGVEL),
        ):
            spec.add_sensor(name=f"{prefix}_{body}", type=kind, objtype=mujoco.mjtObj.mjOBJ_BODY, objname=body)
    spec.add_sensor(
        name="com_velocity", type=mujoco.mjtSensor.mjSENS_SUBTREELINVEL, objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname="torso",
    )  # fmt: skip
    for foot, (x, y) in zip(feet, ((0.4, 0.4), (-0.4, 0.4), (-0.4, -0.4), (0.4, -0.4))):
        spec.body(foot).add_site(
            name=f"{foot}_touch", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=(0, 0, 0, x, y, 0), size=(0.081, 0, 0), group=5,
        )  # fmt: skip
        spec.add_sensor(
            name=f"{foot}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"{foot}_touch",
        )  # fmt: skip
    spec.body("torso").add_camera(
        name="policy", mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK, pos=(0.5, -2, 1),
        xyaxes=(2, 0.5, 0, -0.5, 2, 4.25), fovy=60,
    )  # fmt: skip
    model = mjcf_scene.compile_with_lighting(spec)
    model.opt.timestep, model.opt.integrator = 0.005, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.dof_armature[6:] = 0.01
    model.actuator_gear[:, 0] = 1
    model.actuator_ctrllimited[:] = False
    model.actuator_forcelimited[:] = True
    model.actuator_forcerange[:] = (-100, 100)
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_gainprm[:, 0] = 1000
    model.actuator_biasprm[:, :3] = (0, -1000, -100)
    return Scene(model, device=device, cpu_state=True, step_refresh=True)


class Drives(Component):
    """The drives' joints, hips first and ankles second, the bodies the policy sees and the joints' home."""

    def __init__(self, env: Env):
        from robokit.tasks.locomotion.ant import JOINT_NAMES

        mjm, qpos = env.sim.mjm, env.sim.data.torch.qpos
        self.joints = JOINT_NAMES[::2] + JOINT_NAMES[1::2]
        self.q_adr = torch.tensor([int(mjm.joint(name).qposadr[0]) for name in self.joints], device=qpos.device)
        self.qd_adr = torch.tensor([int(mjm.joint(name).dofadr[0]) for name in self.joints], device=qpos.device)
        self.bodies = torch.tensor([mjm.body(body).id for body in ("torso", *self.joints)], device=qpos.device)
        self.home = qpos.new_tensor((0, 0, 0, 0, 1, -1, -1, 1))
        """The joints' start angles, in `q_adr` order."""

    def position_target(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Add up to a radian at each hip and ankle."""
        return env.sim.data.torch.qpos[:, self.q_adr] + action

    def observe(self, env: Env) -> torch.Tensor:
        """Read the Ant's joints, per-link velocity and orientation, torso height, and foot touches."""
        sim = env.sim
        data = sim.data.torch
        start = int(sim.mjm.sensor("linear_torso").adr[0])
        velocities = data.sensordata[:, start : start + 54].reshape(env.num_envs, 9, 2, 3)
        return mdp.pack_observation(
            env.num_envs, data.qpos[:, self.q_adr], data.qvel[:, self.qd_adr], sim.get_sensor("com_velocity"),
            velocities[:, :, 1], velocities[:, :, 0], data.qpos[:, 2], data.xquat[:, self.bodies].transpose(1, 2),
            *[sim.get_sensor(f"{foot}_touch").log1p() for foot in self.joints[4:]],
        )  # fmt: skip


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """Level at 0.575 m, the joints near home."""
    drives = env.component(Drives)
    q[:, 2] = 0.575
    q[:, 3] = q[:, 6] = math.sqrt(0.5)
    q[:, drives.q_adr] = drives.home + q[:, 7:].uniform_(-0.01, 0.01, generator=rng)
    return q


def _velocities(
    _env: Env, sim: Any, _ids: torch.Tensor, q: torch.Tensor, _targets: Any, rng: Optional[torch.Generator]
):
    """Small random joint velocities, the root's still."""
    sim.data.torch.qvel[: len(q), 6:].uniform_(-0.01, 0.01, generator=rng)


def _driver(sim: Sim) -> SimDriver:
    """Command hips first and ankles second in physical leg order."""
    from robokit.tasks.locomotion.ant import JOINT_NAMES

    return SimDriver(sim, JOINT_NAMES[::2] + JOINT_NAMES[1::2])


def score(env: Env, speed: float) -> torch.Tensor:
    """Reward forward speed and torso clearance with modest commands."""
    height = env.sim.data.torch.qpos[:, 2]
    upright = mdp.gaussian((0.55 - height).clamp_min(0), 0.1375)
    forward = (env.sim.get_sensor("com_velocity")[:, 0] / speed).clamp(0, 1)
    restraint = 1 - 0.2 * env.action.square().mean(1)
    return (upright * forward * restraint).float()


WALK = EnvConfig(
    num_envs=4096,
    dt=0.025,
    scene=build_scene,
    devices={"drives": _driver},
    actions=Action(Drives.position_target, device="drives", clip=1),
    observations={
        "policy": [Observation(Drives.observe, pure=True)],
        "critic": [Observation(Drives.observe, pure=True)],
    },
    rewards={"forward": Reward(score, weight=40, speed=0.5)},
    terminations={"timeout": Termination.after_steps(1000)},
    components={
        "drives": Drives,
        "joint_state": Use(mdp.SampleJointState, positions=_positions, randomize=_velocities),
    },
    resets={"joint_state": Reset(mdp.SampleJointState.sample)},
    skip_empty_reset=True,
)
RUN = replace(WALK, rewards={"forward": Reward(score, weight=40, speed=4.0)})
WALK_RGB = replace(
    WALK,
    cameras={"camera": RenderConfig("policy")},
    observations={"policy": [Observation(mdp.rgb)], "critic": [Observation(Drives.observe, pure=True)]},
)
RUN_RGB = replace(WALK_RGB, rewards=RUN.rewards)
