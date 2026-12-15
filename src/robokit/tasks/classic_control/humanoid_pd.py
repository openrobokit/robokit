"""Position-controlled humanoid standing, walking, and running."""

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import RenderConfig, SimDriver, mjcf_scene
from robokit.tasks.classic_control.humanoid import build_spec


if TYPE_CHECKING:
    from robokit.sim import Sim


_JOINTS = (
    "abdomen_z", "right_shoulder1", "left_shoulder1", "abdomen_y", "right_shoulder2", "left_shoulder2",
    "abdomen_x", "right_elbow", "left_elbow", "right_hip_x", "left_hip_x", "right_hip_z", "left_hip_z",
    "right_hip_y", "left_hip_y", "right_knee", "left_knee", "right_ankle_y", "left_ankle_y", "right_ankle_x",
    "left_ankle_x",
)  # fmt: skip
_BODIES = (
    "torso", "head", "lower_waist", "right_upper_arm", "left_upper_arm", "pelvis",
    "right_lower_arm", "left_lower_arm", "right_hand", "left_hand", "right_thigh", "left_thigh",
    "right_shin", "left_shin", "right_foot", "left_foot",
)  # fmt: skip


def build_scene(*, pixels: bool = False, device: Optional[str] = None) -> Scene:
    """Reuse the classical humanoid with joint drives, an upright start, and foot-floor contacts."""
    spec = build_spec()
    for axis, kind in (
        ("x", mujoco.mjtSensor.mjSENS_FRAMEXAXIS),
        ("y", mujoco.mjtSensor.mjSENS_FRAMEYAXIS),
        ("z", mujoco.mjtSensor.mjSENS_FRAMEZAXIS),
    ):
        spec.add_sensor(name=f"torso_{axis}axis", type=kind, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname="torso")
    for name in _BODIES:
        for prefix, kind in (
            ("linear", mujoco.mjtSensor.mjSENS_FRAMELINVEL),
            ("angular", mujoco.mjtSensor.mjSENS_FRAMEANGVEL),
        ):
            spec.add_sensor(name=f"{prefix}_{name}", type=kind, objtype=mujoco.mjtObj.mjOBJ_BODY, objname=name)
    if pixels:
        spec.body("torso").add_camera(
            name="policy", pos=(0, -3, 1), xyaxes=(1, 0, 0, 0, 1, 3), fovy=60, mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        )  # fmt: skip
    model = mjcf_scene.compile_with_lighting(spec)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.name != "floor" and not model.body(int(geom.bodyid[0])).name.endswith("_foot"):
            model.geom_contype[i] = model.geom_conaffinity[i] = 0
    model.actuator_gear[:, 0] = 1
    model.actuator_ctrllimited[:] = False
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_gainprm[:, 0] = 100
    model.actuator_biasprm[:, :3] = (0, -100, -10)
    return Scene(model, device=device, cpu_state=True, step_refresh=True)


def _drives(sim: "Sim") -> SimDriver:
    """The joint drives, in `_JOINTS` order."""
    return SimDriver(sim, _JOINTS)


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """Upright at 1.3 m with slightly bent joints."""
    q[:, 2] = 1.3
    q[:, 7:].uniform_(-0.01, 0.01, generator=rng)
    return q


def _stand_positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """`_positions` facing a random yaw."""
    q = _positions(env, q, rng)
    yaw = q[:, 3].clone().uniform_(-math.pi, math.pi, generator=rng)
    q[:, 3] = (0.5 * yaw).cos()
    q[:, 6] = (0.5 * yaw).sin()
    return q


def _velocities(
    _env: Env, sim: Any, _ids: torch.Tensor, q: torch.Tensor, _targets: Any, rng: Optional[torch.Generator]
):
    """Small random joint velocities, the root's still."""
    sim.data.torch.qvel[: len(q), 6:].uniform_(-0.01, 0.01, generator=rng)


def joint_targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """The action as the drives' joint position targets."""
    return action.to(env.sim.data.torch.ctrl)


class Joints(Component):
    """The drives' joints' addresses, in `_JOINTS` order, and the hands' and feet's bodies."""

    def __init__(self, env: Env):
        mjm, device = env.sim.mjm, env.sim.data.torch.qpos.device
        self.q_adr = torch.tensor([int(mjm.joint(name).qposadr[0]) for name in _JOINTS], device=device)
        self.qd_adr = torch.tensor([int(mjm.joint(name).dofadr[0]) for name in _JOINTS], device=device)
        limbs = [mjm.body(f"{side}_{part}").id for side in ("left", "right") for part in ("hand", "foot")]
        self.limbs = torch.tensor(limbs, device=device)

    def observations(self, env: Env, stand: bool = False) -> torch.Tensor:
        """Read ordered joint state, extremities, and the torso and link velocities."""
        sim = env.sim
        data, mjm = sim.data.torch, sim.mjm
        torso_frame = torch.stack([sim.get_sensor(f"torso_{axis}axis") for axis in ("x", "y", "z")], dim=-1)
        head = data.xpos[:, mjm.body("head").id, 2]
        torso_relative = data.xpos[:, self.limbs] - data.xpos[:, mjm.body("torso").id, None, :]
        limbs = torso_relative @ torso_frame
        start = int(mjm.sensor_adr[mjm.sensor("linear_torso").id])
        links = data.sensordata[:, start : start + 6 * len(_BODIES)].reshape(env.num_envs, -1, 2, 3)
        linear = links[:, :, 0]
        angular = links[:, :, 1]
        center = sim.get_sensor("torso_subtreelinvel")
        q, qd = data.qpos[:, self.q_adr], data.qvel[:, self.qd_adr]
        if stand:
            ego_vel = torch.cat([linear, angular, center[:, None]], dim=1) @ torso_frame
            return mdp.pack_observation(env.num_envs, q, qd, head, ego_vel, limbs)
        return mdp.pack_observation(
            env.num_envs, q, qd, linear[:, 0], angular[:, 0], head, center, limbs, linear, angular,
            data.qfrc_applied[:, self.qd_adr], data.qpos[:, 3:7],
        )  # fmt: skip


def score(env: Env, task: str) -> torch.Tensor:
    """Reward stable standing, forward walking, or forward running with modest commands."""
    sim = env.sim
    data = sim.data.torch
    velocity = sim.get_sensor("torso_subtreelinvel")
    effort = env.action.square()
    if task == "run":
        return (0.5 + 0.125 * velocity[:, 0] - 0.01 * effort.sum(1)).float()
    head = data.xpos[:, sim.mjm.body("head").id, 2]
    standing = mdp.gaussian((1.4 - head).clamp_min(0), 0.35)
    upright = ((sim.get_sensor("torso_zaxis")[:, 2] + 1) / 1.9).clamp(0, 1)
    restraint = 1 - 0.2 * effort.clamp_max(1).mean(1)
    if task == "stand":
        return (restraint * standing * upright * mdp.gaussian(velocity[:, :2], 2).mean(1)).float()
    return ((1 + restraint * standing * upright * velocity[:, 0].clamp(0, 1)) / 2).float()


def fell(env: Env) -> torch.Tensor:
    """End the episode when the torso leaves the acceptable height range."""
    z = env.sim.data.torch.xpos[:, env.sim.mjm.body("torso").id, 2]
    return (z < 0.7) | (z > 2)


STAND = EnvConfig(
    num_envs=4096,
    dt=0.025,
    scene=build_scene,
    devices={"drives": _drives},
    actions=Action(joint_targets, device="drives"),
    observations={
        "policy": [Observation(Joints.observations, pure=True, stand=True)],
        "critic": [Observation(Joints.observations, pure=True, stand=True)],
    },
    rewards={"task": Reward(score, weight=40, task="stand")},
    terminations={"timeout": Termination.after_steps(1000), "fall": Termination(fell)},
    components={
        "joints": Joints,
        "joint_state": Use(mdp.SampleJointState, positions=_stand_positions, randomize=_velocities),
    },
    resets={"joint_state": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
)
WALK = replace(
    STAND,
    observations={
        "policy": [Observation(Joints.observations, pure=True)],
        "critic": [Observation(Joints.observations, pure=True)],
    },
    rewards={"task": Reward(score, weight=40, task="walk")},
    components={
        "joints": Joints,
        "joint_state": Use(mdp.SampleJointState, positions=_positions, randomize=_velocities),
    },
)
RUN = replace(WALK, rewards={"task": Reward(score, weight=40, task="run")})
STAND_RGB = replace(  # the policy sees the tracking camera
    STAND,
    scene=Build(build_scene, pixels=True),
    cameras={"camera": RenderConfig("policy")},
    observations={
        "policy": [Observation(mdp.rgb)],
        "critic": [Observation(Joints.observations, pure=True, stand=True)],
    },
)
WALK_RGB = replace(
    WALK,
    scene=Build(build_scene, pixels=True),
    cameras=STAND_RGB.cameras,
    observations={"policy": [Observation(mdp.rgb)], "critic": [Observation(Joints.observations, pure=True)]},
)
RUN_RGB = replace(WALK_RGB, rewards=RUN.rewards)
