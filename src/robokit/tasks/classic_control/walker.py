"""Walker standing, walking, and running."""

from dataclasses import replace
from typing import Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import MotorDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


def build_spec() -> MjSpec:
    """Construct the walker scene."""
    spec = mjcf_scene.procedural_spec("planar walker", 0.0025, center=(0, 0, 1), extent=2)
    defaults = mjcf_scene.main_defaults(spec)
    mjcf_scene.joint_dynamics(defaults, damping=0.1)
    defaults.joint.armature = 0.01
    defaults.joint.limited = mjtLimited.mjLIMITED_TRUE
    defaults.joint.solimp_limit[:3] = (0, 0.99, 0.01)
    defaults.geom.contype = 1
    defaults.geom.conaffinity = 0
    defaults.geom.friction[:3] = (0.7, 0.1, 0.1)
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    defaults.site.size[:1] = 0.01
    walker_defaults = spec.add_default("walker", defaults)
    walker_defaults.geom.material = "self"
    walker_defaults.geom.type = mjtGeom.mjGEOM_CAPSULE
    walker_defaults.joint.axis[:3] = (0, -1, 0)
    world = spec.worldbody
    world.add_geom(
        name="floor",
        type=mjtGeom.mjGEOM_PLANE,
        conaffinity=1,
        pos=(248, 0, 0),
        size=(250, 0.8, 0.2),
        material="grid",
        zaxis=(0, 0, 1),
    )
    torso = world.add_body(name="torso", pos=(0, 0, 1.3), childclass="walker")
    torso.add_light(default=walker_defaults, name="light", pos=(0, 0, 2), mode=mjtCamLight.mjCAMLIGHT_TRACKCOM)
    torso.add_camera(
        default=walker_defaults, name="side", pos=(0, -2, 0.7), euler=(60, 0, 0), mode=mjtCamLight.mjCAMLIGHT_TRACKCOM
    )
    torso.add_camera(
        default=walker_defaults,
        name="back",
        pos=(-2, 0, 0.5),
        xyaxes=(0, -1, 0, 1, 0, 3),
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    torso.add_joint(
        default=walker_defaults,
        name="rootz",
        axis=(0, 0, 1),
        type=mjtJoint.mjJNT_SLIDE,
        limited=mjtLimited.mjLIMITED_FALSE,
        armature=0,
        damping=0,
    )
    torso.add_joint(
        default=walker_defaults,
        name="rootx",
        axis=(1, 0, 0),
        type=mjtJoint.mjJNT_SLIDE,
        limited=mjtLimited.mjLIMITED_FALSE,
        armature=0,
        damping=0,
    )
    torso.add_joint(
        default=walker_defaults,
        name="rooty",
        axis=(0, 1, 0),
        type=mjtJoint.mjJNT_HINGE,
        limited=mjtLimited.mjLIMITED_FALSE,
        armature=0,
        damping=0,
    )
    torso.add_geom(default=walker_defaults, name="torso", size=(0.07, 0.3, 0))
    right_thigh = torso.add_body(name="right_thigh", pos=(0, -0.05, -0.3))
    right_thigh.add_joint(default=walker_defaults, name="right_hip", range=(-20, 100))
    right_thigh.add_geom(default=walker_defaults, name="right_thigh", pos=(0, 0, -0.225), size=(0.05, 0.225, 0))
    right_leg = right_thigh.add_body(name="right_leg", pos=(0, 0, -0.7))
    right_leg.add_joint(default=walker_defaults, name="right_knee", pos=(0, 0, 0.25), range=(-150, 0))
    right_leg.add_geom(default=walker_defaults, name="right_leg", size=(0.04, 0.25, 0))
    right_foot = right_leg.add_body(name="right_foot", pos=(0.06, 0, -0.25))
    right_foot.add_joint(default=walker_defaults, name="right_ankle", pos=(-0.06, 0, 0), range=(-45, 45))
    right_foot.add_geom(default=walker_defaults, name="right_foot", zaxis=(1, 0, 0), size=(0.05, 0.1, 0))
    left_thigh = torso.add_body(name="left_thigh", pos=(0, 0.05, -0.3))
    left_thigh.add_joint(default=walker_defaults, name="left_hip", range=(-20, 100))
    left_thigh.add_geom(default=walker_defaults, name="left_thigh", pos=(0, 0, -0.225), size=(0.05, 0.225, 0))
    left_leg = left_thigh.add_body(name="left_leg", pos=(0, 0, -0.7))
    left_leg.add_joint(default=walker_defaults, name="left_knee", pos=(0, 0, 0.25), range=(-150, 0))
    left_leg.add_geom(default=walker_defaults, name="left_leg", size=(0.04, 0.25, 0))
    left_foot = left_leg.add_body(name="left_foot", pos=(0.06, 0, -0.25))
    left_foot.add_joint(default=walker_defaults, name="left_ankle", pos=(-0.06, 0, 0), range=(-45, 45))
    left_foot.add_geom(default=walker_defaults, name="left_foot", zaxis=(1, 0, 0), size=(0.05, 0.1, 0))
    mjcf_scene.motor(spec, "right_hip", "right_hip", gear=100)
    mjcf_scene.motor(spec, "right_knee", "right_knee", gear=50)
    mjcf_scene.motor(spec, "right_ankle", "right_ankle", gear=20)
    mjcf_scene.motor(spec, "left_hip", "left_hip", gear=100)
    mjcf_scene.motor(spec, "left_knee", "left_knee", gear=50)
    mjcf_scene.motor(spec, "left_ankle", "left_ankle", gear=20)
    spec.add_sensor(
        name="torso_subtreelinvel", type=mjtSensor.mjSENS_SUBTREELINVEL, objtype=mjtObj.mjOBJ_BODY, objname="torso"
    )
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the walker simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh=True)


def observation(env: Env) -> torch.Tensor:
    """The bodies' orientations, the torso's height and the joint velocities."""
    data = env.sim.data.torch
    mat = quaternion_to_matrix(data.xquat)
    height = data.xpos[:, env.sim.mjm.body("torso").id, 2]
    return mdp.pack_observation(env.sim.nworld, mat[:, 1:, 0, ::2], height, data.qvel)  # their x axes' x and z


def reward(env: Env, speed: float = 0) -> torch.Tensor:
    """Standing tall and upright, times moving forward at `speed` if nonzero."""
    data, torso = env.sim.data.torch, env.sim.mjm.body("torso").id
    standing = mdp.gaussian((1.2 - data.xpos[:, torso, 2]).clamp_min(0), 0.6)
    upright = (1 + quaternion_to_matrix(data.xquat)[:, torso, 2, 2]) / 2
    reward = (3 * standing + upright) / 4
    if speed:
        move = (env.sim.get_sensor("torso_subtreelinvel")[:, 0] / speed).clamp(0, 1)
        reward = reward * (1 + 5 * move) / 6
    return reward.float()


STAND = EnvConfig(
    num_envs=4096,
    dt=0.025,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": mdp.SampleJointState},
    rewards={"task": Reward(reward, weight=1 / 0.025)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
WALK = replace(STAND, rewards={"task": Reward(reward, weight=1 / 0.025, speed=1)})
RUN = replace(STAND, rewards={"task": Reward(reward, weight=1 / 0.025, speed=8)})
