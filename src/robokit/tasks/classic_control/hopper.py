"""Hopper standing and hopping."""

from dataclasses import replace
from typing import Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import MotorDriver, mjcf_scene


def build_spec() -> MjSpec:
    """Construct the hopper scene."""
    spec = mjcf_scene.procedural_spec("planar hopper", 0.005, center=(0, 0, 0.5), extent=2)
    defaults = mjcf_scene.main_defaults(spec)
    hopper_defaults = spec.add_default("hopper", defaults)
    hopper_defaults.joint.type = mjtJoint.mjJNT_HINGE
    hopper_defaults.joint.axis[:3] = (0, 1, 0)
    hopper_defaults.joint.limited = mjtLimited.mjLIMITED_TRUE
    mjcf_scene.joint_dynamics(hopper_defaults, damping=0.05)
    hopper_defaults.joint.armature = 0.2
    hopper_defaults.geom.type = mjtGeom.mjGEOM_CAPSULE
    hopper_defaults.geom.material = "self"
    hopper_defaults.site.type = mjtGeom.mjGEOM_SPHERE
    hopper_defaults.site.size[:1] = 0.05
    hopper_defaults.site.group = 3
    free_defaults = spec.add_default("free", defaults)
    free_defaults.joint.limited = mjtLimited.mjLIMITED_FALSE
    mjcf_scene.joint_dynamics(free_defaults, damping=0)
    free_defaults.joint.armature = 0
    mjcf_scene.joint_dynamics(free_defaults, stiffness=0)
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    world = spec.worldbody
    world.add_camera(name="cam0", pos=(0, -2.8, 0.8), euler=(90, 0, 0), mode=mjtCamLight.mjCAMLIGHT_TRACKCOM)
    world.add_camera(
        name="back", pos=(-2, -0.2, 1.2), xyaxes=(0.2, -1, 0, 0.5, 0, 2), mode=mjtCamLight.mjCAMLIGHT_TRACKCOM
    )
    world.add_geom(
        name="floor", type=mjtGeom.mjGEOM_PLANE, conaffinity=1, pos=(48, 0, 0), size=(50, 1, 0.2), material="grid"
    )
    torso = world.add_body(name="torso", pos=(0, 0, 1), childclass="hopper")
    torso.add_light(default=hopper_defaults, name="top", pos=(0, 0, 2), mode=mjtCamLight.mjCAMLIGHT_TRACKCOM)
    torso.add_joint(default=free_defaults, name="rootx", type=mjtJoint.mjJNT_SLIDE, axis=(1, 0, 0))
    torso.add_joint(default=free_defaults, name="rootz", type=mjtJoint.mjJNT_SLIDE, axis=(0, 0, 1))
    torso.add_joint(default=free_defaults, name="rooty", type=mjtJoint.mjJNT_HINGE, axis=(0, 1, 0))
    torso.add_geom(default=hopper_defaults, name="torso", fromto=(0, 0, -0.05, 0, 0, 0.2), size=(0.0653, 0, 0))
    torso.add_geom(default=hopper_defaults, name="nose", fromto=(0.08, 0, 0.13, 0.15, 0, 0.14), size=(0.03, 0, 0))
    pelvis = torso.add_body(name="pelvis", pos=(0, 0, -0.05))
    pelvis.add_joint(default=hopper_defaults, name="waist", range=(-30, 30))
    pelvis.add_geom(default=hopper_defaults, name="pelvis", fromto=(0, 0, 0, 0, 0, -0.15), size=(0.065, 0, 0))
    thigh = pelvis.add_body(name="thigh", pos=(0, 0, -0.2))
    thigh.add_joint(default=hopper_defaults, name="hip", range=(-170, 10))
    thigh.add_geom(default=hopper_defaults, name="thigh", fromto=(0, 0, 0, 0, 0, -0.33), size=(0.04, 0, 0))
    calf = thigh.add_body(name="calf", pos=(0, 0, -0.33))
    calf.add_joint(default=hopper_defaults, name="knee", range=(5, 150))
    calf.add_geom(default=hopper_defaults, name="calf", fromto=(0, 0, 0, 0, 0, -0.32), size=(0.03, 0, 0))
    foot = calf.add_body(name="foot", pos=(0, 0, -0.32))
    foot.add_joint(default=hopper_defaults, name="ankle", range=(-45, 45))
    foot.add_geom(default=hopper_defaults, name="foot", fromto=(-0.08, 0, 0, 0.17, 0, 0), size=(0.04, 0, 0))
    foot.add_site(default=hopper_defaults, name="touch_toe", pos=(0.17, 0, 0))
    foot.add_site(default=hopper_defaults, name="touch_heel", pos=(-0.08, 0, 0))
    mjcf_scene.motor(spec, "waist", "waist", gear=30)
    mjcf_scene.motor(spec, "hip", "hip", gear=40)
    mjcf_scene.motor(spec, "knee", "knee", gear=30)
    mjcf_scene.motor(spec, "ankle", "ankle", gear=10)
    spec.add_sensor(
        name="torso_subtreelinvel", type=mjtSensor.mjSENS_SUBTREELINVEL, objtype=mjtObj.mjOBJ_BODY, objname="torso"
    )
    spec.add_sensor(name="touch_toe", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="touch_toe")
    spec.add_sensor(name="touch_heel", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="touch_heel")
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the hopper simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh=True)


def observation(env: Env) -> torch.Tensor:
    """The joint positions but the root's x, the joint velocities and the foot's log touch sensors."""
    sim = env.sim
    data = sim.data.torch
    toe, heel = sim.get_sensor("touch_toe").log1p(), sim.get_sensor("touch_heel").log1p()
    return mdp.pack_observation(sim.nworld, data.qpos[:, 1:], data.qvel, toe, heel)


def reward(env: Env, hop: bool = False) -> torch.Tensor:
    """Standing tall times small controls, or times forward speed (`hop`)."""
    sim = env.sim
    data = sim.data.torch
    height = data.xipos[:, sim.mjm.body("torso").id, 2] - data.xipos[:, sim.mjm.body("foot").id, 2]
    standing = ((height >= 0.6) & (height <= 2)).to(data.qpos.dtype)
    if hop:
        return (standing * (sim.get_sensor("torso_subtreelinvel")[:, 0] / 2).clamp(0, 1)).float()
    return (standing * ((4 + (1 - data.ctrl.square()).clamp_min(0).mean(dim=1)) / 5)).float()


STAND = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": mdp.SampleJointState},
    rewards={"task": Reward(reward, weight=1 / 0.02)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
HOP = replace(STAND, rewards={"task": Reward(reward, weight=1 / 0.02, hop=True)})
