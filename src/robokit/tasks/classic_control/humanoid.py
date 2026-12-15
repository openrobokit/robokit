"""Humanoid standing, walking, and running."""

from dataclasses import replace
from typing import Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


def build_spec() -> MjSpec:
    """Construct the humanoid scene."""
    spec = mjcf_scene.procedural_spec("humanoid", 0.005, center=(0, 0, 1), extent=2)
    defaults = mjcf_scene.main_defaults(spec)
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    body_defaults = spec.add_default("body", defaults)
    body_defaults.geom.type = mjtGeom.mjGEOM_CAPSULE
    body_defaults.geom.condim = 1
    body_defaults.geom.friction[:1] = 0.7
    body_defaults.geom.solimp[:3] = (0.9, 0.99, 0.003)
    body_defaults.geom.solref[:2] = (0.015, 1)
    body_defaults.geom.material = "self"
    body_defaults.joint.type = mjtJoint.mjJNT_HINGE
    mjcf_scene.joint_dynamics(body_defaults, damping=0.2, stiffness=1)
    body_defaults.joint.armature = 0.01
    body_defaults.joint.limited = mjtLimited.mjLIMITED_TRUE
    body_defaults.joint.solimp_limit[:3] = (0, 0.99, 0.01)
    big_joint_defaults = spec.add_default("big_joint", body_defaults)
    mjcf_scene.joint_dynamics(big_joint_defaults, damping=5, stiffness=10)
    big_stiff_joint_defaults = spec.add_default("big_stiff_joint", big_joint_defaults)
    mjcf_scene.joint_dynamics(big_stiff_joint_defaults, stiffness=20)
    body_defaults.site.size[:1] = 0.04
    body_defaults.site.group = 3
    force_torque_defaults = spec.add_default("force-torque", body_defaults)
    force_torque_defaults.site.type = mjtGeom.mjGEOM_BOX
    force_torque_defaults.site.size[:3] = (0.01, 0.01, 0.02)
    force_torque_defaults.site.rgba[:4] = (1, 0, 0, 1)
    touch_defaults = spec.add_default("touch", body_defaults)
    touch_defaults.site.type = mjtGeom.mjGEOM_CAPSULE
    touch_defaults.site.rgba[:4] = (0, 0, 1, 0.3)
    world = spec.worldbody
    world.add_geom(name="floor", type=mjtGeom.mjGEOM_PLANE, conaffinity=1, size=(100, 100, 0.2), material="grid")
    torso = world.add_body(name="torso", pos=(0, 0, 1.5), childclass="body")
    torso.add_light(default=body_defaults, name="top", pos=(0, 0, 2), mode=mjtCamLight.mjCAMLIGHT_TRACKCOM)
    torso.add_camera(
        default=body_defaults,
        name="back",
        pos=(-3, 0, 1),
        xyaxes=(0, -1, 0, 1, 0, 2),
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    torso.add_camera(
        default=body_defaults,
        name="side",
        pos=(0, -3, 1),
        xyaxes=(1, 0, 0, 0, 1, 2),
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    torso.add_freejoint(name="root")
    torso.add_site(default=force_torque_defaults, name="root")
    torso.add_geom(default=body_defaults, name="torso", fromto=(0, -0.07, 0, 0, 0.07, 0), size=(0.07, 0, 0))
    torso.add_geom(
        default=body_defaults, name="upper_waist", fromto=(-0.01, -0.06, -0.12, -0.01, 0.06, -0.12), size=(0.06, 0, 0)
    )
    torso.add_site(
        default=touch_defaults, name="torso", type=mjtGeom.mjGEOM_BOX, pos=(0, 0, -0.05), size=(0.075, 0.14, 0.13)
    )
    head = torso.add_body(name="head", pos=(0, 0, 0.19))
    head.add_geom(default=body_defaults, name="head", type=mjtGeom.mjGEOM_SPHERE, size=(0.09, 0, 0))
    head.add_site(default=touch_defaults, name="head", type=mjtGeom.mjGEOM_SPHERE).size[:1] = 0.091
    head.add_camera(default=body_defaults, name="egocentric", pos=(0.09, 0, 0), xyaxes=(0, -1, 0, 0.1, 0, 1), fovy=80)
    lower_waist = torso.add_body(name="lower_waist", pos=(-0.01, 0, -0.26), quat=(1, 0, -0.002, 0))
    lower_waist.add_geom(default=body_defaults, name="lower_waist", fromto=(0, -0.06, 0, 0, 0.06, 0), size=(0.06, 0, 0))
    lower_waist.add_site(default=touch_defaults, name="lower_waist", zaxis=(0, 1, 0)).size[:2] = (0.061, 0.06)
    lower_waist.add_joint(
        default=big_stiff_joint_defaults, name="abdomen_z", pos=(0, 0, 0.065), axis=(0, 0, 1), range=(-45, 45)
    )
    lower_waist.add_joint(
        default=big_joint_defaults, name="abdomen_y", pos=(0, 0, 0.065), axis=(0, 1, 0), range=(-75, 30)
    )
    pelvis = lower_waist.add_body(name="pelvis", pos=(0, 0, -0.165), quat=(1, 0, -0.002, 0))
    pelvis.add_joint(default=big_joint_defaults, name="abdomen_x", pos=(0, 0, 0.1), axis=(1, 0, 0), range=(-35, 35))
    pelvis.add_geom(default=body_defaults, name="butt", fromto=(-0.02, -0.07, 0, -0.02, 0.07, 0), size=(0.09, 0, 0))
    pelvis.add_site(default=touch_defaults, name="butt", pos=(-0.02, 0, 0), zaxis=(0, 1, 0)).size[:2] = (0.091, 0.07)
    right_thigh = pelvis.add_body(name="right_thigh", pos=(0, -0.1, -0.04))
    right_thigh.add_site(default=force_torque_defaults, name="right_hip")
    right_thigh.add_joint(default=big_joint_defaults, name="right_hip_x", axis=(1, 0, 0), range=(-25, 5))
    right_thigh.add_joint(default=big_joint_defaults, name="right_hip_z", axis=(0, 0, 1), range=(-60, 35))
    right_thigh.add_joint(default=big_stiff_joint_defaults, name="right_hip_y", axis=(0, 1, 0), range=(-110, 20))
    right_thigh.add_geom(default=body_defaults, name="right_thigh", fromto=(0, 0, 0, 0, 0.01, -0.34), size=(0.06, 0, 0))
    right_thigh.add_site(default=touch_defaults, name="right_thigh", pos=(0, 0.005, -0.17), zaxis=(0, -1, 34)).size[
        :2
    ] = (0.061, 0.17)
    right_shin = right_thigh.add_body(name="right_shin", pos=(0, 0.01, -0.403))
    right_shin.add_site(default=force_torque_defaults, name="right_knee", pos=(0, 0, 0.02))
    right_shin.add_joint(default=body_defaults, name="right_knee", pos=(0, 0, 0.02), axis=(0, -1, 0), range=(-160, 2))
    right_shin.add_geom(default=body_defaults, name="right_shin", fromto=(0, 0, 0, 0, 0, -0.3), size=(0.049, 0, 0))
    right_shin.add_site(default=touch_defaults, name="right_shin", pos=(0, 0, -0.15)).size[:2] = (0.05, 0.15)
    right_foot = right_shin.add_body(name="right_foot", pos=(0, 0, -0.39))
    right_foot.add_site(default=force_torque_defaults, name="right_ankle")
    right_foot.add_joint(
        default=body_defaults, name="right_ankle_y", pos=(0, 0, 0.08), axis=(0, 1, 0), range=(-50, 50), stiffness=6
    )
    right_foot.add_joint(
        default=body_defaults, name="right_ankle_x", pos=(0, 0, 0.04), axis=(1, 0, 0.5), range=(-50, 50), stiffness=3
    )
    right_foot.add_geom(
        default=body_defaults, name="right_right_foot", fromto=(-0.07, -0.02, 0, 0.14, -0.04, 0), size=(0.027, 0, 0)
    )
    right_foot.add_geom(
        default=body_defaults, name="left_right_foot", fromto=(-0.07, 0, 0, 0.14, 0.02, 0), size=(0.027, 0, 0)
    )
    right_foot.add_site(default=touch_defaults, name="right_right_foot", pos=(0.035, -0.03, 0), zaxis=(21, -2, 0)).size[
        :2
    ] = (0.03, 0.11)
    right_foot.add_site(default=touch_defaults, name="left_right_foot", pos=(0.035, 0.01, 0), zaxis=(21, 2, 0)).size[
        :2
    ] = (0.03, 0.11)
    left_thigh = pelvis.add_body(name="left_thigh", pos=(0, 0.1, -0.04))
    left_thigh.add_site(default=force_torque_defaults, name="left_hip")
    left_thigh.add_joint(default=big_joint_defaults, name="left_hip_x", axis=(-1, 0, 0), range=(-25, 5))
    left_thigh.add_joint(default=big_joint_defaults, name="left_hip_z", axis=(0, 0, -1), range=(-60, 35))
    left_thigh.add_joint(default=big_stiff_joint_defaults, name="left_hip_y", axis=(0, 1, 0), range=(-120, 20))
    left_thigh.add_geom(default=body_defaults, name="left_thigh", fromto=(0, 0, 0, 0, -0.01, -0.34), size=(0.06, 0, 0))
    left_thigh.add_site(default=touch_defaults, name="left_thigh", pos=(0, -0.005, -0.17), zaxis=(0, 1, 34)).size[
        :2
    ] = (0.061, 0.17)
    left_shin = left_thigh.add_body(name="left_shin", pos=(0, -0.01, -0.403))
    left_shin.add_site(default=force_torque_defaults, name="left_knee", pos=(0, 0, 0.02))
    left_shin.add_joint(default=body_defaults, name="left_knee", pos=(0, 0, 0.02), axis=(0, -1, 0), range=(-160, 2))
    left_shin.add_geom(default=body_defaults, name="left_shin", fromto=(0, 0, 0, 0, 0, -0.3), size=(0.049, 0, 0))
    left_shin.add_site(default=touch_defaults, name="left_shin", pos=(0, 0, -0.15)).size[:2] = (0.05, 0.15)
    left_foot = left_shin.add_body(name="left_foot", pos=(0, 0, -0.39))
    left_foot.add_site(default=force_torque_defaults, name="left_ankle")
    left_foot.add_joint(
        default=body_defaults, name="left_ankle_y", pos=(0, 0, 0.08), axis=(0, 1, 0), range=(-50, 50), stiffness=6
    )
    left_foot.add_joint(
        default=body_defaults, name="left_ankle_x", pos=(0, 0, 0.04), axis=(1, 0, 0.5), range=(-50, 50), stiffness=3
    )
    left_foot.add_geom(
        default=body_defaults, name="left_left_foot", fromto=(-0.07, 0.02, 0, 0.14, 0.04, 0), size=(0.027, 0, 0)
    )
    left_foot.add_geom(
        default=body_defaults, name="right_left_foot", fromto=(-0.07, 0, 0, 0.14, -0.02, 0), size=(0.027, 0, 0)
    )
    left_foot.add_site(default=touch_defaults, name="right_left_foot", pos=(0.035, -0.01, 0), zaxis=(21, -2, 0)).size[
        :2
    ] = (0.03, 0.11)
    left_foot.add_site(default=touch_defaults, name="left_left_foot", pos=(0.035, 0.03, 0), zaxis=(21, 2, 0)).size[
        :2
    ] = (0.03, 0.11)
    right_upper_arm = torso.add_body(name="right_upper_arm", pos=(0, -0.17, 0.06))
    right_upper_arm.add_joint(default=body_defaults, name="right_shoulder1", axis=(2, 1, 1), range=(-85, 60))
    right_upper_arm.add_joint(default=body_defaults, name="right_shoulder2", axis=(0, -1, 1), range=(-85, 60))
    right_upper_arm.add_geom(
        default=body_defaults, name="right_upper_arm", fromto=(0, 0, 0, 0.16, -0.16, -0.16), size=(0.04, 0.16, 0)
    )
    right_upper_arm.add_site(
        default=touch_defaults, name="right_upper_arm", pos=(0.08, -0.08, -0.08), zaxis=(1, -1, -1)
    ).size[:2] = (0.041, 0.14)
    right_lower_arm = right_upper_arm.add_body(name="right_lower_arm", pos=(0.18, -0.18, -0.18))
    right_lower_arm.add_joint(default=body_defaults, name="right_elbow", axis=(0, -1, 1), range=(-90, 50), stiffness=0)
    right_lower_arm.add_geom(
        default=body_defaults, name="right_lower_arm", fromto=(0.01, 0.01, 0.01, 0.17, 0.17, 0.17), size=(0.031, 0, 0)
    )
    right_lower_arm.add_site(
        default=touch_defaults, name="right_lower_arm", pos=(0.09, 0.09, 0.09), zaxis=(1, 1, 1)
    ).size[:2] = (0.032, 0.14)
    right_hand = right_lower_arm.add_body(name="right_hand", pos=(0.18, 0.18, 0.18))
    right_hand.add_geom(default=body_defaults, name="right_hand", type=mjtGeom.mjGEOM_SPHERE, size=(0.04, 0, 0))
    right_hand.add_site(default=touch_defaults, name="right_hand", type=mjtGeom.mjGEOM_SPHERE).size[:1] = 0.041
    left_upper_arm = torso.add_body(name="left_upper_arm", pos=(0, 0.17, 0.06))
    left_upper_arm.add_joint(default=body_defaults, name="left_shoulder1", axis=(2, -1, 1), range=(-60, 85))
    left_upper_arm.add_joint(default=body_defaults, name="left_shoulder2", axis=(0, 1, 1), range=(-60, 85))
    left_upper_arm.add_geom(
        default=body_defaults, name="left_upper_arm", fromto=(0, 0, 0, 0.16, 0.16, -0.16), size=(0.04, 0.16, 0)
    )
    left_upper_arm.add_site(
        default=touch_defaults, name="left_upper_arm", pos=(0.08, 0.08, -0.08), zaxis=(1, 1, -1)
    ).size[:2] = (0.041, 0.14)
    left_lower_arm = left_upper_arm.add_body(name="left_lower_arm", pos=(0.18, 0.18, -0.18))
    left_lower_arm.add_joint(default=body_defaults, name="left_elbow", axis=(0, -1, -1), range=(-90, 50), stiffness=0)
    left_lower_arm.add_geom(
        default=body_defaults, name="left_lower_arm", fromto=(0.01, -0.01, 0.01, 0.17, -0.17, 0.17), size=(0.031, 0, 0)
    )
    left_lower_arm.add_site(
        default=touch_defaults, name="left_lower_arm", pos=(0.09, -0.09, 0.09), zaxis=(1, -1, 1)
    ).size[:2] = (0.032, 0.14)
    left_hand = left_lower_arm.add_body(name="left_hand", pos=(0.18, -0.18, 0.18))
    left_hand.add_geom(default=body_defaults, name="left_hand", type=mjtGeom.mjGEOM_SPHERE, size=(0.04, 0, 0))
    left_hand.add_site(default=touch_defaults, name="left_hand", type=mjtGeom.mjGEOM_SPHERE).size[:1] = 0.041
    mjcf_scene.motor(spec, "abdomen_y", "abdomen_y", gear=40)
    mjcf_scene.motor(spec, "abdomen_z", "abdomen_z", gear=40)
    mjcf_scene.motor(spec, "abdomen_x", "abdomen_x", gear=40)
    mjcf_scene.motor(spec, "right_hip_x", "right_hip_x", gear=40)
    mjcf_scene.motor(spec, "right_hip_z", "right_hip_z", gear=40)
    mjcf_scene.motor(spec, "right_hip_y", "right_hip_y", gear=120)
    mjcf_scene.motor(spec, "right_knee", "right_knee", gear=80)
    mjcf_scene.motor(spec, "right_ankle_x", "right_ankle_x", gear=20)
    mjcf_scene.motor(spec, "right_ankle_y", "right_ankle_y", gear=20)
    mjcf_scene.motor(spec, "left_hip_x", "left_hip_x", gear=40)
    mjcf_scene.motor(spec, "left_hip_z", "left_hip_z", gear=40)
    mjcf_scene.motor(spec, "left_hip_y", "left_hip_y", gear=120)
    mjcf_scene.motor(spec, "left_knee", "left_knee", gear=80)
    mjcf_scene.motor(spec, "left_ankle_x", "left_ankle_x", gear=20)
    mjcf_scene.motor(spec, "left_ankle_y", "left_ankle_y", gear=20)
    mjcf_scene.motor(spec, "right_shoulder1", "right_shoulder1", gear=20)
    mjcf_scene.motor(spec, "right_shoulder2", "right_shoulder2", gear=20)
    mjcf_scene.motor(spec, "right_elbow", "right_elbow", gear=40)
    mjcf_scene.motor(spec, "left_shoulder1", "left_shoulder1", gear=20)
    mjcf_scene.motor(spec, "left_shoulder2", "left_shoulder2", gear=20)
    mjcf_scene.motor(spec, "left_elbow", "left_elbow", gear=40)
    spec.add_sensor(
        name="torso_subtreelinvel", type=mjtSensor.mjSENS_SUBTREELINVEL, objtype=mjtObj.mjOBJ_BODY, objname="torso"
    )
    spec.add_sensor(name="torso_accel", type=mjtSensor.mjSENS_ACCELEROMETER, objtype=mjtObj.mjOBJ_SITE, objname="root")
    spec.add_sensor(name="torso_vel", type=mjtSensor.mjSENS_VELOCIMETER, objtype=mjtObj.mjOBJ_SITE, objname="root")
    spec.add_sensor(name="torso_gyro", type=mjtSensor.mjSENS_GYRO, objtype=mjtObj.mjOBJ_SITE, objname="root")
    spec.add_sensor(
        name="left_ankle_force", type=mjtSensor.mjSENS_FORCE, objtype=mjtObj.mjOBJ_SITE, objname="left_ankle"
    )
    spec.add_sensor(
        name="right_ankle_force", type=mjtSensor.mjSENS_FORCE, objtype=mjtObj.mjOBJ_SITE, objname="right_ankle"
    )
    spec.add_sensor(name="left_knee_force", type=mjtSensor.mjSENS_FORCE, objtype=mjtObj.mjOBJ_SITE, objname="left_knee")
    spec.add_sensor(
        name="right_knee_force", type=mjtSensor.mjSENS_FORCE, objtype=mjtObj.mjOBJ_SITE, objname="right_knee"
    )
    spec.add_sensor(name="left_hip_force", type=mjtSensor.mjSENS_FORCE, objtype=mjtObj.mjOBJ_SITE, objname="left_hip")
    spec.add_sensor(name="right_hip_force", type=mjtSensor.mjSENS_FORCE, objtype=mjtObj.mjOBJ_SITE, objname="right_hip")
    spec.add_sensor(
        name="left_ankle_torque", type=mjtSensor.mjSENS_TORQUE, objtype=mjtObj.mjOBJ_SITE, objname="left_ankle"
    )
    spec.add_sensor(
        name="right_ankle_torque", type=mjtSensor.mjSENS_TORQUE, objtype=mjtObj.mjOBJ_SITE, objname="right_ankle"
    )
    spec.add_sensor(
        name="left_knee_torque", type=mjtSensor.mjSENS_TORQUE, objtype=mjtObj.mjOBJ_SITE, objname="left_knee"
    )
    spec.add_sensor(
        name="right_knee_torque", type=mjtSensor.mjSENS_TORQUE, objtype=mjtObj.mjOBJ_SITE, objname="right_knee"
    )
    spec.add_sensor(name="left_hip_torque", type=mjtSensor.mjSENS_TORQUE, objtype=mjtObj.mjOBJ_SITE, objname="left_hip")
    spec.add_sensor(
        name="right_hip_torque", type=mjtSensor.mjSENS_TORQUE, objtype=mjtObj.mjOBJ_SITE, objname="right_hip"
    )
    spec.add_sensor(name="torso_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="torso")
    spec.add_sensor(name="head_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="head")
    spec.add_sensor(
        name="lower_waist_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="lower_waist"
    )
    spec.add_sensor(name="butt_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="butt")
    spec.add_sensor(
        name="right_thigh_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="right_thigh"
    )
    spec.add_sensor(
        name="right_shin_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="right_shin"
    )
    spec.add_sensor(
        name="right_right_foot_touch",
        type=mjtSensor.mjSENS_TOUCH,
        objtype=mjtObj.mjOBJ_SITE,
        objname="right_right_foot",
    )
    spec.add_sensor(
        name="left_right_foot_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="left_right_foot"
    )
    spec.add_sensor(
        name="left_thigh_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="left_thigh"
    )
    spec.add_sensor(name="left_shin_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="left_shin")
    spec.add_sensor(
        name="right_left_foot_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="right_left_foot"
    )
    spec.add_sensor(
        name="left_left_foot_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="left_left_foot"
    )
    spec.add_sensor(
        name="right_upper_arm_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="right_upper_arm"
    )
    spec.add_sensor(
        name="right_lower_arm_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="right_lower_arm"
    )
    spec.add_sensor(
        name="right_hand_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="right_hand"
    )
    spec.add_sensor(
        name="left_upper_arm_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="left_upper_arm"
    )
    spec.add_sensor(
        name="left_lower_arm_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="left_lower_arm"
    )
    spec.add_sensor(name="left_hand_touch", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="left_hand")
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the humanoid simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh=True)


def observation(env: Env, joints_only: bool = False) -> torch.Tensor:
    """The joint positions and velocities, alone (`joints_only`) or with the head, limbs, torso and COM velocity."""
    sim = env.sim
    data, mjm = sim.data.torch, sim.mjm
    if joints_only:
        return mdp.pack_observation(sim.nworld, data.qpos, data.qvel)
    pos, torso = data.xpos, mjm.body("torso").id
    torso_frame = quaternion_to_matrix(data.xquat)[:, torso]
    limbs = [mjm.body(name).id for name in ("left_hand", "left_foot", "right_hand", "right_foot")]
    extremities = (torch.stack([pos[:, i] for i in limbs], 1) - pos[:, torso : torso + 1]) @ torso_frame
    com_velocity = sim.get_sensor("torso_subtreelinvel")
    fields = (data.qpos[:, 7:], pos[:, mjm.body("head").id, 2], extremities, torso_frame[:, 2], com_velocity, data.qvel)
    return mdp.pack_observation(sim.nworld, *fields)


def reward(env: Env, speed: Optional[float] = None) -> torch.Tensor:
    """A tall head, an upright torso and small controls, times standing still or moving at `speed`."""
    sim = env.sim
    data = sim.data.torch
    torso_frame = quaternion_to_matrix(data.xquat)[:, sim.mjm.body("torso").id]
    com_velocity = sim.get_sensor("torso_subtreelinvel")
    standing = mdp.gaussian((1.4 - data.xpos[:, sim.mjm.body("head").id, 2]).clamp_min(0), 1.4 / 4)
    upright = ((torso_frame[:, 2, 2] + 1) / 1.9).clamp(0, 1)
    control = (4 + (1 - data.ctrl.square()).clamp_min(0).mean(dim=1)) / 5
    if speed is None:
        move = mdp.gaussian(com_velocity[:, :2], 2).mean(dim=1)
    else:
        move = (1 + 5 * (com_velocity[:, :2].norm(dim=-1) / speed).clamp(0, 1)) / 6
    return (standing * upright * control * move).float()


STAND = EnvConfig(
    num_envs=4096,
    dt=0.025,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, reject_contacts=True)},
    rewards={"task": Reward(reward, weight=1 / 0.025)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
WALK = replace(STAND, rewards={"task": Reward(reward, weight=1 / 0.025, speed=1)})
RUN = replace(STAND, rewards={"task": Reward(reward, weight=1 / 0.025, speed=10)})
RUN_PURE_STATE = replace(
    RUN,
    observations={
        "policy": [Observation(observation, pure=True, joints_only=True)],
        "critic": [Observation(observation, pure=True, joints_only=True)],
    },
)
