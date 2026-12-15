"""Fixed Shadow and Allegro hands that turn a cube in hand to a succession of orientations."""

from dataclasses import replace
from typing import Sequence, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.env import (
    Action,
    Build,
    Component,
    Env,
    EnvConfig,
    Event,
    Observation,
    Reset,
    Reward,
    Scene,
    Termination,
    Use,
)
from robokit.sim import Entity, MotorDriver, RenderConfig, build_sim, mjcf_scene
from robokit.xform.warp.torch_wrappers import quaternion_invert, quaternion_multiply


def _position_drives(scene: mujoco.MjSpec, order: Sequence[str], tendons: Sequence[str], shadow: bool):
    """Add the position drives and assign joint friction and armature."""
    for body in scene.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    for joint in scene.joints:
        joint.armature, joint.frictionloss = 2e-4, 0.01
    for name in (*order, *tendons):
        is_tendon = name in tendons
        trans = mujoco.mjtTrn.mjTRN_TENDON if is_tendon else mujoco.mjtTrn.mjTRN_JOINT
        limits = (0, np.pi) if is_tendon else scene.joint(name).range
        if name in ("rh_WRJ2", "rh_WRJ1"):
            kp, kv, effort = (10.0, 0.5, 10.0) if name.endswith("2") else (8.0, 0.5, 5.0)
        elif shadow:
            kp, effort = {
                "rh_THJ5": (0.4, 3.0), "rh_THJ4": (1.0, 2.0), "rh_THJ3": (0.5, 1.0),
                "rh_THJ2": (1.5, 1.0), "rh_THJ1": (1.0, 1.0),
            }.get(name, (1.0, 0.9 if is_tendon else 1.0))  # fmt: skip
            kv = 0.1
        else:
            kp, kv, effort = 3.0, 0.1, 0.5
        actuator = scene.add_actuator(
            name=name, target=name, trntype=trans, ctrlrange=limits, forcerange=(-effort, effort)
        )
        actuator.set_to_position(kp=kp, kv=kv)


def build_shadow_hand() -> mujoco.MjSpec:
    """A fixed Shadow palm with its sixteen joint and four tendon drives."""
    from robokit.assets.robots.end_effectors import shadow_hand

    path = shadow_hand.MJ_DESCRIPTION_DIR_RIGHT / "right_hand.xml"
    scene = mujoco.MjSpec.from_file(str(path))
    for mesh in scene.meshes:
        mesh.file = str(path.parent / scene.meshdir / mesh.file)
    scene.meshdir = ""
    palm = scene.body("rh_palm")
    # The palm normal (-y) faces up and its fingers (+z) reach along world -y.
    palm.pos, palm.quat = [0, -0.245, 0.52], [0, 0, 0.70710678, -0.70710678]
    wrist = ("rh_WRJ2", "rh_WRJ1")
    for name, axis, bounds in zip(wrist, ((0, 1, 0), (1, 0, 0)), ((-0.524, 0.175), (-0.698, 0.489))):
        palm.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, range=bounds, pos=(0, 0, -0.04))
    driven = {actuator.target for actuator in scene.actuators} | set(wrist)
    order = tuple(joint.name for joint in scene.joints if joint.name in driven)
    tendons = tuple(tendon.name for tendon in scene.tendons if tendon.name in driven)
    for actuator in list(scene.actuators):
        scene.delete(actuator)
    _position_drives(scene, order, tendons, shadow=True)
    return scene


def actuator_coordinates(model: mujoco.MjModel, joint_ids: Sequence[int]) -> np.ndarray:
    """Map joint positions to the corresponding position targets for joint and fixed-tendon drives."""
    length_from_joint = np.zeros((model.nu, len(joint_ids)), dtype=np.float32)
    for i, (kind, (target, _)) in enumerate(zip(model.actuator_trntype, model.actuator_trnid)):
        if kind == mujoco.mjtTrn.mjTRN_JOINT:
            length_from_joint[i, joint_ids.index(int(target))] = 1.0
        else:
            first = int(model.tendon_adr[target])
            for j in range(first, first + model.tendon_num[target]):
                length_from_joint[i, joint_ids.index(int(model.wrap_objid[j]))] = model.wrap_prm[j]
    return length_from_joint


SHADOW_TIPS = ("ffdistal", "mfdistal", "rfdistal", "lfdistal", "thdistal")
"""The Shadow hand's fingertip bodies, after its prefix `rh_`."""
ALLEGRO_TIPS = ("link_3.0", "link_7.0", "link_11.0", "link_15.0")
"""The Allegro hand's fingertip bodies, after its prefix `hand/`."""


def build_scene(shadow: bool = True, wrenches: bool = False) -> Scene:
    """Build an independently modeled cube and goal around RoboKit's fixed hand asset."""
    if shadow:
        scene = build_shadow_hand()
        prefix = "rh_"
        tips = SHADOW_TIPS
        center, half = (0.0, -0.39, 0.60), 0.025
    else:
        from robokit.assets.robots.end_effectors import allegro_hand

        source = mujoco.MjSpec.from_file(str(allegro_hand.URDF_PATH_RIGHT))
        source.compiler.balanceinertia = True
        scene = mjcf_scene.build_scene_spec(floor=False)
        # The palm normal (+x) faces up and its fingers (+z) reach along world -y.
        frame = scene.worldbody.add_frame(pos=(0, -0.12, 0.5), quat=(0.5, 0.5, -0.5, 0.5))
        frame.attach_body(source.worldbody.first_body(), "hand/", "")
        for finger in ("link_0.0", "link_4.0", "link_8.0", "link_12.0"):  # each overlaps the fixed palm, its parent
            scene.add_exclude(bodyname1="hand/base_link", bodyname2=f"hand/{finger}")
        order = tuple(f"hand/joint_{index}.0" for index in range(16))
        prefix = "hand/"
        tips = ALLEGRO_TIPS
        center, half = (0.0, -0.17, 0.56), 0.030
    scene.option.timestep, scene.option.iterations = 1 / 120, 8
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if not shadow:
        _position_drives(scene, order, (), shadow=False)
    scene.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05))
    scene.worldbody.add_light(pos=(0, -0.45, 1.4), dir=(0, 0.1, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    scene.worldbody.add_camera(name="hand", pos=(0.0, -0.35, 1.0), quat=(0.70710678, 0, 0, -0.70710678), fovy=47.2)
    cube = scene.worldbody.add_body(name="cube", pos=center)
    cube.add_freejoint(name="cube")
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=(half,) * 3, mass=0.08 if shadow else 0.13824,
                  friction=(1.0, 0.01, 0.0001), condim=4, rgba=(0.2, 0.22, 0.26, 1.0))  # fmt: skip
    goal = scene.worldbody.add_body(
        name="goal", pos=(center[0] - 0.12, center[1] - 0.14, center[2] + 0.025), mocap=True
    )
    colors = ((0.87, 0.24, 0.18), (0.92, 0.65, 0.18), (0.25, 0.64, 0.36),
              (0.27, 0.47, 0.85), (0.85, 0.89, 0.95), (0.6, 0.33, 0.74))  # fmt: skip
    for i, color in enumerate(colors):
        axis, sign = i // 2, 1 if i % 2 else -1
        pos = [0.0] * 3
        pos[axis] = sign * half
        size = [half - 0.001] * 3
        size[axis] = 0.0002
        for body in (cube, goal):
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=(*color, 1.0),
                          contype=0, conaffinity=0, mass=0.0)  # fmt: skip
    if wrenches:
        for tip in tips:
            name = prefix + tip
            site = scene.body(name).add_site(name=name + "_wrench", size=(0.001, 0, 0))
            types = (mujoco.mjtSensor.mjSENS_FORCE, mujoco.mjtSensor.mjSENS_TORQUE)
            for field, kind in zip((f"{name}_force", f"{name}_torque"), types, strict=True):
                scene.add_sensor(name=field, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site.name)
    model = scene.compile()
    qpos = model.qpos0.copy()
    hand_joints = model.jnt_qposadr[np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)]
    bounds = model.jnt_range[np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)]
    qpos[hand_joints] = np.clip(qpos[hand_joints], bounds[:, 0], bounds[:, 1])
    if not shadow:
        qpos[model.joint("hand/joint_12.0").qposadr[0]] = 0.28
    ctrl = build_sim(model, "mujoco", 1, cpu_state=True, data={"qpos": qpos}).data.actuator_length.numpy()[0]
    start = {"qpos": qpos, "ctrl": ctrl}  # the actuators hold the start's lengths
    return Scene(
        model, data=start, step_refresh=True, nconmax=96, njmax=600
    )  # entities "rh_" (Shadow) or "hand" (Allegro), and "cube"


def sample_rotation(current: torch.Tensor, uniform: bool = False) -> torch.Tensor:
    """Draw a rotation uniformly or by composing independently sampled horizontal-axis rotations."""
    if uniform:
        return torch.nn.functional.normalize(torch.randn_like(current), dim=1)
    half_x, half_y = ((torch.rand_like(current[:, :2]) - 0.5) * np.pi).unbind(1)
    s_x, c_x, s_y, c_y = half_x.sin(), half_x.cos(), half_y.sin(), half_y.cos()
    return torch.stack((c_x * c_y, s_x * c_y, c_x * s_y, s_x * s_y), 1)


class Reorientation(Component):
    """Sample hand and cube states, then track the current orientation target and whether it was reached."""

    def __init__(self, env: Env, tolerance: float, uniform_rotations: bool = False):
        model, data = env.sim.mjm, env.sim.data.torch
        shadow = any(model.body(i).name == "rh_palm" for i in range(model.nbody))
        prefix, tips = ("rh_", SHADOW_TIPS) if shadow else ("hand/", ALLEGRO_TIPS)
        self.hand = prefix.removesuffix("/")
        """The hand's entity."""
        robot = env.sim.entity(self.hand)
        self.tip_ids = torch.tensor([model.body(prefix + name).id for name in tips], device=robot.device)
        self.tip_roots = torch.tensor(
            [model.body_rootid[model.body(prefix + name).id] for name in tips], device=robot.device
        )
        self.length_from_joint = data.qpos.new_tensor(actuator_coordinates(model, robot.joint_ids))
        """Each drive's target per joint angle."""
        self.ctrl_limits = data.ctrl.new_tensor(model.actuator_ctrlrange)
        center = model.body("cube").pos
        self.in_hand = data.qpos.new_tensor((center[0], center[1], center[2] - 0.04))
        """The cube's held position."""
        wrenches = [f"{prefix}{name}_{field}" for name in tips for field in ("force", "torque")]
        self.tip_wrench = (
            torch.as_tensor([model.sensor(name).adr[0] + i for name in wrenches for i in range(3)], device=robot.device)
            if any(model.sensor(i).name == wrenches[0] for i in range(model.nsensor))
            else None
        )
        """The fingertips' force and torque in `sensordata`, if the scene measures them."""
        self.tolerance, self.uniform_rotations = tolerance, uniform_rotations
        self.reached = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.fallen = torch.zeros_like(self.reached)
        self.value = torch.zeros(env.num_envs, device=env.device)
        self.angle = torch.zeros_like(self.value)

    def initialize(self, env: Env, mask: torch.Tensor):
        """Reset selected worlds near home with new cube and target orientations."""
        mdp.reset_sim(env, mask)
        robot, cube, data = env.sim.entity(self.hand), env.sim.entity("cube"), env.sim.data.torch
        low, high = robot.data.soft_joint_pos_limits.unbind(-1)
        home = robot.data.default_joint_pos
        q = home + 0.2 * (torch.rand_like(robot.data.joint_pos) * (high - low) + low - home)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
        data.ctrl.copy_(torch.where(mask[:, None], q @ self.length_from_joint.T, data.ctrl))
        center = cube.data.default_root_state[:3] + torch.rand_like(data.qpos[:, :3]) * 0.02 - 0.01
        quat = sample_rotation(data.mocap_quat[:, 0], self.uniform_rotations)
        cube.write_root_link_pose_to_sim(torch.cat((center, quat), 1), mask)
        cube.write_root_link_velocity_to_sim(torch.zeros_like(data.qvel[:, :6]), mask)
        goal = data.mocap_quat[:, 0]
        goal.copy_(torch.where(mask[:, None], sample_rotation(goal, self.uniform_rotations), goal))
        self.reached.masked_fill_(mask, False)
        self.fallen.masked_fill_(mask, False)
        self.value.masked_fill_(mask, 0.0)
        self.angle.masked_fill_(mask, 0.0)

    def step(self, env: Env):
        """Score geometric error, action effort, and the bonus when a target is reached."""
        data, cube = env.sim.data.torch, env.sim.entity("cube")
        alignment = (data.xquat[:, cube.root_body] * data.mocap_quat[:, 0]).sum(1).abs().clamp(max=1)
        angle = 2 * alignment.acos()
        distance = (cube.data.root_link_pos_w - self.in_hand).norm(dim=-1)
        self.angle.copy_(angle)
        self.reached.copy_(angle <= self.tolerance)
        self.fallen.copy_((distance >= 0.24) | mdp.diverged(env))
        self.value.copy_(1 / (angle + 0.1) - 10 * distance - 0.0002 * env.action.square().sum(1) + 250 * self.reached)

    def reward(self, env: Env) -> torch.Tensor:
        """The orientation score for the current control."""
        return self.value

    def failed(self, env: Env) -> torch.Tensor:
        """Whether the task ended early."""
        return self.fallen

    def joint_targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Scale normalized commands to the joints' or tendons' position limits."""
        low, high = self.ctrl_limits.unbind(1)
        return torch.lerp(low, high, 0.5 * (action + 1.0))

    def hand_state(self, env: Env, vision: bool = False) -> torch.Tensor:
        """Hand and target state, and either the cube state or a view of it from the camera."""
        data, cube = env.sim.data.torch, env.sim.entity("cube")
        normalized, velocity, tip_pos, tip_quat, tip_velocity = hand_proprioception(
            env, env.sim.entity(self.hand), self.tip_ids, self.tip_roots
        )
        goal = data.mocap_quat[:, 0]
        in_hand = self.in_hand.expand(env.num_envs, -1)
        if vision:
            pixels = mdp.rgb(env).permute(0, 3, 1, 2).float().div(255).sub(0.5)
            return mdp.pack_observation(env.num_envs, normalized, velocity, in_hand, goal,
                                        tip_pos, tip_quat, tip_velocity, env.action, pixels)  # fmt: skip
        q_wxyz_cube = data.xquat[:, cube.root_body]
        q_wxyz_error = quaternion_multiply(q_wxyz_cube, quaternion_invert(goal))
        linear, angular = cube.data.root_link_vel_w.split(3, dim=1)
        return mdp.pack_observation(
            env.num_envs, normalized, velocity, cube.data.root_link_pos_w, q_wxyz_cube,
            linear, 0.2 * angular, in_hand, goal, q_wxyz_error,
            tip_pos, tip_quat, tip_velocity, env.action,
        )  # fmt: skip

    def reduced_hand_state(self, env: Env) -> torch.Tensor:
        """Fingertip locations, cube location, orientation error, and the last action."""
        data, cube = env.sim.data.torch, env.sim.entity("cube")
        error = quaternion_multiply(data.xquat[:, cube.root_body], quaternion_invert(data.mocap_quat[:, 0]))
        return mdp.pack_observation(
            env.num_envs, data.xpos[:, self.tip_ids], cube.data.root_link_pos_w, error, env.action
        )

    def fingertip_wrenches(self, env: Env) -> torch.Tensor:
        """The force and torque at each fingertip's distal joint, in the joint's local frame."""
        wrench = env.sim.data.torch.sensordata[:, self.tip_wrench]
        return torch.where(env.steps[:, None] == 0, 0.0, 10 * wrench)


def advance_goal(env: Env):
    """Choose another orientation after the current success has been scored."""
    goal = env.sim.data.torch.mocap_quat[:, 0]
    target = env.component(Reorientation)
    goal.copy_(torch.where(target.reached[:, None], sample_rotation(goal, target.uniform_rotations), goal))


def hand_proprioception(
    env: Env, robot: Entity, tips: torch.Tensor, tip_roots: torch.Tensor
) -> Tuple[torch.Tensor, ...]:
    """Normalized joint positions and velocities, and the fingertip poses and velocities."""
    hand, data = robot.data, env.sim.data.torch
    low, high = hand.soft_joint_pos_limits.unbind(1)
    normalized = 2 * (hand.joint_pos - low) / (high - low) - 1
    tip_pos, tip_quat, tip_vel = data.xpos[:, tips], data.xquat[:, tips], data.cvel[:, tips]
    tip_ang, tip_com_vel = tip_vel.split(3, dim=-1)
    tip_lin = tip_com_vel + torch.cross(tip_ang, tip_pos - data.subtree_com[:, tip_roots], dim=-1)
    tip_velocity = torch.cat((tip_lin, tip_ang), -1)
    tip_velocity = torch.where(env.steps[:, None, None] == 0, 0.0, tip_velocity)
    return normalized, 0.2 * hand.joint_vel, tip_pos, tip_quat, tip_velocity


SHADOW_REORIENT = EnvConfig(
    num_envs=8192,
    dt=1 / 60,
    scene=build_scene,
    devices={"hand": MotorDriver},
    actions=Action(Reorientation.joint_targets, device="hand", clip=1.0),
    observations={
        "policy": [Observation(Reorientation.hand_state, pure=True)],
        "critic": [Observation(Reorientation.hand_state, pure=True)],
    },
    rewards={"goal_score": Reward(Reorientation.reward, weight=60.0)},
    terminations={"fell": Termination(Reorientation.failed), "timeout": Termination.after_steps(600)},
    components={"goal": Use(Reorientation, tolerance=0.1)},
    resets={"goal": Reset(Reorientation.initialize)},
    events={"advance_goal": Event(advance_goal)},
)

ALLEGRO_REORIENT = replace(
    SHADOW_REORIENT,
    dt=1 / 30,
    scene=Build(build_scene, shadow=False),
    rewards={"goal_score": Reward(Reorientation.reward, weight=30.0)},
    terminations={"fell": Termination(Reorientation.failed), "timeout": Termination.after_steps(300)},
    components={"goal": Use(Reorientation, tolerance=0.2)},
    resets={"goal": Reset(Reorientation.initialize)},
)

SHADOW_REORIENT_RGB = replace(
    SHADOW_REORIENT,
    num_envs=256,
    cameras={"camera": RenderConfig("hand", (120, 120))},
    observations={
        "policy": [Observation(Reorientation.hand_state, pure=True, vision=True)],
        "critic": [Observation(Reorientation.hand_state, pure=True)],
    },
)


SHADOW_REORIENT_ASYMMETRIC = replace(
    SHADOW_REORIENT,
    scene=Build(build_scene, wrenches=True),
    rewards={"goal_score": Reward(Reorientation.reward, weight=1.0)},
    components={"goal": Use(Reorientation, tolerance=0.1, uniform_rotations=True)},
    resets={"goal": Reset(Reorientation.initialize)},
    observations={
        "policy": [Observation(Reorientation.reduced_hand_state, pure=True)],
        "critic": [
            Observation(Reorientation.hand_state, pure=True),
            Observation(Reorientation.fingertip_wrenches, pure=True),
        ],
    },
)


__all__ = ["ALLEGRO_REORIENT", "SHADOW_REORIENT", "SHADOW_REORIENT_ASYMMETRIC", "SHADOW_REORIENT_RGB"]
