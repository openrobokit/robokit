"""Place a steering wheel in a bin using a fixed-base G1 with two three-finger hands."""

import math
from dataclasses import replace
from typing import Any

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.assembly.g1_dex3 import attach_g1_dex3
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Scene, Termination
from robokit.sim import MotorDriver, RenderConfig, mjcf_scene
from robokit.tasks.gripper.reach import PoseTarget


_BODY_ORDER = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link", "left_hip_yaw_link",
    "right_hip_yaw_link", "torso_link", "left_knee_link", "right_knee_link",
    "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_ankle_pitch_link", "right_ankle_pitch_link",
    "left_shoulder_roll_link", "right_shoulder_roll_link", "left_ankle_roll_link", "right_ankle_roll_link",
    "left_shoulder_yaw_link", "right_shoulder_yaw_link", "left_elbow_link", "right_elbow_link",
    "left_wrist_roll_link", "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link", "left_hand_palm_link", "right_hand_palm_link",
    *(f"{side}_hand_{digit}_{i}_link" for i in range(2) for side in ("left", "right")
      for digit in ("index", "middle", "thumb")),
    "left_hand_thumb_2_link", "right_hand_thumb_2_link",
)  # fmt: skip


def _calibrate_hands(scene: mujoco.MjSpec) -> None:
    """Set fingertip and palm dimensions measured around the G1 wrist frame."""
    for side, sign in (("left", 1), ("right", -1)):
        palm = scene.body(f"robot/{side}_palm")
        palm.name = f"robot/{side}_hand_palm_link"
        palm.pos = (0.0415, sign * 0.003, -0.00273)
        palm.geoms[0].pos = (0.043, 0, 0)
        palm.geoms[0].size = (0.043, 0.020, 0.043)
        for digit in ("index", "middle", "thumb"):
            for index in range(3 if digit == "thumb" else 2):
                name = f"robot/{side}_hand_{digit}_{index}"
                link = scene.body(name)
                link.name = f"{name}_link"
                joint = scene.joint(f"{name}_joint")
                geom = link.geoms[0]
                if digit == "thumb":
                    positions = ((0.0255, 0, 0), (-0.0025, -sign * 0.0193, 0), (0, -sign * 0.0458, 0))
                    lengths = (0.018, 0.0458, 0.037)
                    link.pos = positions[index]
                    geom.fromto = (0, 0, 0, 0, -sign * lengths[index], 0)
                    limits = ((-1.0472, 1.0472), (-0.7243, 1.0472), (0, 1.7453))[index]
                    joint.range = limits if sign > 0 else (-limits[1], -limits[0])
                else:
                    link.pos = (
                        (0.0777, sign * 0.00158, 0.0285 if digit == "index" else -0.0285)
                        if index == 0
                        else (0.0458, 0, 0)
                    )
                    geom.fromto = (0, 0, 0, 0.0458 if index == 0 else 0.040, 0, 0)
                    limit = math.radians(90 if index == 0 else 100)
                    joint.range = (-limit, 0) if sign > 0 else (0, limit)
                joint.axis = (0, 1, 0) if digit == "thumb" and index == 0 else (0, 0, 1)
                geom.size = (0.011 if index == 0 else 0.009, 0, 0)


def build_scene(rgb: bool = False) -> Scene:
    """Build the fixed-base humanoid, pick table, walled destination bin, and graspable wheel; numeric `.../home`."""
    spec = mjcf_scene.build_scene_spec(timestep=0.005)
    spec.compiler.degree = False
    spec.option.iterations = 20
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    attach_g1_dex3(spec, (0, 0, 0.75, math.sqrt(0.5), 0, 0, math.sqrt(0.5)))
    _calibrate_hands(spec)
    joint_names = [
        "waist_pitch_joint" if name == "torso_link" else f"{name.removesuffix('_link')}_joint"
        for name in _BODY_ORDER
        if name != "pelvis" and not name.endswith("_palm_link")
    ]
    home = []
    for name in joint_names:
        joint = spec.joint(f"robot/{name}")
        leg = any(key in name for key in ("hip_", "_knee_", "_ankle_"))
        kp, kv, armature, effort = (
            (5, 0.5, 0.02, 20) if "_hand_" in name else
            (500, 50, 0.10, 250) if name.startswith("waist_") else
            (150, 10, 0.10, 90) if leg else (1200, 60, 0.30, 800)
        )  # fmt: skip
        joint.armature = armature
        actuator = spec.add_actuator(
            name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range, forcerange=(-effort, effort),
        )  # fmt: skip
        actuator.set_to_position(kp=kp, kv=kv)
        suffix = name.split("_", 1)[1].removesuffix("_joint")
        home.append({"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2}.get(suffix, 0.0) if leg else 0.0)

    box, capsule = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
    world = spec.worldbody
    wood, blue = (0.48, 0.39, 0.31, 1), (0.19, 0.37, 0.58, 1)
    world.add_geom(name="table", type=box, pos=(0, 0.55, 0.671), size=(1.219, 0.381, 0.023), rgba=wood)
    for x in (-1.15, 1.15):
        for y in (0.24, 0.86):
            world.add_geom(type=box, pos=(x, y, 0.322), size=(0.045, 0.045, 0.322), rgba=wood)
    world.add_geom(name="bin_bottom", type=box, pos=(0.625, 0.456, 0.697), size=(0.360, 0.240, 0.004), rgba=blue)
    for x in (0.265, 0.985):
        world.add_geom(type=box, pos=(x, 0.456, 0.743), size=(0.009, 0.238, 0.040), rgba=blue)
    for y in (0.216, 0.696):
        world.add_geom(type=box, pos=(0.625, y, 0.743), size=(0.360, 0.009, 0.040), rgba=blue)

    wheel = world.add_body(name="wheel", pos=(-0.35, 0.45, 0.6996))
    wheel.add_freejoint(name="wheel")
    rim_color = (0.10, 0.11, 0.13, 1)
    rim = [(0.128 * math.cos(i * math.tau / 24), 0.128 * math.sin(i * math.tau / 24), 0.064) for i in range(24)]
    for i, point in enumerate(rim):
        wheel.add_geom(type=capsule, fromto=(*point, *rim[i - 1]), size=(0.0149, 0, 0), mass=0.019, rgba=rim_color)
    for angle in (math.pi / 2, 7 * math.pi / 6, 11 * math.pi / 6):
        end = (0.11 * math.cos(angle), 0.11 * math.sin(angle), 0.061)
        wheel.add_geom(type=capsule, fromto=(0, 0, 0.061, *end), size=(0.008, 0, 0), mass=0.036, rgba=rim_color)
    wheel.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.025), size=(0.031, 0.031, 0), mass=0.15, rgba=rim_color
    )

    if rgb:
        vfov = math.degrees(2 * math.atan(0.75 * 20.955 / (2 * 15)))
        spec.body("robot/head_link").add_camera(
            name="head", pos=(0.04485, 0, 0.35325), quat=(0.62721, 0.32651, -0.32651, -0.62721), fovy=vfov,
        )  # fmt: skip
        for side in ("left", "right"):
            spec.body(f"robot/{side}_wrist_yaw_link").add_camera(
                name=f"{side}_wrist", pos=(0.06, 0, 0.06), xyaxes=(0, -1, 0, 0, 0, 1), fovy=vfov,
            )  # fmt: skip

    spec.add_numeric(name="g1_wheel_pick_place/home", data=home)  # each actuator's
    model = spec.compile()
    joint_ids = model.actuator_trnid[:, 0]
    qpos = model.jnt_qposadr[joint_ids]
    start = {"qpos": model.qpos0.copy(), "ctrl": home}
    start["qpos"][qpos] = home
    return Scene(model, data=start, step_refresh=True, cpu_state=True, njmax=160)  # fmt: skip


class _WristDriver(MotorDriver):
    """Expose two wrist transforms followed by fourteen finger position commands."""

    def __init__(self, sim: Any):
        super().__init__(sim)
        self.joint_names = (
            *(f"{side}_{key}" for side in ("left", "right") for key in ("x", "y", "z", "qw", "qx", "qy", "qz")),
            *(name.removeprefix("robot/") for name in self.joint_names if "_hand_" in name),
        )


class WristTargets(Component):
    """Track both wrist targets through a coupled damped least-squares solve; the robot's joints, links and wrists."""

    def __init__(self, env: Env):
        model, qpos = env.sim.mjm, env.sim.data.torch.qpos
        self.q_adr = torch.as_tensor(model.jnt_qposadr[model.actuator_trnid[:, 0]], device=qpos.device)
        """Each actuator's joint in `qpos`."""
        self.links = [model.body(f"robot/{name}").id for name in _BODY_ORDER]
        self.wrists = [model.body(f"robot/{side}_wrist_yaw_link").id for side in ("left", "right")]
        self.ctrl_limits = qpos.new_tensor(model.actuator_ctrlrange)
        self.ctrl_home = qpos.new_tensor(model.numeric("g1_wheel_pick_place/home").data)
        motors = [
            i
            for i in range(model.nu)
            if not any(key in model.actuator(i).name for key in ("hip_", "_knee_", "_ankle_"))
        ]  # the arms' and hands'
        joints = model.actuator_trnid[motors[:17], 0]
        self.joints = joints.tolist()
        self.indices = motors[:17]
        self.fingers = motors[17:]
        self.home = self.ctrl_home[self.indices]
        self.limits = self.ctrl_limits[self.indices]
        has_joint = torch.zeros((2, 17), dtype=torch.bool)
        for side, wrist in enumerate(self.wrists):
            while wrist > 0:
                has_joint[side] |= torch.from_numpy(model.jnt_bodyid[joints] == wrist)
                wrist = int(model.body_parentid[wrist])
        self.has_joint = has_joint.to(env.device)
        self.weights = self.ctrl_home.new_tensor([8.0, 8.0, 8.0, 4.0, 4.0, 4.0])
        self.identity = torch.eye(17, device=env.device, dtype=self.ctrl_home.dtype)
        self.posture = self.ctrl_home.new_tensor(
            [
                0.0025 if "wrist_" not in model.joint(int(i)).name and "elbow_" not in model.joint(int(i)).name else 0.0
                for i in joints
            ]
        )

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Map both wrist targets and the absolute finger angles to actuator setpoints."""
        data = env.sim.data.torch
        targets = action[:, :14].reshape(-1, 2, 7)
        position = data.xpos[:, self.wrists]
        error_pos = targets[..., :3] - position
        rotation = (
            PoseTarget.orientation_error(
                data.xquat[:, self.wrists].reshape(-1, 4).float(), targets[..., 3:].reshape(-1, 4).float()
            )
            .reshape(-1, 2, 3)
            .to(error_pos)
        )
        error = torch.cat((error_pos, rotation), dim=2) * (0.075 * self.weights)

        axes = data.xaxis[:, None, self.joints].expand(-1, 2, -1, -1)
        anchor = data.xanchor[:, None, self.joints]
        linear = torch.cross(axes, position[:, :, None] - anchor, dim=-1)
        jac = torch.cat((linear, axes), dim=-1) * self.weights * self.has_joint[None, :, :, None]
        jac = jac.transpose(2, 3).reshape(-1, 12, 17)
        jt = jac.transpose(1, 2)
        current = data.qpos[:, self.q_adr[self.indices]]
        damping = 1e-4 + 75.0 * error.square().sum((1, 2))
        lhs = jt @ jac + damping[:, None, None] * self.identity + self.posture * self.identity
        rhs = (jt @ error.reshape(-1, 12, 1)).squeeze(-1) + 0.075 * self.posture * (self.home - current)
        delta, _ = torch.linalg.solve_ex(lhs, rhs.unsqueeze(-1))
        targets = self.ctrl_home.expand_as(data.ctrl).clone()
        targets[:, self.indices] = (current + delta.squeeze(-1).clamp(-0.1, 0.1)).clamp(
            self.limits[:, 0] + 0.001,
            self.limits[:, 1] - 0.001,
        )
        targets[:, self.fingers] = action[:, 14:].to(targets)
        return targets.clamp(*self.ctrl_limits.unbind(1))

    def observe(self, env: Env) -> torch.Tensor:
        """Observe joints, link transforms and velocities, both wrists, and the wheel relative to the wrists."""
        data = env.sim.data.torch
        links = self.links
        link_pos, link_quat = data.xpos[:, links], data.xquat[:, links]
        vel = data.cvel[:, links]
        ang = vel[..., :3]
        lin = vel[..., 3:] + torch.cross(ang, link_pos - data.subtree_com[:, env.sim.mjm.body_rootid[links]], dim=-1)
        link_state = torch.cat((link_pos, link_quat, lin, ang), dim=-1)
        q = data.qpos[:, self.q_adr]
        wheel = env.sim.entity("wheel").root_body
        T_world_wheel = torch.cat((data.xpos[:, wheel], data.xquat[:, wheel]), dim=1)
        wrist_pos = data.xpos[:, self.wrists]
        wrists = torch.cat((wrist_pos, data.xquat[:, self.wrists]), dim=-1)
        wheel_relative = T_world_wheel[:, None, :3] - wrist_pos
        return mdp.pack_observation(
            env.num_envs, env.action, q, link_state[:, 0, :7], T_world_wheel, link_state,
            wrists, q[:, -14:], T_world_wheel, wheel_relative,
        )  # fmt: skip


def pixels(env: Env, camera: str) -> torch.Tensor:
    """The corresponding RGB view, flattened with the same scale as the renderer."""
    return mdp.pack_observation(env.num_envs, mdp.rgb(env, camera))


def wheel_com_velocity(env: Env) -> torch.Tensor:
    """The velocity of the wheel's center of mass in its world frame."""
    data, wheel = env.sim.data.torch, env.sim.entity("wheel")
    vel = wheel.data.root_link_vel_w
    body = wheel.root_body
    return vel[:, :3] + torch.cross(vel[:, 3:], data.xipos[:, body] - data.xpos[:, body], dim=1)


def placed(env: Env) -> torch.Tensor:
    """The wheel rests inside the target zone after the right wrist retracts."""
    x, y, z = env.sim.entity("wheel").data.root_link_pos_w.unbind(1)
    wrist_x = env.sim.data.torch.xpos[:, env.sim.mjm.body("robot/right_wrist_yaw_link").id, 0]
    vel = wheel_com_velocity(env)
    return (x > 0.40) & (x < 0.85) & (y > 0.35) & (y < 0.60) & (z < 1.10) & (wrist_x < 0.26) & (vel.abs() < 0.20).all(1)


def dropped(env: Env) -> torch.Tensor:
    """The wheel fell below the work surface."""
    return env.sim.entity("wheel").data.root_link_pos_w[:, 2] < 0.5


G1_WHEEL_PICK_PLACE = EnvConfig(
    num_envs=1,
    dt=0.02,
    scene=build_scene,
    devices={"robot": _WristDriver},
    components={"wrists": WristTargets},
    actions=Action(WristTargets.targets, device="robot"),
    observations={"policy": [Observation(WristTargets.observe, pure=True)]},
    terminations={
        "placed": Termination(placed),
        "dropped": Termination(dropped),
        "timeout": Termination.after_steps(1000),
    },
    resets={"sim": Reset(mdp.reset_sim)},
)
G1_WHEEL_PICK_PLACE_RGB = replace(
    G1_WHEEL_PICK_PLACE,
    scene=Build(build_scene, rgb=True),
    cameras={name: RenderConfig(name, (640, 480)) for name in ("head", "left_wrist", "right_wrist")},
    observations={
        "policy": [
            Observation(WristTargets.observe, pure=True),
            *(Observation(pixels, pure=True, camera=name) for name in ("head", "left_wrist", "right_wrist")),
        ]
    },
)


__all__ = ["G1_WHEEL_PICK_PLACE", "G1_WHEEL_PICK_PLACE_RGB"]
