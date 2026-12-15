"""Track planar velocity over uneven ground with the Unitree G1 and its three-fingered hands."""

import math
from dataclasses import replace
from typing import Dict, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.humanoids import unitree_g1
from robokit.env import Action, Env, Reward, Scene, Termination
from robokit.sim import mjcf_scene
from robokit.tasks.locomotion.h1_velocity import H1_ROUGH_VELOCITY, Parts, track_velocity
from robokit.tasks.locomotion.velocity import FootAirTime, HeightScan, build_velocity_scene


def build_robot(depth: bool = False) -> Tuple[mujoco.MjSpec, Dict[str, float]]:
    """The G1 spec with three-fingered hands and servos (and depth cameras), and its home angles."""
    robot = mjcf_scene.build_robot_spec(unitree_g1.MJCF_PATH, prefix="robot/")
    robot.compiler.degree = False
    for geom in robot.geoms:
        if geom.name.endswith("_collision"):
            geom.contype, geom.conaffinity = 0, 1
            geom.friction[0] = 0.6
    for side, sign in (("left", -1), ("right", 1)):
        palm = robot.body(f"robot/{side}_wrist_yaw_link")
        for finger, start, lengths in (
            ("index", (0.057, -0.026 * sign, 0), (0.032, 0.026)),
            ("middle", (0.061, -0.004 * sign, 0), (0.035, 0.026)),
            ("thumb", (0.023, 0.030 * sign, -0.012), (0.013, 0.026, 0.021)),
        ):
            parent = palm
            for i, length in enumerate(lengths):
                name = f"robot/{side}_hand_{finger}_{i}"
                pos = start if i == 0 else (lengths[i - 1], 0, 0)
                link = parent.add_body(name=f"{name}_link", pos=pos)
                if finger == "thumb":
                    bounds = ((-1.047, 1.047), (-0.724, 1.047), (0.0, 1.745))[i]
                    low, high = sorted(-sign * value for value in bounds)
                    axis = (0, 0, 1) if i == 0 else (0, 1, 0)
                else:
                    low, high = sorted((0.0, sign * (1.571 if i == 0 else 1.745)))
                    axis = (0, 1, 0)
                link.add_joint(name=f"{name}_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, range=(low, high))
                link.add_geom(
                    name=f"{name}_collision",
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=(0, 0, 0, length, 0, 0),
                    size=(0.007, 0, 0),
                    mass=0.025,
                    rgba=(0.32, 0.35, 0.39, 1),
                    contype=0,
                    conaffinity=1,
                )
                parent = link
    home = {}
    for actuator in list(robot.actuators):
        robot.delete(actuator)
    for joint in robot.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = joint.name.removeprefix("robot/")
        part = name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
        if part.startswith("hand_"):
            kp, kv, effort = 40.0, 10.0, 2.45
        elif part.startswith("ankle"):
            kp, kv, effort = 20.0, 2.0, 20.0
        elif part.startswith(("shoulder", "elbow", "wrist")):
            kp, kv, effort = 40.0, 10.0, 25.0
        else:
            kp = 150.0 if part in ("hip_yaw", "hip_roll") else 200.0
            kv = 5.0
            effort = 139.0 if part == "knee" else 50.0 if part in ("waist_roll", "waist_pitch") else 88.0
        actuator = robot.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=kp, kv=kv)
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange = (-effort, effort)
        joint.armature = 0.001 if part.startswith("hand_") else 0.01
        home[name] = {"hip_pitch": -0.20, "knee": 0.42, "ankle_pitch": -0.23,
                      "elbow": 0.87, "shoulder_pitch": 0.35}.get(part, 0.0)  # fmt: skip
        if part == "shoulder_roll":
            home[name] = 0.16 if name.startswith("left_") else -0.16
    if depth:
        torso = robot.body("robot/torso_link")
        pitch = math.radians(47.6)
        vfov = math.degrees(2 * math.atan(math.tan(math.radians(87.0 / 2)) * 38 / 64))
        for name, y in (("depth", 0.0175), ("depth_mirror", -0.0175)):
            camera = torso.add_camera(name=f"robot/{name}", pos=(0.0576, y, 0.4299), fovy=vfov)
            camera.alt.xyaxes = (0, -1, 0, math.sin(pitch), 0, math.cos(pitch))
    return robot, home


def build_scene(depth: bool = False) -> Scene:
    """The G1 with articulated hands and foot capsules on slopes, steps and uneven terrain."""
    robot, home = build_robot(depth)
    feet = tuple((mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link") for side in ("left", "right"))
    return build_velocity_scene(robot, "torso_link", feet, home, 0.793, rough=True)


class G1Parts(Parts):
    """The G1's joint groups and feet (`Parts`), each servo's action scale and its torso body."""

    def __init__(self, env: Env):
        entity, mjm = env.sim.entity("robot"), env.sim.mjm
        names = entity.joint_names
        self.groups = {
            "ankle": tuple(i for i, name in enumerate(names) if "ankle" in name),
            "leg": tuple(i for i, name in enumerate(names) if "hip" in name or "knee" in name),
            "hip": tuple(i for i, name in enumerate(names) if name.endswith(("_hip_yaw_joint", "_hip_roll_joint"))),
            "arm": tuple(
                i for i, name in enumerate(names) if any(part in name for part in ("shoulder", "elbow", "wrist"))
            ),
            "fingers": tuple(i for i, name in enumerate(names) if "_hand_" in name),
            "torso": tuple(i for i, name in enumerate(names) if name.startswith("waist")),
        }
        self.feet = entity.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"])
        ids = entity.actuator_ids.tolist()  # each servo's action scale: 0.25 x effort / stiffness (rad)
        scales = [round(float(0.25 * mjm.actuator_forcerange[i, 1] / mjm.actuator_gainprm[i, 0]), 4) for i in ids]
        self.scale = torch.tensor(scales, device=env.device)
        self.torso = entity.find_bodies(["torso_link"])[0]

    def joint_targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Offset the neutral joint angles using an effort-to-stiffness scale for each servo."""
        robot = env.sim.entity("robot")
        return robot.data.default_joint_pos[robot.actuated_ids] + self.scale * action

    def joint_smoothness(self, env: Env, effort: bool = False) -> torch.Tensor:
        """Penalize leg joint accelerations or lower-body motor torques."""
        robot, groups = env.sim.entity("robot").data, self.groups
        legs = groups["leg"]
        if effort:
            values = robot.qfrc_actuator[:, legs + groups["ankle"]]
        else:
            values = env.sim.data.torch.qacc[:, robot.joint_v_adr[list(legs)]]
        return values.square().sum(1)

    def joint_posture(self, env: Env, group: str) -> torch.Tensor:
        """Sum the selected joints' squared deviations from neutral."""
        joints = list(self.groups[group])
        return mdp.joint_pos(env)[:, joints].square().sum(1)

    def pelvis_clearance(self, env: Env) -> torch.Tensor:
        """The pelvis height above the ground measured under the torso."""
        robot = env.sim.entity("robot").data
        t_world_torso = robot.body_link_pos_w[:, self.torso, 2]
        return env.component(HeightScan).height + robot.root_link_pos_w[:, 2] - t_world_torso

    def clearance_cost(self, env: Env) -> torch.Tensor:
        """Penalize a pelvis lower than 0.65 meters above the terrain."""
        return (0.65 - self.pelvis_clearance(env)).clamp(min=0.0).square()

    def fell(self, env: Env, height: float = 0.4) -> torch.Tensor:
        """Treat insufficient terrain clearance as a fall."""
        return self.pelvis_clearance(env) < height


def downward_speed(env: Env) -> torch.Tensor:
    """Penalize the pelvis descending faster than 0.5 meters per second."""
    return (-env.sim.entity("robot").data.root_link_vel_w[:, 2] - 0.5).clamp(min=0.0).square()


G1_ROUGH_VELOCITY = replace(
    H1_ROUGH_VELOCITY,
    scene=build_scene,
    actions=Action(G1Parts.joint_targets, device="robot"),
    components={**H1_ROUGH_VELOCITY.components, "parts": G1Parts},
    rewards={
        **H1_ROUGH_VELOCITY.rewards,
        "linear_tracking": Reward(track_velocity, weight=2.0),
        "yaw_tracking": Reward(track_velocity, weight=2.0, angular=True),
        "swing_air_time": Reward(FootAirTime.score, weight=1.0),
        "stance_slide": Reward(G1Parts.feet_slide, weight=-0.5),
        "arm_deviation": Reward(G1Parts.joint_cost, weight=-0.1, group="arm"),
        "finger_deviation": Reward(G1Parts.joint_cost, weight=-0.05, group="fingers"),
        "hip_deviation": Reward(G1Parts.joint_posture, weight=-1.0, group="hip"),
        "torso_deviation": Reward(G1Parts.joint_posture, weight=-1.0, group="torso"),
        "joint_acceleration": Reward(G1Parts.joint_smoothness, weight=-1.25e-7),
        "joint_effort": Reward(G1Parts.joint_smoothness, weight=-1.5e-7, effort=True),
        "pelvis_height": Reward(G1Parts.clearance_cost, weight=-10.0),
        "torso_rates": Reward(mdp.body_ang_vel_xy, weight=-0.1, body="torso_link"),
        "downward_speed": Reward(downward_speed, weight=-1.0),
    },
    terminations={**H1_ROUGH_VELOCITY.terminations, "low_pelvis": Termination(G1Parts.fell)},
)
