"""Panda pick: a Franka Panda lifts a cube to a random target 20-40 cm up on MuJoCo Warp worlds; `PANDA_PICK`."""

import math
from dataclasses import replace
from typing import Optional, Sequence, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, SimDriver, mjcf_scene
from robokit.xform.numpy import quaternion_raw_multiply
from robokit.xform.utils import quaternion_to_matrix
from robokit.xform.warp.torch_wrappers import axis_angle_to_quaternion


DT = 0.02  # s per control step
PHYSICS = SceneConfig(iterations=5, ls_iterations=8)


def build_scene(
    physics: SceneConfig = PHYSICS,
    home: Sequence[float] = (0, 0.3, 0, -1.57079, 0, 2.0, -0.7853),
    camera: bool = False,
    *,
    box_half_size: Tuple[float, float, float] = (0.02, 0.02, 0.03),
    floor_height: float = 0.0,
    arm_gains: Optional[Sequence[Tuple[float, float, float]]] = None,
    passive_damping: bool = True,
    gravity_compensation: bool = False,
    refresh_poses: bool = False,
) -> Scene:
    """The Panda (entity `panda_`, site `panda_gripper`) and a box (`box`) on the floor, in `num_envs` worlds."""
    robot_spec = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH)
    if gravity_compensation:
        for body in robot_spec.bodies:
            body.gravcomp = 1.0
    for geom in robot_spec.geoms:  # only the finger pads and a hand capsule collide
        geom.contype = 0
        geom.conaffinity = 0
    for side in ("left", "right"):
        pad = robot_spec.body(f"panda_{side}finger").geoms[3]
        pad.name = f"{side}_finger_pad"
        pad.conaffinity = 3
    for joint, damping in zip(robot_spec.joints, [40, 40, 40, 40, 2, 2, 2, 10, 10]):  # the fingers last
        joint.damping = [damping if passive_damping else 0.0, 0, 0]
        joint.armature = 0.1
    q_wxyz_link7_hand = [0.9238795, 0, 0, -0.3826834]  # the hand frame, 10.7 cm along link 7
    link7 = robot_spec.body("panda_link7")
    q_wxyz_link7_capsule = quaternion_raw_multiply(np.array(q_wxyz_link7_hand), np.array([0.7071068, 0.7071068, 0, 0]))
    link7.add_geom(
        name="hand_capsule",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.04, 0.06, 0],
        pos=[0, 0, 0.137],
        quat=q_wxyz_link7_capsule,
        contype=0,
        conaffinity=1,
        group=3,
    )
    link7.add_site(name="panda_gripper", pos=[0, 0, 0.207], quat=q_wxyz_link7_hand)  # the robot's "gripper"
    scene_spec = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))])
    scene_spec.geom("floor").pos[2] = floor_height
    box_height = floor_height + box_half_size[2]
    box_body = scene_spec.worldbody.add_body(name="box", pos=[0.5, 0, box_height])
    box_body.add_freejoint(name="box")
    box_body.add_geom(
        name="box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=box_half_size,
        rgba=[0, 1, 0, 1],
        friction=[1, 0.03, 0.003],
        contype=2,
        solref=[0.01, 1],
    )
    scene_spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    gains = arm_gains if arm_gains is not None else [(1000, 20, 100)] * 2 + [(750, 4, 100)] * 2 + [(300, 2, 12)] * 3
    for i, (kp, kv, force) in enumerate(gains):
        joint = scene_spec.joint(f"panda_joint{i + 1}")
        actuator = scene_spec.add_actuator(
            name=f"actuator{i + 1}",
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range,
            forcerange=[-force, force],
        )
        actuator.set_to_position(kp=kp, kv=kv)
    scene_spec.add_actuator(
        name="actuator8",
        target="panda_finger_joint1",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrlrange=[0, 0.04],
        forcerange=[-200, 200],
        gainprm=[350] + [0] * 9,
        biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        biasprm=[0, -350, -10] + [0] * 7,
    )
    floor = (mujoco.mjtObj.mjOBJ_GEOM, "floor")
    for geom in ("left_finger_pad", "right_finger_pad", "hand_capsule"):  # contact counts
        hand_geom = (mujoco.mjtObj.mjOBJ_GEOM, geom)
        mjcf_scene.build_contact_sensor(scene_spec, f"floor_contact_{geom}_found", hand_geom, floor)
    if camera:
        scene_spec.worldbody.add_camera(name="front", pos=(1.176, 0, 0.483), xyaxes=(0, 1, 0, -0.72, 0, 0.694), fovy=42)
    # the fingers open (m) and the box 70 cm ahead; each actuator holds its joint's home angle
    scene_spec.add_key(name="home", qpos=[*home, 0.04, 0.04, 0.7, 0, box_height, 1, 0, 0, 0], ctrl=[*home, 0.04])
    return Scene(
        physics.apply(scene_spec),
        torch_stream=True,
        key="home",
        njmax=128,
        nconmax=24,
        step_refresh="kinematics" if refresh_poses else False,
    )  # every actuator is the Panda's, in joint order


class BoxTarget(Component):
    """The object near its target (`upright`: 90%, and 10% upright), 1 - tanh(5 x error), once the gripper reached it.

    Attributes:
        reached: 1 once the gripper came within 1.2 cm of the object this episode.
        opened: 1 with the object within 5 cm of its target.
        gripper_box: The gripper near the object: 1 - tanh(5 x distance).
        robot_target_qpos: The arm's 7 joints near home: 1 - tanh(distance).
    """

    def __init__(self, env: Env, target: "Target", upright: bool = True, orientation: bool = False):
        self.target, self.upright, self.orientation = target, upright, orientation
        self.upright_rows = torch.eye(3, device=env.device)[:2].flatten()
        self.reached, self.opened, self.value, self.gripper_box, self.robot_target_qpos = (
            torch.zeros(env.num_envs, device=env.device) for _ in range(5)
        )

    def reward(self, env: Env) -> torch.Tensor:
        """The object near its target, once reached: `Reward(BoxTarget.reward, ...)`."""
        return self.value

    def near_object(self, env: Env) -> torch.Tensor:
        """`gripper_box`, the gripper near the object."""
        return self.gripper_box

    def near_home(self, env: Env) -> torch.Tensor:
        """`robot_target_qpos`, the arm near home."""
        return self.robot_target_qpos

    @torch.compile
    def step(self, env: Env):
        data, obj, robot = env.sim.data.torch, self.target.obj, self.target.robot.data
        position = data.xpos[:, obj]
        gripper = robot.site_pos_w[:, self.target.gripper]
        self.gripper_box.copy_(1 - torch.tanh(5 * (position - gripper).norm(dim=1)))  # in place: CUDA graphs replay
        self.robot_target_qpos.copy_(1 - torch.tanh((robot.joint_pos[:, :7] - robot.default_joint_pos[:7]).norm(dim=1)))
        self.reached.copy_(torch.maximum(self.reached, ((position - gripper).norm(dim=1) < 0.012).float()))
        distance = (self.target.target - position).norm(dim=1)
        self.opened.copy_(distance < 0.05)
        if self.upright:
            rows = quaternion_to_matrix(data.xquat[:, obj]).flatten(1)[:, :6]
            target_rows = self.target.R_world_target[:, :2].flatten(1) if self.orientation else self.upright_rows
            distance = 0.9 * distance + 0.1 * (target_rows - rows).norm(dim=1)
        self.value.copy_((1 - torch.tanh(5 * distance)) * self.reached)

    def reset(self, mask: torch.Tensor):
        self.reached.masked_fill_(mask, 0.0)


class Target(Component):
    """The box moved in the plane at rest, upright, and its target above.

    Args:
        box: The box's x and y offsets from its home (m), within +-`box`.
        height: The target's height above the box's home (m), and its x, y offsets as the box's.
        orientation: The maximum target angle in radians about a random axis.
        entity: The robot, whose site `gripper` reaches for the object.
        obj: The object's body, which the robot carries to its target.
    """

    def __init__(
        self,
        env: Env,
        box: float = 0.2,
        height: Tuple[float, float] = (0.2, 0.4),
        orientation: float = 0.0,
        entity: str = "panda_",
        obj: str = "box",
    ):
        self.robot = env.sim.entity(entity)
        self.obj, self.gripper = env.sim.mjm.body(obj).id, self.robot.find_sites(["gripper"])[0]
        low, high = [[-box, -box, 0.0], [-box, -box, height[0]]], [[box, box, 0.0], [box, box, height[1]]]
        self.low, self.high = torch.tensor(low, device=env.device), torch.tensor(high, device=env.device)
        self.target = torch.zeros(env.num_envs, 3, device=env.device)
        self.R_world_target = torch.eye(3, device=env.device).repeat(env.num_envs, 1, 1)
        self.orientation = orientation

    @torch.compile
    def sample(self, env: Env, mask: torch.Tensor):
        """Move the box and its target in the worlds `mask` marks: `Reset(Target.sample)`."""
        box, n, device, low, high = env.sim.entity("box"), env.num_envs, env.device, self.low, self.high
        spawn = box.data.default_root_state[:3] + low + (high - low) * torch.rand(n, 2, 3, device=device)
        q_wxyz_world_box = box.data.default_root_state[3:7].expand(n, 4)
        box.write_root_link_pose_to_sim(torch.cat([spawn[:, 0], q_wxyz_world_box], 1), mask)
        box.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device), mask)
        self.target.copy_(torch.where(mask[:, None], spawn[:, 1], self.target))  # in place: CUDA graphs may replay it
        if self.orientation:
            axes = torch.nn.functional.normalize(2 * torch.rand(n, 3, device=device) - 1, dim=1)
            angles = self.orientation * torch.rand(n, 1, device=device)
            R_world_target = quaternion_to_matrix(axis_angle_to_quaternion(axes * angles))
            self.R_world_target.copy_(torch.where(mask[:, None, None], R_world_target, self.R_world_target))

    @torch.compile
    def state(self, env: Env, orientation: bool = False) -> torch.Tensor:
        """The joints, the gripper's and the object's poses and offsets, the targets' errors."""
        data, robot, obj = env.sim.data.torch, self.robot.data, self.obj
        obj_pos, gripper_pos = data.xpos[:, obj], robot.site_pos_w[:, self.gripper]
        R_world_obj = quaternion_to_matrix(data.xquat[:, obj]).flatten(1)
        R_world_gripper = robot.site_mat_w[:, self.gripper].flatten(1)
        target_rows = (
            self.R_world_target[:, :2].flatten(1) if orientation else torch.eye(3, device=env.device)[:2].flatten()
        )
        values = [
            data.qpos,
            data.qvel,
            gripper_pos,
            R_world_gripper[:, 3:],
            R_world_obj[:, 3:],
            obj_pos - gripper_pos,
            self.target - obj_pos,
            target_rows - R_world_obj[:, :6],
            robot.joint_pos_target - robot.joint_pos[:, self.robot.actuated_ids],  # each actuator's target error
        ]
        return torch.cat(values, 1)


PANDA_PICK = EnvConfig(
    num_envs=4096,
    dt=DT,
    scene=build_scene,
    devices={"arm": SimDriver},  # every actuator, in joint order
    actions=Action(mdp.DeltaTarget.targets, device="arm"),
    observations={"policy": [Observation(Target.state)], "critic": [Observation(Target.state)]},
    components={"action": Use(mdp.DeltaTarget, scale=0.04), "box_target": BoxTarget, "target": Target},
    rewards={  # per step: each weight / DT
        "gripper_box": Reward(BoxTarget.near_object, weight=4.0 / DT),
        "box_target": Reward(BoxTarget.reward, weight=8.0 / DT),
        "no_floor_collision": Reward(mdp.contact, weight=0.25 / DT, sensor="floor_contact", none=True),  # pads and hand
        "robot_target_qpos": Reward(BoxTarget.near_home, weight=0.3 / DT),
    },
    terminations={
        "diverged": Termination(mdp.diverged),
        "out_of_bounds": Termination(mdp.out_of_bounds, keys="box"),
        "timeout": Termination(mdp.time_out, time_out=True, steps=150),  # 3 s
    },
    resets={"arm": Reset(mdp.reset_joints, entity="panda_", ctrl=True), "target": Reset(Target.sample)},
)
PANDA_PICK_ORIENTATION = replace(
    PANDA_PICK,
    observations={key: [Observation(Target.state, orientation=True)] for key in PANDA_PICK.observations},
    components={
        **PANDA_PICK.components,
        "box_target": Use(BoxTarget, orientation=True),
        "target": Use(Target, orientation=math.pi / 4),
    },
)


__all__ = ["DT", "PANDA_PICK", "PANDA_PICK_ORIENTATION", "PHYSICS", "BoxTarget", "Target", "build_scene"]
