"""Panda cabinet: a Franka Panda pulls a drawer open to a random depth on MuJoCo Warp worlds; `PANDA_CABINET`."""

import math
from typing import Optional, Sequence, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, SimDriver, mjcf_scene
from robokit.tasks.gripper import panda_pick
from robokit.tasks.gripper.panda_pick import DT, BoxTarget
from robokit.xform.numpy import quaternion_raw_multiply


PHYSICS = SceneConfig(iterations=5, ls_iterations=8)
SPREAD = math.radians(30)  # rad: the arm joints' reset offsets


def build_scene(
    physics: SceneConfig = PHYSICS,
    *,
    timestep: float = 0.005,
    home: Tuple[float, ...] = (0.0,) * 9,
    arm_gains: Optional[Sequence[Tuple[float, float, float]]] = None,
    passive_damping: bool = True,
    gravity_compensation: bool = False,
) -> Scene:
    """The Panda (entity `robot`) and a drawer (body `handle`) behind a cabinet face 52 cm ahead."""
    robot_spec = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH, prefix="robot/")
    if gravity_compensation:
        for body in robot_spec.bodies:
            body.gravcomp = 1.0
    for geom in robot_spec.geoms:  # only the finger pads and a hand capsule collide
        geom.contype = 0
        geom.conaffinity = 0
    for side in ("left", "right"):
        pad = robot_spec.body(f"robot/panda_{side}finger").geoms[3]
        pad.name = f"robot/{side}_finger_pad"
        pad.conaffinity = 3
    for joint, damping in zip(robot_spec.joints, [40, 40, 40, 40, 2, 2, 2, 10, 10]):  # the fingers last
        joint.damping = [damping if passive_damping else 0.0, 0, 0]
        joint.armature = 0.1
    q_wxyz_link7_hand = [0.9238795, 0, 0, -0.3826834]  # the hand frame, 10.7 cm along link 7
    link7 = robot_spec.body("robot/panda_link7")
    q_wxyz_link7_capsule = quaternion_raw_multiply(np.array(q_wxyz_link7_hand), np.array([0.7071068, 0.7071068, 0, 0]))
    link7.add_geom(
        name="robot/hand_capsule",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.04, 0.06, 0],
        pos=[0, 0, 0.137],
        quat=q_wxyz_link7_capsule,
        contype=0,
        conaffinity=3,
        group=3,
    )
    link7.add_site(name="robot/gripper", pos=[0, 0, 0.207], quat=q_wxyz_link7_hand)
    scene_spec = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))], timestep=timestep)
    handle = scene_spec.worldbody.add_body(name="handle", pos=[0.5, 0, 0.5])  # the drawer: a handle on a slide
    handle.add_joint(
        name="drawer", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[-0.5, 0], damping=[0.1, 0, 0]
    )
    handle.add_geom(name="handle", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.08, 0.01], rgba=[0, 1, 0, 1])
    handle.add_geom(
        name="shelf",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.1, 0.2, 0.01],
        pos=[0.03, 0, 0],
        quat=[0.7071068, 0, -0.7071068, 0],
        rgba=[0, 1, 0, 0.2],
    )
    barrier = scene_spec.worldbody.add_body(name="barrier", pos=[0.52, 0, 0])  # the cabinet face, facing the robot
    barrier.add_geom(
        name="barrier",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.01],
        quat=[0.7071068, 0, -0.7071068, 0],
        group=5,
    )
    for name in ("handle", "shelf", "barrier"):
        scene_spec.geom(name).contype = 2
        scene_spec.geom(name).friction = [1, 0.03, 0.003]
        scene_spec.geom(name).solref = [0.01, 1]
    scene_spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    gains = arm_gains if arm_gains is not None else [(1000, 20, 100)] * 2 + [(750, 4, 100)] * 2 + [(300, 2, 12)] * 3
    for i, (kp, kv, force) in enumerate(gains):
        joint = scene_spec.joint(f"robot/panda_joint{i + 1}")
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
        target="robot/panda_finger_joint1",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrlrange=[0, 0.04],
        forcerange=[-200, 200],
        gainprm=[350] + [0] * 9,
        biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        biasprm=[0, -350, -10] + [0] * 7,
    )
    for part in ("left_finger_pad", "right_finger_pad", "hand_capsule"):  # each one's contact with the cabinet face
        mjcf_scene.build_contact_sensor(
            scene_spec,
            f"barrier_{part}_found",
            (mujoco.mjtObj.mjOBJ_GEOM, "barrier"),
            (mujoco.mjtObj.mjOBJ_GEOM, f"robot/{part}"),
            reduce="mindist",
        )
    scene_spec.add_key(name="upright", qpos=[*home, 0.0], ctrl=[*home[:7], home[7]])
    return Scene(physics.apply(scene_spec), torch_stream=True, key="upright", njmax=128, nconmax=12)


class Target(panda_pick.Target):
    """The handle's target: 30 cm ahead and 50 cm up, x moved by U(-`spread`, `spread`) m."""

    def __init__(self, env: Env, spread: float = 0.1):
        super().__init__(env, entity="robot", obj="handle")
        self.spread, self.home = spread, torch.tensor([0.3, 0.0, 0.5], device=env.device)
        self.target = torch.zeros(env.num_envs, 3, device=env.device)

    def sample(self, env: Env, mask: torch.Tensor):
        """A new target in the worlds `mask` marks: `Reset(Target.sample)`."""
        target = self.home.repeat(env.num_envs, 1)
        target[:, 0] += self.spread * (2 * torch.rand(env.num_envs, device=env.device) - 1)
        self.target.copy_(torch.where(mask[:, None], target, self.target))  # in place: CUDA graphs may replay it


PANDA_CABINET = EnvConfig(
    num_envs=4096,
    dt=DT,
    scene=build_scene,
    devices={"arm": SimDriver},  # every actuator, in joint order
    actions=Action(mdp.DeltaTarget.targets, device="arm"),
    observations={"policy": [Observation(Target.state)], "critic": [Observation(Target.state)]},
    components={
        "action": Use(mdp.DeltaTarget, scale=0.04),
        "box_target": Use(BoxTarget, upright=False),
        "target": Target,
    },
    rewards={  # per step: each weight / DT; panda_pick's, the handle the object
        "gripper_box": Reward(BoxTarget.near_object, weight=4.0 / DT),
        "box_target": Reward(BoxTarget.reward, weight=8.0 / DT),
        "no_barrier_collision": Reward(mdp.contact, weight=0.25 / DT, sensor="barrier", none=True),
        "robot_target_qpos": Reward(BoxTarget.near_home, weight=0.3 / DT),
    },
    terminations={
        "diverged": Termination(mdp.diverged),
        "out_of_bounds": Termination(mdp.out_of_bounds, keys="handle"),
        "timeout": Termination(mdp.time_out, time_out=True, steps=150),  # 3 s
    },
    resets={
        "keyframe": Reset(mdp.reset_sim),  # the arm upright and its targets there, the drawer shut
        # the arm joints moved by U(-30, 30) degrees, joint 4 by U(-60, 0) and joint 6 by U(0, 60), the targets there
        "arm": Reset(
            mdp.reset_joints, home=(0, 0, 0, -SPREAD, 0, SPREAD, 0, 0, 0), offset=(SPREAD,) * 7 + (0, 0), ctrl=True
        ),
        "target": Reset(Target.sample),
    },
)


__all__ = ["PANDA_CABINET", "PHYSICS", "build_scene"]
