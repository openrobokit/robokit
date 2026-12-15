"""Lift a tabletop cube to a sampled position with OpenArm."""

from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit.assets.robots.arms import openarm
from robokit.env import Action, Env, Reward, Scene
from robokit.sim import SimDriver, mjcf_scene
from robokit.tasks.gripper.cube_lift import PANDA_CUBE_LIFT, CubeTarget, reach_reward


def build_arm_spec(timestep: float, floor_height: float) -> mujoco.MjSpec:
    """Mount an OpenArm with seven position drives and a coupled gripper."""
    robot = openarm.build_spec(prefix="robot/")
    for geom in robot.geoms:
        geom.conaffinity = 0
    scene = mjcf_scene.build_scene_spec([(robot, (0, 0, 0, 1, 0, 0, 0))], timestep=timestep)
    scene.geom("floor").pos[2] = floor_height
    # The manipulation policy's wrist coordinate increases about local -Y.
    scene.joint("robot/openarm_joint7").axis = (0, -1, 0)
    for name, effort in zip(openarm.ARM_JOINT_NAMES, (40.0, 40.0, 27.0, 27.0, 7.0, 7.0, 7.0)):
        joint = scene.joint(f"robot/{name}")
        drive = scene.add_actuator(
            name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT, forcerange=(-effort, effort)
        )
        drive.set_to_position(kp=80.0, kv=4.0)
    first, second = (f"robot/{name}" for name in openarm.FINGER_JOINT_NAMES)
    scene.joint(second).range = (-0.0088, 0.0528)
    drive = scene.add_actuator(
        name=first, target=first, trntype=mujoco.mjtTrn.mjTRN_JOINT, forcerange=(-333.33, 333.33)
    )
    drive.set_to_position(kp=2000.0, kv=100.0)
    coupling = scene.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=first, name2=second)
    coupling.data[1] = 1.0
    return scene


def build_scene() -> Scene:
    """Build a tabletop and free cube (entity `box`) beside the calibrated OpenArm model (entity `robot`)."""
    scene = build_arm_spec(0.01, -1.05)
    scene.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.5, 0, -0.028),
        size=(0.5, 0.6, 0.025),
        rgba=(0.45, 0.36, 0.28, 1),
    )
    box = scene.worldbody.add_body(name="box", pos=(0.4, 0, 0.055))
    box.add_freejoint(name="box")
    box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.024,) * 3, rgba=(0.12, 0.54, 0.73, 1))
    scene.body(f"robot/{openarm.TCP_LINK_NAME}").add_site(name="robot/gripper", pos=(0, 0, -0.002), size=(0.003, 0, 0))
    scene.add_key(name="home", qpos=(*openarm.HOME, 0.4, 0, 0.055, 1, 0, 0, 0), ctrl=openarm.HOME[:8])
    return Scene(scene, key="home", nconmax=60, njmax=220, step_refresh="kinematics")


class OpenArmCubeTarget(CubeTarget):
    """Place the cube and its pitched goal within the OpenArm workspace."""

    def __init__(self, env: Env):
        super().__init__(env, entity="robot")
        self.goal[:, 3:] = self.goal.new_tensor((2**-0.5, 0, 2**-0.5, 0))
        self.lower.copy_(self.lower.new_tensor((0.2, -0.2, 0.15, 0.3, -0.25)))
        self.span.copy_(self.span.new_tensor((0.2, 0.4, 0.25, 0.2, 0.5)))


def joint_target(env: Env, action: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
    """Apply the seven joint offsets and open the gripper for a nonnegative command."""
    home = env.sim.entity("robot").data.default_joint_pos[:7]
    fingers = torch.where(action[:, 7:] >= 0.0, 0.044, 0.0)
    return torch.cat((home + scale * action[:, :7], fingers), dim=1)


OPENARM_CUBE_LIFT = replace(
    PANDA_CUBE_LIFT,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(joint_target, device="arm"),
    rewards={**PANDA_CUBE_LIFT.rewards, "reach": Reward(reach_reward, weight=1.1)},
    components={"target": OpenArmCubeTarget},
)
