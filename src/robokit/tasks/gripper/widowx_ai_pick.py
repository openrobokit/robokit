"""Move a cube to a sampled goal with the WidowX AI arm."""

import math
from typing import Tuple
from xml.etree.ElementTree import parse, tostring

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms.widowx_ai import model_dir
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import Sim, SimDriver, mjcf_scene
from robokit.tasks.gripper.so100_pick import LiftGoal


DT = 0.05
CUBE_HALF_SIZE = 0.018
HOME = (0.0, 1.38, 1.04, -1.26, 0.0, 0.0, 0.026, 0.026)


class WidowDriver(SimDriver):
    """Expose a redundant carriage channel beside the final absolute jaw control."""

    def __init__(self, sim: Sim):
        super().__init__(sim)
        self.joint_names = (*self.joint_names[:-1], "gripper_delta", self.joint_names[-1])


def build_scene() -> Scene:
    """Build the vendor's WidowX AI (entity `robot`) on a table with a free cube (entity `cube`) and coupled jaws."""
    source = model_dir()
    urdf = parse(source / "urdf/generated/wxai/wxai_base.urdf").getroot()
    assets = {}
    for mesh in urdf.findall(".//mesh"):
        file = source / mesh.attrib["filename"].removeprefix("package://trossen_arm_description/")
        if file.name not in assets:
            assets[file.name] = file.read_bytes()
        mesh.set("filename", file.name)
    imported = mujoco.MjSpec.from_string(tostring(urdf, encoding="unicode"), assets=assets)
    robot = mujoco.MjSpec()
    robot.worldbody.add_frame().attach_body(imported.worldbody.first_body(), "robot/", "")
    scene = mjcf_scene.build_scene_spec([(robot, (-0.615, 0, 0, 1, 0, 0, 0))], timestep=DT / 5)
    scene.assets.update(assets)
    scene.geom("floor").pos[2] = -0.92
    box = mujoco.mjtGeom.mjGEOM_BOX
    world = scene.worldbody
    world.add_geom(
        name="table",
        type=box,
        pos=(-0.12, 0, -0.025),
        size=(0.6045, 1.209, 0.025),
        friction=(0.5, 0.005, 0.0001),
        rgba=(0.53, 0.44, 0.36, 1),
    )
    cube = world.add_body(name="cube", pos=(-0.25, 0, CUBE_HALF_SIZE))
    cube.add_freejoint(name="cube")
    cube.add_geom(type=box, size=(CUBE_HALF_SIZE,) * 3, density=1000, rgba=(0.86, 0.28, 0.16, 1))
    left = "robot/left_carriage_joint"
    for name in (*(f"robot/joint_{i}" for i in range(6)), left):
        joint = scene.joint(name)
        joint.damping[0] = 0
        drive = scene.add_actuator(
            name=name + "_drive",
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range,
            forcerange=(-100, 100),
        )
        drive.set_to_position(kp=1000, kv=100)
    fingers = ("robot/gripper_left", "robot/gripper_right")
    for side, name in zip(("left", "right"), fingers):
        for geom in scene.body(name).geoms:
            geom.friction[0] = 2
        obj = mujoco.mjtObj.mjOBJ_BODY
        mjcf_scene.build_contact_sensor(
            scene, f"{side}_force", (obj, name), (obj, "cube"), data=("force",), reduce="netforce"
        )
    scene.add_key(name="home", qpos=[*HOME, *cube.pos, 1, 0, 0, 0], ctrl=HOME[:7])
    return Scene(scene, torch_stream=True, key="home", nconmax=64, njmax=256)


class CubeGoal(LiftGoal):
    """`LiftGoal` with the cube alone moved at reset, and the fingers' grasp."""

    def sample(self, env: Env, mask: torch.Tensor):
        """Move the cube and sample its destination in the selected worlds."""
        cube = env.sim.entity("cube")
        data = env.sim.data.torch
        T_world_cube = cube.data.default_root_state[:7].expand(env.num_envs, -1).clone()
        T_world_cube[:, :2] += data.qpos.new_empty((env.num_envs, 2)).uniform_(-0.05, 0.05)
        yaw = data.qpos.new_empty(env.num_envs).uniform_(-math.pi, math.pi) / 2
        T_world_cube[:, 3], T_world_cube[:, 6] = yaw.cos(), yaw.sin()
        cube.write_root_link_pose_to_sim(T_world_cube, mask)
        goal = self.goal.new_empty(self.goal.shape)
        goal[:, 0].uniform_(-0.3, -0.2)
        goal[:, 1].uniform_(-0.05, 0.05)
        goal[:, 2].uniform_(CUBE_HALF_SIZE, CUBE_HALF_SIZE + 0.2)
        self.goal.copy_(torch.where(mask[:, None], goal, self.goal))

    def grasp(self, env: Env) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Whether both fingers press the cube (0.2 N) from their inner sides, the gripper's point and orientation."""
        sim = env.sim
        data, mjm = sim.data.torch, sim.mjm
        left, right = mjm.body("robot/gripper_left").id, mjm.body("robot/gripper_right").id
        left_force, right_force = -sim.get_sensor("left_force"), sim.get_sensor("right_force")
        left_open = (left_force * data.xmat[:, left, :, 1]).sum(dim=1)
        right_open = (right_force * data.xmat[:, right, :, 1]).sum(dim=1)
        left_norm, right_norm = left_force.norm(dim=1), right_force.norm(dim=1)
        cosine = math.cos(math.radians(85))
        grasped = (left_norm >= 0.2) & (right_norm >= 0.2)
        grasped &= (left_open >= cosine * left_norm) & (right_open >= cosine * right_norm)
        tcp = mjm.body("robot/ee_gripper_link").id
        return grasped, data.xpos[:, tcp], data.xquat[:, tcp]


def _action(env: Env, action: torch.Tensor) -> torch.Tensor:
    q = env.sim.entity("robot").data.joint_pos
    return torch.cat((q[:, :6] + 0.1 * action[:, :6], 0.022 * (action[:, 7:8] + 1)), dim=1)


WIDOWX_AI_LIFT_CUBE = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arm": WidowDriver},
    actions=Action(_action, device="arm", clip=1.0),
    components={"goal": Use(CubeGoal, tolerance=1.25 * CUBE_HALF_SIZE, finger_joints=2)},
    observations={group: [Observation(CubeGoal.observation, pure=True)] for group in ("policy", "critic")},
    rewards={"lift": Reward(CubeGoal.reward, weight=1 / DT)},
    terminations={
        "success": Termination(CubeGoal.success),
        "timeout": Termination.after_steps(50),
    },
    resets={"sim": Reset(mdp.reset_sim), "scene": Reset(CubeGoal.sample)},
)

__all__ = ["WIDOWX_AI_LIFT_CUBE"]
