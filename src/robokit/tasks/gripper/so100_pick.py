"""Lift a small cube to a sampled position with the SO100."""

import math
from typing import Tuple
from xml.etree.ElementTree import parse, tostring

import mujoco  # pyright: ignore[reportMissingImports]
import torch
import trimesh

from robokit import mdp
from robokit.assets import fetch
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import Sim, SimDriver, mjcf_scene
from robokit.xform.utils import look_at_rotation


DT = 0.05
CUBE_HALF_SIZE = 0.0125
HOME = (0.0, 0.0, 0.0, math.pi / 2, math.pi / 2, 0.0)


def build_scene(grasp: bool = False, pixels: bool = False) -> Scene:
    """Build a table and cube (entity `cube`) using the SO100 (entity `robot`) of RoboKit's calibration assets."""
    robot_files = fetch(["calibration/robots/so100/**"]) / "calibration/robots/so100"
    urdf = parse(robot_files / "so100.urdf").getroot()
    assets = {}
    for mesh in urdf.findall(".//mesh"):
        file = robot_files / mesh.attrib["filename"]
        ply = file.suffix == ".ply"
        name = file.with_suffix(".stl").name if ply else file.name
        if name not in assets:
            assets[name] = trimesh.load_mesh(file, process=False).export(file_type="stl") if ply else file.read_bytes()
        mesh.set("filename", name)
    model = mujoco.MjSpec.from_string(tostring(urdf, encoding="unicode"), assets=assets)
    robot = mujoco.MjSpec()
    robot.worldbody.add_frame().attach_body(model.worldbody.first_body(), "robot/", "")
    turn = math.sqrt(0.5)
    base_x = 0 if grasp else -0.725
    scene = mjcf_scene.build_scene_spec([(robot, (base_x, 0, 0, turn, 0, 0, turn))], timestep=DT / 5)
    scene.assets.update(assets)
    scene.geom("floor").pos[2] = -0.92
    world = scene.worldbody
    world.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        name="table",
        pos=(0.617 if grasp else -0.12, 0, -0.025),
        size=(0.6045, 1.209, 0.025),
        rgba=(0.53, 0.44, 0.36, 1),
        friction=(0.5, 0.005, 0.0001),
    )
    cube_xyz = (0.3, 0.05, CUBE_HALF_SIZE) if grasp else (-0.46, 0, CUBE_HALF_SIZE)
    cube = world.add_body(name="cube", pos=cube_xyz)
    cube.add_freejoint(name="cube")
    cube.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(CUBE_HALF_SIZE,) * 3,
        density=200 if grasp else 1000,
        rgba=(0.86, 0.28, 0.16, 1),
        friction=(0.3 if grasp else 0.5, 0.005, 0.0001),
    )
    joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    for name in joints:
        joint = scene.joint("robot/" + name)
        joint.damping[0] = 0
        joint.armature = 0.1  # kp dt^2: MuJoCo's explicit stiffness stays stable
        actuator = scene.add_actuator(
            name=name + "_drive",
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range,
            forcerange=(-100, 100),
        )
        actuator.set_to_position(kp=1000, kv=100)
    names = ("robot/Fixed_Jaw", "robot/Moving_Jaw")
    for name, sensor in zip(names, ("fixed_jaw_force", "moving_jaw_force")):
        for geom in scene.body(name).geoms:
            geom.friction[0] = 2.0
        obj = mujoco.mjtObj.mjOBJ_BODY
        mjcf_scene.build_contact_sensor(scene, sensor, (obj, name), (obj, "cube"), data=("force",), reduce="netforce")
        if grasp:
            mjcf_scene.build_contact_sensor(
                scene,
                sensor + "_table",
                (obj, name),
                (mujoco.mjtObj.mjOBJ_GEOM, "table"),
                data=("force",),
                reduce="netforce",
            )
    if pixels:
        eye = torch.tensor((0.5, 0.3, 0.35))
        R_world_camera = look_at_rotation(eye, torch.tensor((0.3, 0.0, 0.1)), torch.tensor((0.0, 0.0, 1.0)))
        world.add_camera(
            name="table_camera", pos=eye.tolist(), xyaxes=R_world_camera[:, :2].T.flatten().tolist(), fovy=52
        )
    scene.add_key(name="home", qpos=[*HOME, *cube.pos, 1, 0, 0, 0], ctrl=HOME)
    return Scene(scene, torch_stream=True, key="home", nconmax=64, njmax=256)


def reset_arm_and_cube(env: Env, mask: torch.Tensor, span: float):
    """The arm near home at rest, the cube within +-`span` m of its home in x and y, at any yaw."""
    data, robot, cube = env.sim.data.torch, env.sim.entity("robot"), env.sim.entity("cube")
    q = robot.data.default_joint_pos + 0.02 * torch.randn_like(data.ctrl)
    q = q.clamp(*robot.data.soft_joint_pos_limits.T)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
    data.ctrl.copy_(torch.where(mask[:, None], q, data.ctrl))
    data.sensordata.masked_fill_(mask[:, None], 0)
    T_world_cube = cube.data.default_root_state[:7].expand(env.num_envs, -1).clone()
    T_world_cube[:, :2] += q.new_empty((env.num_envs, 2)).uniform_(-span, span)
    yaw = q.new_empty(env.num_envs).uniform_(-math.pi, math.pi)
    T_world_cube[:, 3], T_world_cube[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
    cube.write_root_link_pose_to_sim(T_world_cube, mask)


def grasp_and_tcp(sim: Sim) -> Tuple[torch.Tensor, torch.Tensor]:
    """Whether both jaws press the cube (0.5 N) from their inner sides, and the point between their tips."""
    data, mjm = sim.data.torch, sim.mjm
    fixed, moving = mjm.body("robot/Fixed_Jaw").id, mjm.body("robot/Moving_Jaw").id
    tip_fixed, tip_moving = mjm.body("robot/Fixed_Jaw_tip").id, mjm.body("robot/Moving_Jaw_tip").id
    tcp = 0.5 * (data.xpos[:, tip_fixed] + data.xpos[:, tip_moving])
    fixed_force = -sim.get_sensor("fixed_jaw_force")
    moving_force = sim.get_sensor("moving_jaw_force")
    fixed_norm, moving_norm = fixed_force.norm(dim=1), moving_force.norm(dim=1)
    alignment = math.cos(math.radians(110))
    fixed_open = (data.xmat[:, fixed, :, 1] * fixed_force).sum(dim=1)
    moving_open = (data.xmat[:, moving, :, 1] * moving_force).sum(dim=1)
    grasped = (fixed_norm >= 0.5) & (moving_norm >= 0.5)
    grasped &= (fixed_open >= alignment * fixed_norm) & (moving_open >= alignment * moving_norm)
    return grasped, tcp


class LiftGoal(Component):
    """The cube's goal, sampled with the arm's and the cube's reset; the task's observation, reward and success.

    Args:
        tolerance: The cube's largest distance from its goal for a success (m).
        finger_joints: The robot's last joints, the fingers': the arm's are the others.
    """

    def __init__(self, env: Env, tolerance: float = 1.25 * CUBE_HALF_SIZE, finger_joints: int = 1):
        self.goal = env.sim.data.torch.qpos.new_empty((env.num_envs, 3))
        self.tolerance, self.finger_joints = tolerance, finger_joints

    def sample(self, env: Env, mask: torch.Tensor):
        """Reset the arm, respawn the cube, and sample a new goal in each selected world."""
        reset_arm_and_cube(env, mask, span=0.05)
        goal = self.goal.new_empty(self.goal.shape)
        goal[:, 0].uniform_(-0.51, -0.41)
        goal[:, 1].uniform_(-0.05, 0.05)
        goal[:, 2].uniform_(CUBE_HALF_SIZE, CUBE_HALF_SIZE + 0.08)
        self.goal.copy_(torch.where(mask[:, None], goal, self.goal))

    def grasp(self, env: Env) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Whether the jaws grasp the cube, the point between their tips and the fixed jaw's orientation."""
        grasped, tcp = grasp_and_tcp(env.sim)
        return grasped, tcp, env.sim.data.torch.xquat[:, env.sim.mjm.body("robot/Fixed_Jaw").id]

    def observation(self, env: Env) -> torch.Tensor:
        """The joints, the grasp, the gripper's point and orientation, the goal, the cube's pose and offsets."""
        grasped, tcp, q_wxyz_tcp = self.grasp(env)
        robot, cube = env.sim.entity("robot").data, env.sim.entity("cube")
        pos = cube.data.root_link_pos_w
        return mdp.pack_observation(
            env.sim.nworld,
            robot.joint_pos,
            robot.joint_vel,
            grasped,
            tcp,
            q_wxyz_tcp,
            self.goal,
            pos,
            env.sim.data.torch.xquat[:, cube.root_body],
            pos - tcp,
            self.goal - pos,
        )

    def success(self, env: Env) -> torch.Tensor:
        """The cube within `tolerance` of its goal, the arm's joints slower than 0.2 rad/s."""
        gap = (self.goal - env.sim.entity("cube").data.root_link_pos_w).norm(dim=1)
        velocity = env.sim.entity("robot").data.joint_vel[:, : -self.finger_joints]
        return (gap <= self.tolerance) & (velocity.abs().amax(dim=1) <= 0.2)

    def reward(self, env: Env) -> torch.Tensor:
        """Reach the cube, carry it to its goal in a grasp and hold the arm still there; 5 on a success."""
        grasped, tcp, _ = self.grasp(env)
        pos = env.sim.entity("cube").data.root_link_pos_w
        gap = (self.goal - pos).norm(dim=1)
        velocity = env.sim.entity("robot").data.joint_vel[:, : -self.finger_joints]
        reward = 1 - (5 * (pos - tcp).norm(dim=1)).tanh()
        reward += grasped * (2 - (5 * gap).tanh())
        reward += (gap <= self.tolerance) * (1 - (5 * velocity.norm(dim=1)).tanh())
        return torch.where(self.success(env), 5.0, reward)


class JointStep(Component):
    """Joint targets 0.05 rad (the jaw's 0.2) per unit of action from the joints, or (`from_targets`) the targets."""

    def __init__(self, env: Env, from_targets: bool = False):
        self.delta = env.sim.data.torch.qpos.new_tensor((0.05,) * 5 + (0.2,))
        self.from_targets = from_targets

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The servos' targets: `Action(JointStep.targets, device=...)`."""
        start = env.sim.data.torch.ctrl if self.from_targets else env.sim.entity("robot").data.joint_pos
        return start + self.delta * action


SO100_LIFT_CUBE = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(JointStep.targets, device="arm", clip=1.0),
    components={"action": JointStep, "goal": LiftGoal},
    observations={group: [Observation(LiftGoal.observation, pure=True)] for group in ("policy", "critic")},
    rewards={"lift": Reward(LiftGoal.reward, weight=1 / DT)},
    terminations={
        "success": Termination(LiftGoal.success),
        "timeout": Termination.after_steps(50),
    },
    resets={"sim": Reset(mdp.reset_sim), "scene": Reset(LiftGoal.sample)},
)

__all__ = ["SO100_LIFT_CUBE"]
