"""Push a tabletop box toward a target with a torque-controlled Panda and a closed Robotiq gripper."""

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.assets.robots.end_effectors import robotiq_2f85
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


DT = 0.02
HOME = (-0.183, 0.146, 0.172, -2.242, -0.079, 2.451, 0.016)
BOX_HALF_SIZE = (0.0755, 0.1148, 0.0507)


def build_scene() -> Scene:
    """Build a Panda with RoboKit's Robotiq gripper, torque actuators, floor, and a movable box."""
    robot = mjcf_scene.build_robot_spec(franka_panda.ARM_URDF_PATH, prefix="robot/")
    hand = mujoco.MjSpec.from_file(str(robotiq_2f85.URDF_PATH))
    flange = robot.body("robot/panda_link8")
    flange.add_frame(quat=(0.7071068, 0, 0, 0.7071068)).attach_body(hand.worldbody.first_body(), "robot/hand/", "")
    for body in robot.bodies:
        hand_collision = body.name.startswith("robot/hand/")
        for geom in body.geoms:
            geom.contype = 0
            geom.conaffinity = int(hand_collision and geom.group == 0)
    root = robot.body("robot/hand/robotiq_85_base_link")
    root.add_site(name="robot/gripper", size=(0.006, 0, 0), pos=(0, 0, 0.149), group=3)
    scene = mjcf_scene.build_scene_spec([(robot, (0, 0, 0, 1, 0, 0, 0))])
    scene.compiler.degree = False
    floor = scene.geom("floor")
    floor.pos[2] = BOX_HALF_SIZE[2] * -0.45
    floor.contype, floor.conaffinity = 1, 0
    floor.friction = (0.6, 0.005, 0.0001)
    wall = scene.worldbody.add_geom(
        name="wall",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0.52, 0.65, 0.01),
        pos=(0.95, 0, 0.52),
        quat=(0.7071068, 0, -0.7071068, 0),
        contype=1,
        conaffinity=0,
    )
    box = scene.worldbody.add_body(name="box", pos=(0.57, -0.025, floor.pos[2] + BOX_HALF_SIZE[2]))
    box.add_freejoint(name="box")
    box.add_geom(
        name="box_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=BOX_HALF_SIZE,
        mass=0.15,
        friction=(0.6, 0.005, 0.0001),
        contype=1,
        conaffinity=1,
        rgba=(0.80, 0.23, 0.10, 1),
    )
    for joint, effort in zip(scene.joints[:7], (87, 87, 87, 87, 12, 12, 12)):
        joint.damping = (0.08, 0, 0)
        joint.armature = 0.1
        scene.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=(-effort, effort),
            forcerange=(-effort, effort),
        )
    gripper_joints = list(scene.joints[7:-1])
    hand_home = []
    for joint in gripper_joints:
        lo, hi = joint.range
        close = 0.82 if hi > 0 else -0.82
        closed = min(hi, max(lo, close))
        hand_home.append(closed)
        hold = scene.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=joint.name)
        hold.data[0] = closed - joint.ref
    scene.add_key(name="home", qpos=[*HOME, *hand_home, *box.pos, 1, 0, 0, 0], ctrl=(0,) * 7)
    hand_object = (mujoco.mjtObj.mjOBJ_XBODY, root.name)
    wall_object = (mujoco.mjtObj.mjOBJ_GEOM, wall.name)
    mjcf_scene.build_contact_sensor(scene, "wall_hand_found", hand_object, wall_object)
    return Scene(scene, torch_stream=True, key="home", nconmax=64, njmax=192)


class Torque(Component):
    """Apply delayed torque commands from a five-sample action history."""

    def __init__(self, env: Env):
        self.scale = torch.tensor((15.0,) * 4 + (2.0,) * 3, device=env.device)
        self.history = torch.zeros((env.num_envs, 5, 7), device=env.device)
        self.rows = torch.arange(env.num_envs, device=env.device)
        self.applied = torch.zeros_like(self.history[:, 0])

    def torques(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The delayed action's torques: `Action(Torque.torques, device=...)`."""
        self.history[:, 1:] = self.history[:, :-1].clone()
        self.history[:, 0] = action
        delayed = torch.randint(1, 3, (env.num_envs,), device=env.device)
        self.applied.copy_(self.history[self.rows, delayed])
        return self.applied * self.scale

    def reset(self, mask: torch.Tensor):
        self.history.masked_fill_(mask[:, None, None], 0)
        self.applied.masked_fill_(mask[:, None], 0)


class Target(Component):
    """Sample the box position and yaw at reset and choose a separate box goal."""

    def __init__(self, env: Env, action: Torque):
        self.action = action
        self.xy = torch.tensor((0.57, -0.025), device=env.device)
        self.spawn = torch.zeros((env.num_envs, 7), device=env.device)
        self.spawn[:, 2] = env.sim.mjm.body("box").pos[2]
        self.target = self.spawn[:, :3].clone()
        self.yaw = torch.zeros(env.num_envs, device=env.device)
        self.bounds = torch.tensor((0.06, 0.15), device=env.device)
        self.zero = torch.zeros((env.num_envs, 6), device=env.device)

    def sample(self, env: Env, mask: torch.Tensor):
        """A box pose and goal in the worlds `mask` marks: `Reset(Target.sample)`."""
        rand = torch.rand((env.num_envs, 6), device=env.device)
        self.spawn[:, :2] = torch.where(mask[:, None], self.xy + (2 * rand[:, :2] - 1) * self.bounds, self.spawn[:, :2])
        box_yaw = 2 * torch.pi * rand[:, 2]
        self.spawn[:, 3] = torch.where(mask, (box_yaw / 2).cos(), self.spawn[:, 3])
        self.spawn[:, 6] = torch.where(mask, (box_yaw / 2).sin(), self.spawn[:, 6])
        box = env.sim.entity("box")
        box.write_root_link_pose_to_sim(self.spawn, mask)
        box.write_root_link_velocity_to_sim(self.zero, mask)
        self.target[:, :2] = torch.where(
            mask[:, None], self.xy + (2 * rand[:, 3:5] - 1) * (self.bounds / 3), self.target[:, :2]
        )
        self.yaw.copy_(torch.where(mask, box_yaw + rand[:, 5] * (torch.pi / 4), self.yaw))

    def state(self, env: Env) -> torch.Tensor:
        """Read the goal, selected torque, Panda joints, gripper frame, and box frame."""
        data = env.sim.data.torch
        box = env.sim.entity("box").data
        site = env.sim.mjm.site("robot/gripper").id
        yaw = self.yaw
        zero = torch.zeros_like(yaw)
        goal_heading = torch.stack((yaw.sin(), yaw.cos(), zero, zero, zero, torch.ones_like(zero)), dim=1)
        ee_matrix = quaternion_to_matrix(data.site_xquat[:, site]).flatten(1)
        box_matrix = box.body_link_mat_w[:, 0].flatten(1)
        return torch.cat(
            (
                self.target,
                goal_heading,
                self.action.applied,
                data.qpos[:, :7],
                data.qvel[:, :7],
                data.site_xpos[:, site],
                ee_matrix[:, 3:],
                box_matrix[:, 3:],
                box.root_link_pos_w,
            ),
            dim=1,
        )

    def reward(self, env: Env) -> torch.Tensor:
        """Encourage the gripper to approach the box and move it toward the target position and yaw."""
        box = env.sim.entity("box").data
        position = box.root_link_pos_w
        target_error = (self.target - position).square().sum(1)
        reach_error = (position - env.sim.data.torch.site_xpos[:, env.sim.mjm.site("robot/gripper").id]).square().sum(1)
        R_world_box = box.body_link_mat_w[:, 0]
        heading_alignment = R_world_box[:, 0, 0] * self.yaw.cos() + R_world_box[:, 1, 0] * self.yaw.sin()
        velocity = env.sim.data.torch.qvel[:, :7].square().mean(1)
        success = (target_error < 0.025**2) & (heading_alignment > 0.975)
        return (
            2 * torch.exp(-reach_error / 0.2**2)
            + (8 + 6 * heading_alignment) * torch.exp(-target_error / 0.12**2)
            + 3 * success
            - 0.03 * velocity
            - 0.1 * mdp.action_rate_l2(env)
        )


def outside_workspace(env: Env) -> torch.Tensor:
    """Stop if the gripper reaches the wall or the box escapes the work area."""
    p = env.sim.entity("box").data.root_link_pos_w
    return (
        (p[:, 0] < 0.30) | (p[:, 0] > 0.75) | (p[:, 1].abs() > 0.50) | (p[:, 2] < 0.0) | mdp.contact(env, sensor="wall")
    )


PANDA_PUSH_BOX = EnvConfig(
    num_envs=4096,
    dt=DT,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(Torque.torques, device="arm", clip=1.0),
    observations={"policy": [Observation(Target.state)], "critic": [Observation(Target.state)]},
    components={"action": Torque, "target": Target},
    rewards={"push": Reward(Target.reward, weight=1 / 17.55)},
    terminations={
        "out_of_bounds": Termination(outside_workspace),
        "diverged": Termination(mdp.diverged),
        "timeout": Termination.after_steps(750),
    },
    resets={
        "keyframe": Reset(mdp.reset_sim),
        "arm": Reset(mdp.reset_joints, offset=(0.15,) * 7 + (0,) * 6, clamp=True),
        "target": Reset(Target.sample),
    },
)


__all__ = ["PANDA_PUSH_BOX"]
