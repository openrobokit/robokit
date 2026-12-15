"""Open a cabinet or turn a faucet with the Franka Panda."""

import math
from dataclasses import replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene
from robokit.tasks.gripper import panda_cabinet


DT = 0.05
CABINET_HOME = (0.0, -1.1, 0.0, -2.81, 0.0, 3.037, 0.741, 0.04, 0.04)


def build_scene(task: str) -> Scene:
    """Panda's cabinet drawer (`task="drawer"`), or a cabinet door or a faucet's lever (`"door"`, `"faucet"`)."""
    if task == "drawer":
        return panda_cabinet.build_scene(timestep=DT / 5, home=CABINET_HOME)
    faucet = task == "faucet"
    panda = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH)
    base = (-0.615, 0, 0, 1, 0, 0, 0) if faucet else (0, 0, 0, 1, 0, 0, 0)
    spec = mjcf_scene.build_scene_spec([(panda, base)], timestep=DT / 5)
    spec.compiler.degree = False
    world = spec.worldbody
    box, capsule = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
    dark, metal = (0.26, 0.32, 0.37, 1), (0.62, 0.66, 0.70, 1)
    if faucet:
        spec.geom("floor").pos[2] = -0.9
        world.add_geom(type=box, pos=(-0.14, 0, -0.03), size=(0.65, 0.7, 0.03), rgba=(0.63, 0.53, 0.41, 1))
        fixture = world.add_body(name="fixture", pos=(0, 0, 0.01), mocap=True)
        fixture.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.018), size=(0.056, 0.018, 0), rgba=dark)
        fixture.add_geom(type=capsule, fromto=(0.025, 0.01, 0.035, 0.025, 0.01, 0.23), size=(0.024, 0, 0), rgba=metal)
        fixture.add_geom(type=capsule, fromto=(0.025, 0.01, 0.23, 0.11, 0.01, 0.23), size=(0.019, 0, 0), rgba=metal)
        panel = fixture.add_body(name="handle", pos=(-0.022, 0, 0.112))
        panel.add_geom(type=capsule, fromto=(0, 0, 0, -0.12, 0, 0), size=(0.012, 0, 0), rgba=metal, mass=0.28)
    else:
        for center, size in (
            ((0.77, 0, 0.42), (0.018, 0.22, 0.42)),
            ((0.63, -0.215, 0.42), (0.14, 0.017, 0.42)),
            ((0.63, 0.215, 0.42), (0.14, 0.017, 0.42)),
            ((0.63, 0, 0.2), (0.14, 0.20, 0.018)),
            ((0.63, 0, 0.71), (0.14, 0.20, 0.018)),
        ):
            world.add_geom(type=box, pos=center, size=size, rgba=dark)
        panel = world.add_body(name="handle", pos=(0.485, -0.19, 0.47))
        panel.add_geom(type=box, pos=(0, 0.187, 0), size=(0.013, 0.18, 0.212), mass=0.9, rgba=(0.42, 0.34, 0.27, 1))
        panel.add_geom(
            type=capsule, fromto=(-0.047, 0.327, -0.045, -0.047, 0.327, 0.065), size=(0.010, 0, 0), rgba=metal
        )
        for z in (-0.045, 0.065):
            panel.add_geom(type=capsule, fromto=(-0.01, 0.327, z, -0.047, 0.327, z), size=(0.010, 0, 0), rgba=metal)
    name = "lever" if faucet else "door"
    panel.add_joint(
        name=name,
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=(0, 0, 1),
        range=(0, math.pi / 2),
        damping=2.0 if faucet else 0.2,
        frictionloss=0.1 if faucet else 0.03,
    )
    joints = [spec.joint(f"panda_joint{i}") for i in range(1, 8)] + [spec.joint("panda_finger_joint1")]
    for joint in joints:
        drive = spec.add_actuator(
            name=joint.name + "_drive",
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range,
            forcerange=(-100, 100),
        )
        drive.set_to_position(kp=1000, kv=100)
    home = (
        (0.0, math.pi / 8, 0.0, -5 * math.pi / 8, 0.0, 3 * math.pi / 4, math.pi / 4, 0.04, 0.04)
        if faucet
        else CABINET_HOME
    )
    spec.add_key(name="home", qpos=[*home, 0], ctrl=home[:8])
    return Scene(spec, torch_stream=True, key="home", nconmax=64, njmax=256)


class Articulation(Component):
    """The task's robot, handle and passive joint (`drawer`, `door` or the faucet's `lever`), as the scene's MJCF names.

    Attributes:
        position: The faucet's mocap position `(num_envs, 3)`, a view into the sim's.
        quaternion: The faucet's mocap orientation `(num_envs, 4)`, a view into the sim's.
        lever: Each episode's lever position before the faucet turns `(num_envs, 3)`.
    """

    def __init__(self, env: Env):
        mjm, data, n = env.sim.mjm, env.sim.data.torch, env.num_envs
        joints = [mjm.joint(j).name for j in range(mjm.njnt)]
        self.task = "drawer" if "drawer" in joints else "door" if "door" in joints else "faucet"
        robot, tcp = ("robot", "robot/panda_hand_tcp") if self.task == "drawer" else ("panda_", "panda_hand_tcp")
        self.robot, self.handle, self.tcp = env.sim.entity(robot), mjm.body("handle").id, mjm.body(tcp).id
        offset = {"drawer": (0.0, 0.0, 0.0), "door": (-0.047, 0.327, 0.01), "faucet": (-0.06, 0.0, 0.0)}[self.task]
        self.handle_offset = data.qpos.new_tensor(offset)
        joint = mjm.joint("lever" if self.task == "faucet" else self.task)
        self.qpos_id, self.qvel_id = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.opening_direction = -1 if self.task == "drawer" else 1
        lo, hi = joint.range
        self.target = (0.9 if self.task == "faucet" else 0.75) * (hi - lo)
        self.handle_radius = math.hypot(*offset[:2]) if self.task == "door" else 1.0
        if self.task == "faucet":
            mocap = int(mjm.body_mocapid[mjm.body("fixture").id])
            self.position, self.quaternion = data.mocap_pos[:, mocap], data.mocap_quat[:, mocap]
            self.axis = data.qpos.new_tensor((0, 0, 1)).expand(n, 3)
            self.angle_span = data.qpos.new_full((n, 1), self.target)
            self.lever = data.xpos[:, self.handle].clone() + self.handle_offset

    def start(self, env: Env, mask: torch.Tensor):
        """The arm near home and, for the faucet, the fixture moved and yawed: `Reset(Articulation.start)`."""
        data, robot = env.sim.data.torch, self.robot.data
        q = robot.default_joint_pos.expand(env.num_envs, -1).clone()
        q[:, :7] += 0.02 * torch.randn_like(q[:, :7])
        q = q.clamp(*robot.soft_joint_pos_limits.T)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
        data.ctrl.copy_(torch.where(mask[:, None], q[:, :8], data.ctrl))
        if self.task == "faucet":
            start = data.qpos.new_empty((env.num_envs, 3))
            start[:, :2].uniform_(-0.05, 0.05)
            start[:, 2] = 0.01
            yaw = data.qpos.new_empty(env.num_envs).uniform_(-math.pi / 12, math.pi / 12)
            q_wxyz = data.qpos.new_zeros((env.num_envs, 4))
            q_wxyz[:, 0], q_wxyz[:, 3] = (yaw / 2).cos(), (yaw / 2).sin()
            lever = start + torch.stack((-0.082 * yaw.cos(), -0.082 * yaw.sin(), torch.full_like(yaw, 0.112)), dim=1)
            for field, value in ((self.position, start), (self.quaternion, q_wxyz), (self.lever, lever)):
                field.copy_(torch.where(mask[:, None], value, field))

    def command(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The arm's joint targets 0.1 rad per unit of action from its angles, and the gripper's."""
        q = self.robot.data.joint_pos
        return torch.cat((q[:, :7] + 0.1 * action[:, :7], 0.02 + 0.02 * action[:, 7:8]), dim=1)

    def handle_position(self, env: Env) -> torch.Tensor:
        """The point the hand grasps on the handle."""
        data = env.sim.data.torch
        return data.xpos[:, self.handle] + data.xmat[:, self.handle] @ self.handle_offset

    def state(self, env: Env) -> torch.Tensor:
        """The arm, the hand's pose and the handle's (the faucet's goal)."""
        data, robot, tcp = env.sim.data.torch, self.robot.data, self.tcp
        fields = (robot.joint_pos, robot.joint_vel, data.xpos[:, tcp], data.xquat[:, tcp])
        opening = data.qpos[:, self.qpos_id] * self.opening_direction
        if self.task == "faucet":
            return mdp.pack_observation(
                env.num_envs, *fields, self.angle_span, self.axis, self.lever, self.target - opening
            )
        handle = self.handle_position(env)
        return mdp.pack_observation(env.num_envs, *fields, handle - data.xpos[:, tcp], opening, handle)

    def score(self, env: Env) -> Tuple[torch.Tensor, torch.Tensor]:
        """Success (open past the target and still) and the reward."""
        data = env.sim.data.torch
        opened = data.qpos[:, self.qpos_id] * self.opening_direction
        target = self.target
        if self.task == "faucet":
            success = opened > target
            return success, success.float()
        speed = data.qvel[:, self.qvel_id].abs()
        enough = opened >= target
        stopped = speed * self.handle_radius <= 0.1
        if self.task == "door":
            stopped &= speed <= 1.0
        distance = (self.handle_position(env) - data.xpos[:, self.tcp]).norm(dim=1)
        approach = torch.where(opened > target * 0.001, 2.0, 1 - (5 * distance).tanh())
        progress = torch.where(enough, 3.0, 2 * opened / target)
        return enough & stopped, approach + progress

    def success(self, env: Env) -> torch.Tensor:
        """Open past the target and still."""
        return self.score(env)[0]

    def reward(self, env: Env) -> torch.Tensor:
        """Approach the handle, then open it to the target."""
        return self.score(env)[1]


PANDA_OPEN_DRAWER = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=Build(build_scene, task="drawer"),
    devices={"arm": SimDriver},
    actions=Action(Articulation.command, device="arm", clip=1.0),
    observations={group: [Observation(Articulation.state, pure=True)] for group in ("policy", "critic")},
    components={"task": Articulation},
    rewards={"task": Reward(Articulation.reward, weight=1 / DT)},
    terminations={"success": Termination(Articulation.success), "timeout": Termination.after_steps(100)},
    resets={"sim": Reset(mdp.reset_sim), "task": Reset(Articulation.start)},
)
PANDA_OPEN_DOOR = replace(PANDA_OPEN_DRAWER, scene=Build(build_scene, task="door"))
PANDA_TURN_FAUCET = replace(
    PANDA_OPEN_DRAWER,
    scene=Build(build_scene, task="faucet"),
    terminations={"success": Termination(Articulation.success), "timeout": Termination.after_steps(200)},
)

__all__ = ["PANDA_OPEN_DOOR", "PANDA_OPEN_DRAWER", "PANDA_TURN_FAUCET"]
