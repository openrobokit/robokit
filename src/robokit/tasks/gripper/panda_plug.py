"""Place a two-prong plug into a raised socket with a Franka Panda."""

import math

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import mjcf_scene
from robokit.tasks.gripper.panda_tabletop import DT, PandaDriver, add_panda_drives, joint_targets, table_spec


def build_scene() -> Scene:
    """The Panda at its table, the plug on it and the raised socket (a mocap body)."""
    panda = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH)
    scene = table_spec([(panda, (-0.615, 0, 0, 1, 0, 0, 0))])
    world = scene.worldbody
    plug = world.add_body(name="plug", pos=(-0.08, 0, 0.012))
    plug.add_freejoint(name="plug")
    box = mujoco.mjtGeom.mjGEOM_BOX
    plug.add_geom(type=box, pos=(-0.02, 0, 0), size=(0.02, 0.015, 0.012), rgba=(0.18, 0.2, 0.22, 1), density=1000)
    for y in (-0.007, 0.007):
        plug.add_geom(
            type=box, pos=(0.008, y, 0), size=(0.008, 0.00075, 0.0032), rgba=(0.75, 0.77, 0.78, 1), density=1000
        )
    socket = world.add_body(name="socket", pos=(0.05, 0, 0.1), mocap=True)
    color = (0.33, 0.57, 0.72, 1)
    width, height = 0.00125, 0.0037
    for low, high in ((-0.05, -0.007 - width), (-0.007 + width, 0.007 - width), (0.007 + width, 0.05)):
        socket.add_geom(type=box, pos=(-0.01, (low + high) / 2, 0), size=(0.01, (high - low) / 2, height), rgba=color)
    for side in (-1, 1):
        socket.add_geom(
            type=box,
            pos=(-0.01, 0, side * (0.05 + height) / 2),
            size=(0.01, 0.05, (0.05 - height) / 2),
            rgba=color,
        )
    for finger in ("left", "right"):
        for geom in scene.body(f"panda_{finger}finger").geoms:
            geom.friction[0] = 2
    add_panda_drives(scene)
    home = (0, math.pi / 8, 0, -5 * math.pi / 8, 0, 3 * math.pi / 4, math.pi / 4, 0.04, 0.04)
    scene.add_key(name="home", qpos=[*home, *plug.pos, 1, 0, 0, 0], ctrl=home)
    return Scene(scene, torch_stream=True, key="home", nconmax=64, njmax=256)


class PlugTarget(Component):
    """The socket's pose (views of `mocap_pos` and `mocap_quat`) and the plug's alignment target for it."""

    def __init__(self, env: Env):
        mjm, data = env.sim.mjm, env.sim.data.torch
        i = int(mjm.body("socket").mocapid[0])
        self.socket_pos, self.socket_quat = data.mocap_pos[:, i], data.mocap_quat[:, i]
        self.home = data.qpos.new_tensor(mjm.key("home").qpos[:9])
        self.q_wxyz = self.socket_quat.clone()
        """The plug's target orientation."""

    def place(self, env: Env, mask: torch.Tensor):
        """The arm near home, and the plug and the socket at random, in the worlds `mask` marks."""
        data, n = env.sim.data.torch, env.num_envs
        q = self.home.expand(n, -1).clone()
        q[:, :7] += 0.02 * torch.randn_like(q[:, :7])
        data.qpos[:, :9].copy_(torch.where(mask[:, None], q, data.qpos[:, :9]))
        data.ctrl.copy_(torch.where(mask[:, None], q, data.ctrl))
        plug = env.sim.entity("plug")
        T_world_plug = plug.data.default_root_state[:7].expand(n, -1).clone()
        T_world_plug[:, 0].uniform_(-0.1, -0.026)
        T_world_plug[:, 1].uniform_(-0.2, 0.2)
        yaw = q.new_empty(n).uniform_(-math.pi / 6, math.pi / 6)
        T_world_plug[:, 3], T_world_plug[:, 6] = yaw.cos(), yaw.sin()
        plug.write_root_link_pose_to_sim(T_world_plug, mask)
        p = q.new_full((n, 3), 0.1)
        p[:, 0].uniform_(0.01, 0.1)
        p[:, 1].uniform_(-0.1, 0.1)
        yaw = q.new_empty(n).uniform_(7 * math.pi / 16, 9 * math.pi / 16)
        q_wxyz = q.new_zeros((n, 4))
        q_wxyz[:, 0], q_wxyz[:, 3] = yaw.cos(), yaw.sin()
        target = torch.stack((-q_wxyz[:, 3], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 0]), dim=1)
        for field, value in ((self.socket_pos, p), (self.socket_quat, q_wxyz), (self.q_wxyz, target)):
            field.copy_(torch.where(mask[:, None], value, field))

    def state(self, env: Env) -> torch.Tensor:
        """The arm, the hand, the plug, the socket and the target orientation, as a flat observation."""
        data, tcp = env.sim.data.torch, env.sim.mjm.body("panda_hand_tcp").id
        robot, plug = env.sim.entity("panda_").data, env.sim.entity("plug")
        return mdp.pack_observation(
            env.num_envs,
            robot.joint_pos,
            robot.joint_vel,
            data.xpos[:, tcp],
            data.xquat[:, tcp],
            plug.data.root_link_pos_w,
            data.xquat[:, plug.root_body],
            self.socket_pos,
            self.socket_quat,
            self.socket_pos,
            self.q_wxyz,
        )

    def success(self, env: Env) -> torch.Tensor:
        """Whether the plug sits within 5 mm of the socket and 0.1 rad of the target orientation."""
        plug = env.sim.entity("plug")
        gap = (plug.data.root_link_pos_w - self.socket_pos).norm(dim=1)
        q_wxyz = env.sim.data.torch.xquat[:, plug.root_body]
        aligned = (q_wxyz * self.q_wxyz).sum(dim=1).abs() >= math.cos(0.1)
        return (gap <= 0.005) & aligned


PANDA_PLUG = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arm": PandaDriver},
    components={"target": PlugTarget},
    actions=Action(joint_targets, device="arm", clip=1.0),
    observations={group: [Observation(PlugTarget.state, pure=True)] for group in ("policy", "critic")},
    rewards={"task": Reward(PlugTarget.success, weight=1 / DT)},
    terminations={"success": Termination(PlugTarget.success), "timeout": Termination.after_steps(200)},
    resets={"sim": Reset(mdp.reset_sim), "table": Reset(PlugTarget.place)},
)

__all__ = ["PANDA_PLUG"]
