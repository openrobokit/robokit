"""Push a T-shaped block into a planar target using a fixed Panda tool."""

import math
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene
from robokit.tasks.gripper.panda_tabletop import DT, add_panda_drives, table_spec


TARGET_X, TARGET_Y, TARGET_YAW = -0.156, -0.1, -math.pi / 3
TEE_SECTIONS = ((-0.0375, 0.1, 0.025), (0.0625, 0.025, 0.075))


def build_scene() -> Scene:
    """The Panda with a pusher at its table, the T block and its target outline."""
    panda = mjcf_scene.build_robot_spec(franka_panda.ARM_URDF_PATH)
    flange = panda.body("panda_link8")
    flange.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.028), size=(0.031, 0.028, 0), density=300)
    flange.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=(0, 0, 0.1),
        size=(0.008, 0.05, 0),
        density=1200,
        rgba=(0.13, 0.18, 0.24, 1),
    )
    flange.add_body(name="pusher_tip", pos=(0, 0, 0.15), quat=(math.cos(math.pi / 8), 0, 0, -math.sin(math.pi / 8)))
    scene = table_spec([(panda, (-0.615, 0, 0, 1, 0, 0, 0))])
    scene.geom("table").rgba[:] = (0.88, 0.88, 0.86, 1)
    world = scene.worldbody
    tee = world.add_body(name="tee", pos=(-0.156, 0, 0.021))
    tee.add_freejoint(name="tee")
    target = world.add_body(
        name="target", pos=(TARGET_X, TARGET_Y, 0.001), quat=(math.cos(TARGET_YAW / 2), 0, 0, math.sin(TARGET_YAW / 2))
    )
    box = mujoco.mjtGeom.mjGEOM_BOX
    for y, hx, hy in TEE_SECTIONS:
        tee.add_geom(
            type=box,
            pos=(0, y, 0),
            size=(hx, hy, 0.02),
            density=0.8 / 0.0007,
            friction=(3, 0.005, 0.0001),
            rgba=(0.78, 0.25, 0.11, 1),
        )
        target.add_geom(
            type=box, pos=(0, y, 0), size=(hx, hy, 0.0001), contype=0, conaffinity=0, rgba=(0.37, 0.52, 0.58, 1)
        )
    add_panda_drives(scene, fingers=False)
    home = (0.662, 0.212, 0.086, -2.685, -0.115, 2.898, 1.673)
    scene.add_key(name="home", qpos=[*home, *tee.pos, 1, 0, 0, 0], ctrl=home)
    return Scene(scene, torch_stream=True, key="home", nconmax=64, njmax=256)


def _action(env: Env, action: torch.Tensor) -> torch.Tensor:
    return env.sim.data.torch.qpos[:, :7] + 0.1 * action


class Tee(Component):
    """The target's pose and the grid of points that covers it; the T block's resets, state and scores."""

    def __init__(self, env: Env):
        q = env.sim.data.torch.qpos
        self.goal = goal = q.new_tensor((TARGET_X, TARGET_Y, 0.001))
        """The target's position."""
        self.target_quat = q.new_tensor((math.cos(TARGET_YAW / 2), 0, 0, math.sin(TARGET_YAW / 2)))
        sections = []
        for center, hx, hy in TEE_SECTIONS:
            x = torch.arange(round(400 * hx), device=q.device) * 0.005 + (0.0025 - hx)
            y = torch.arange(round(400 * hy), device=q.device) * 0.005 + (center + 0.0025 - hy)
            sections.append(torch.cartesian_prod(x, y))
        c, s = math.cos(TARGET_YAW), math.sin(TARGET_YAW)
        self.targets_world = torch.cat(sections) @ q.new_tensor(((c, s), (-s, c))) + goal[:2]
        """A 5 mm grid over the target, in the world."""
        self.home = q.new_tensor(env.sim.mjm.key("home").qpos[:7])

    def place(self, env: Env, mask: torch.Tensor):
        """The arm near home and the T block at random in the worlds `mask` marks."""
        data, n = env.sim.data.torch, env.num_envs
        q = self.home.expand(n, -1).clone() + 0.02 * torch.randn_like(data.ctrl)
        data.qpos[:, :7].copy_(torch.where(mask[:, None], q, data.qpos[:, :7]))
        data.ctrl.copy_(torch.where(mask[:, None], q, data.ctrl))
        tee = env.sim.entity("tee")
        T_world_tee = tee.data.default_root_state[:7].expand(n, -1).clone()
        T_world_tee[:, 0].uniform_(TARGET_X - 0.1, TARGET_X + 0.1)
        T_world_tee[:, 1].uniform_(TARGET_Y - 0.1, TARGET_Y + 0.2)
        yaw = q.new_empty(n).uniform_(-math.pi / 2, math.pi / 2)
        T_world_tee[:, 3], T_world_tee[:, 6] = yaw.cos(), yaw.sin()
        tee.write_root_link_pose_to_sim(T_world_tee, mask)

    def state(self, env: Env) -> torch.Tensor:
        """The arm, the pusher, the target and the T block, as a flat observation."""
        data, tcp, tee = env.sim.data.torch, env.sim.mjm.body("pusher_tip").id, env.sim.entity("tee")
        return mdp.pack_observation(
            env.num_envs,
            data.qpos[:, :7],
            data.qvel[:, :7],
            data.xpos[:, tcp],
            data.xquat[:, tcp],
            self.goal.expand(env.num_envs, -1),
            tee.data.root_link_pos_w,
            data.xquat[:, tee.root_body],
        )

    def outcomes(self, env: Env) -> Tuple[torch.Tensor, torch.Tensor]:
        """Each world's success (the block covers 90% of the target) and dense reward."""
        data, tee = env.sim.data.torch, env.sim.entity("tee")
        pos = tee.data.root_link_pos_w
        R_world_tee = data.xmat[:, tee.root_body]
        yaw = torch.atan2(R_world_tee[:, 1, 0], R_world_tee[:, 0, 0])
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        delta = self.targets_world[None] - pos[:, None, :2]
        x, y = delta.unbind(dim=2)
        local_x, local_y = c * x + s * y, -s * x + c * y
        base = (local_x.abs() <= 0.1) & ((local_y + 0.0375).abs() <= 0.025)
        stem = (local_x.abs() <= 0.025) & ((local_y - 0.0625).abs() <= 0.075)
        success = (base | stem).float().mean(dim=1) >= 0.9
        rotation = ((yaw - TARGET_YAW).cos() + 1) / 2
        translation = 1 - (5 * (pos[:, :2] - self.goal[:2]).norm(dim=1)).tanh()
        approach = 1 - (5 * (pos - data.xpos[:, env.sim.mjm.body("pusher_tip").id]).norm(dim=1)).tanh()
        reward = 0.5 * (rotation.square() + translation.square()) + 0.05 * approach.sqrt()
        return success, torch.where(success, 3, reward)

    def success(self, env: Env) -> torch.Tensor:
        """Whether the block covers 90% of the target."""
        return self.outcomes(env)[0]

    def reward(self, env: Env) -> torch.Tensor:
        """Each world's dense reward."""
        return self.outcomes(env)[1]


PANDA_PUSH_TEE = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(_action, device="arm", clip=1.0),
    components={"tee": Tee},
    observations={group: [Observation(Tee.state, pure=True)] for group in ("policy", "critic")},
    rewards={"task": Reward(Tee.reward, weight=1 / DT)},
    terminations={"success": Termination(Tee.success), "timeout": Termination.after_steps(100)},
    resets={"sim": Reset(mdp.reset_sim), "table": Reset(Tee.place)},
)

__all__ = ["PANDA_PUSH_TEE"]
