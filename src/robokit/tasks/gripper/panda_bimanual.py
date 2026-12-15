"""Cooperative tabletop manipulation with two fixed-base Franka Panda arms."""

import math
from dataclasses import replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import mjcf_scene
from robokit.tasks.gripper.panda_tabletop import (
    CUBE_HALF_SIZE,
    DT,
    PandaDriver,
    add_panda_drives,
    panda_grasped,
    reach,
    table_spec,
)


ARM_PREFIXES = ("left/", "right/")


def build_scene(stack: bool = False) -> Scene:
    """Two Pandas across the table, the cube (and with `stack` the support cube) and the goal."""
    turn = math.sqrt(0.5)
    robots = [
        (
            mjcf_scene.build_robot_spec(franka_panda.URDF_PATH, prefix=prefix),
            (0, sign * 0.75, 0, turn, 0, 0, -sign * turn),
        )
        for prefix, sign in zip(ARM_PREFIXES, (-1, 1))
    ]
    scene = table_spec(robots)
    world = scene.worldbody
    cubes = ("cube", "support") if stack else ("cube",)
    for name, y, rgba in zip(cubes, (-0.15, 0.15), ((0.82, 0.12, 0.09, 1), (0.13, 0.58, 0.29, 1))):
        body = world.add_body(name=name, pos=(0, y, CUBE_HALF_SIZE))
        body.add_freejoint(name=name)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(CUBE_HALF_SIZE,) * 3, rgba=rgba, density=1000)
    goal = world.add_body(name="goal", pos=(0, 0, 0.001), mocap=True)
    if stack:
        goal.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=(0.06, 0.001, 0),
            rgba=(0.24, 0.65, 0.34, 1),
            contype=0,
            conaffinity=0,
        )
    for prefix in ARM_PREFIXES:
        add_panda_drives(scene, prefix)
        for finger in ("left", "right"):
            name = f"{prefix}panda_{finger}finger"
            for geom in scene.body(name).geoms:
                geom.friction[0] = 2
            if prefix == "left/" and not stack:
                continue
            target = "support" if prefix == "right/" and stack else "cube"
            mjcf_scene.build_contact_sensor(
                scene,
                f"{prefix}{finger}_force",
                (mujoco.mjtObj.mjOBJ_BODY, name),
                (mujoco.mjtObj.mjOBJ_BODY, target),
                data=("force",),
                reduce="netforce",
            )
    home = (0, math.pi / 8, 0, -5 * math.pi / 8, 0, 3 * math.pi / 4, math.pi / 4, 0.04, 0.04)
    scene.add_key(
        name="home",
        qpos=[*(home * 2), *(v for name in cubes for v in (*scene.body(name).pos, 1, 0, 0, 0))],
        ctrl=home * 2,
    )
    return Scene(scene, torch_stream=True, key="home", nconmax=128, njmax=512)


def _action(env: Env, action: torch.Tensor) -> torch.Tensor:
    q = env.sim.data.torch.qpos[:, :18].reshape(env.num_envs, 2, 9)
    commands = action.reshape(env.num_envs, 2, 8)
    return torch.cat((q[..., :7] + 0.1 * commands[..., :7], 0.015 + 0.025 * commands[..., 7:]), dim=2).flatten(1)


class Bimanual(Component):
    """The task's constants, goal and the left arm's randomized start (its rest target in a handoff); its scores."""

    def __init__(self, env: Env):
        mjm, data = env.sim.mjm, env.sim.data.torch
        q = data.qpos
        self.stack = any(mjm.body(i).name == "support" for i in range(mjm.nbody))
        """Whether the task stacks the cube on a support cube (else the right arm takes it from the left)."""
        self.goal = data.mocap_pos[:, int(mjm.body("goal").mocapid[0])]
        """The goal body's position `(num_envs, 3)`, a view of `mocap_pos`."""
        self.tcp = [mjm.body(prefix + "panda_hand_tcp").id for prefix in ARM_PREFIXES]
        self.fingers = [
            tuple(mjm.body(f"{prefix}panda_{side}finger").id for side in ("left", "right")) for prefix in ARM_PREFIXES
        ]
        self.home = q.new_tensor(mjm.key("home").qpos[:9])
        self.push_offset = q.new_tensor((0, CUBE_HALF_SIZE + 0.005, 0))
        self.stack_offset = q.new_tensor((0, 0, 2 * CUBE_HALF_SIZE))
        self.start = q[:, :9].clone()
        """The left arm's randomized start."""

    def place(self, env: Env, mask: torch.Tensor):
        """The arms near home (the left one's rest target), the cubes and goal at random, in the worlds `mask` marks."""
        data, n = env.sim.data.torch, env.num_envs
        home = self.home.expand(n, -1).clone()
        home[:, :7] += 0.02 * torch.randn_like(home[:, :7])
        q = home.repeat(1, 2)
        data.qpos[:, :18].copy_(torch.where(mask[:, None], q, data.qpos[:, :18]))
        data.ctrl.copy_(torch.where(mask[:, None], q, data.ctrl))
        data.sensordata.masked_fill_(mask[:, None], 0)
        self.start.copy_(torch.where(mask[:, None], home, self.start))
        for name, sign in (("cube", -1), ("support", 1))[: 2 if self.stack else 1]:
            cube = env.sim.entity(name)
            start = cube.data.default_root_state[:7].expand(n, -1).clone()
            start[:, 0].uniform_(-0.05, 0.05)
            start[:, 1].uniform_(0.1, 0.2).mul_(sign)
            yaw = start.new_empty(n).uniform_(-math.pi, math.pi) / 2
            start[:, 3], start[:, 6] = yaw.cos(), yaw.sin()
            cube.write_root_link_pose_to_sim(start, mask)
        goal = home.new_empty((n, 3))
        goal[:, 0].uniform_(-0.05, 0.05)
        if self.stack:
            goal[:, 1], goal[:, 2] = -0.1, 0.001
        else:
            goal[:, 1].uniform_(0.1, 0.2)
            goal[:, 2].uniform_(CUBE_HALF_SIZE, CUBE_HALF_SIZE + 0.3)
        self.goal.copy_(torch.where(mask[:, None], goal, self.goal))

    def state(self, env: Env) -> torch.Tensor:
        """Both arms, both hands, the cubes and the goal, as a flat observation."""
        data, (left, right) = env.sim.data.torch, self.tcp
        cube = env.sim.entity("cube")
        pos, goal = cube.data.root_link_pos_w, self.goal
        fields = [
            data.qpos[:, :9],
            data.qvel[:, :9],
            data.qpos[:, 9:18],
            data.qvel[:, 9:18],
            data.xpos[:, left],
            data.xquat[:, left],
            data.xpos[:, right],
            data.xquat[:, right],
        ]
        if self.stack:
            support = env.sim.entity("support")
            bottom = support.data.root_link_pos_w
            fields.extend((goal, pos, data.xquat[:, cube.root_body], bottom, data.xquat[:, support.root_body]))
            fields.extend((pos - data.xpos[:, left], bottom - data.xpos[:, right], bottom - pos))
        else:
            fields.extend(
                (pos, data.xquat[:, cube.root_body], pos - data.xpos[:, left], pos - data.xpos[:, right], goal - pos)
            )
        return mdp.pack_observation(env.num_envs, *fields)

    def outcomes(self, env: Env) -> Tuple[torch.Tensor, torch.Tensor]:
        """Each world's success and dense reward."""
        data, (left_id, right_id) = env.sim.data.torch, self.tcp
        left, right = data.xpos[:, left_id], data.xpos[:, right_id]
        pos, goal = env.sim.entity("cube").data.root_link_pos_w, self.goal
        left_fingers, right_fingers = self.fingers
        angle = math.cos(math.radians(85))
        held_right = panda_grasped(
            env.sim, right_fingers[0], right_fingers[1], "right/left_force", "right/right_force", angle
        )
        reach_left = reach((pos - left).norm(dim=1))
        if self.stack:
            held_left = panda_grasped(
                env.sim, left_fingers[0], left_fingers[1], "left/left_force", "left/right_force", angle
            )
            bottom = env.sim.entity("support").data.root_link_pos_w
            toward_goal = (bottom[:, :2] - goal[:, :2]).norm(dim=1)
            bottom_placed = toward_goal < 0.06
            offset = pos - bottom - self.stack_offset
            top_placed = (offset[:, 2].abs() <= 0.005) & (
                offset[:, :2].norm(dim=1) <= math.sqrt(2) * CUBE_HALF_SIZE + 0.005
            )
            reached = 0.25 * (reach_left + reach((bottom + self.push_offset - right).norm(dim=1)))
            transport = 2 + 0.5 * (1 + reach(toward_goal))
            stack = 4 + 2 * reach(offset.norm(dim=1)) + reach((right[:, 1] - 0.2).abs())
            opening_left = torch.where(held_left, data.qpos[:, 7:9].sum(dim=1) / 0.08, 1)
            opening_right = torch.where(held_right, data.qpos[:, 16:18].sum(dim=1) / 0.08, 1)
            release = 8 + (opening_left + opening_right) / 2
            reward = torch.where(held_left, torch.where(bottom_placed, stack, transport), reached)
            placed = top_placed & bottom_placed
            success = placed & ~held_left & ~held_right
            return success, torch.where(success, 10, torch.where(placed, release, reward))

        toward_right = reach((0.05 - pos[:, 1]).clamp_min(0))
        push = 0.5 * (reach_left + toward_right)
        tips = data.xpos[:, right_fingers[0]] - data.xpos[:, right_fingers[1]]
        open_hand = 0.5 * (reach(tips[:, 2].abs()) + reach((tips.norm(dim=1) - 0.07).abs()))
        approach = 2 + reach((pos - right).norm(dim=1)) + open_hand + reach((left[:, 1] + 0.2).abs())
        right_gap = (goal - right).norm(dim=1)
        left_rest = 1 - (data.qpos[:, :9] - self.start).norm(dim=1).tanh()
        carry = 2 * reach(right_gap) + left_rest
        reward = torch.where(pos[:, 1] >= 0, approach, push)
        reward = torch.where(held_right, torch.where(right_gap < 0.25, 12 + 2 * carry, 8 + carry), reward)
        placed = (goal - pos).norm(dim=1) <= 0.025
        speed = data.qvel[:, 9:16]
        success = placed & (speed.abs().amax(dim=1) <= 0.2)
        rest = 0.5 * (reach(data.qvel[:, :7].norm(dim=1)) + reach(speed.norm(dim=1)))
        return success, torch.where(success, 21, torch.where(placed, 19 + rest, reward))

    def success(self, env: Env) -> torch.Tensor:
        """Whether each world completed the task."""
        return self.outcomes(env)[0]

    def reward(self, env: Env) -> torch.Tensor:
        """Each world's dense reward."""
        return self.outcomes(env)[1]


PANDA_HANDOFF_CUBE = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arms": PandaDriver},
    components={"table": Bimanual},
    actions=Action(_action, device="arms", clip=1.0),
    observations={group: [Observation(Bimanual.state, pure=True)] for group in ("policy", "critic")},
    rewards={"task": Reward(Bimanual.reward, weight=1 / DT)},
    terminations={"success": Termination(Bimanual.success), "timeout": Termination.after_steps(100)},
    resets={"sim": Reset(mdp.reset_sim), "table": Reset(Bimanual.place)},
)
PANDA_COOPERATIVE_STACK = replace(PANDA_HANDOFF_CUBE, scene=Build(build_scene, stack=True))

__all__ = ["PANDA_COOPERATIVE_STACK", "PANDA_HANDOFF_CUBE"]
