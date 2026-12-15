"""Two fixed Shadow hands throw a ball back and forth between their palms."""

from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, build_sim, mjcf_scene
from robokit.tasks.dex.hand_reorient import (
    actuator_coordinates,
    build_shadow_hand,
    hand_proprioception,
    sample_rotation,
)
from robokit.xform.warp.torch_wrappers import quaternion_invert, quaternion_multiply


def build_scene() -> Scene:
    """Place two of RoboKit's Shadow hands along a shared axis with a ball and a goal marker."""
    scene = mjcf_scene.build_scene_spec(timestep=1 / 240)
    scene.option.iterations = 16
    scene.option.impratio = 10.0
    scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    for side, y, q_wxyz in (("right", 0, (1, 0, 0, 0)), ("left", -1, (0, 0, 0, 1))):
        frame = scene.worldbody.add_frame(pos=(0, y, -0.02), quat=q_wxyz)
        scene.attach(build_shadow_hand(), prefix=f"{side}/", frame=frame)
    world = scene.worldbody
    ball = world.add_body(name="ball", pos=(0, -0.36, 0.54))
    ball.add_freejoint(name="ball")
    ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.0335, 0, 0), density=500.0,
                  rgba=(0.65, 0.88, 0.20, 1), friction=(0.7, 0.01, 0.0001))  # fmt: skip
    target = world.add_body(name="target", mocap=True, pos=(0, -0.64, 0.54))
    target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.0335, 0, 0), rgba=(0.45, 0.52, 0.9, 0.35),
                    contype=0, conaffinity=0)  # fmt: skip

    model = scene.compile()
    ctrl = build_sim(model, "mujoco", 1, cpu_state=True).data.actuator_length.numpy()[0]  # held at the default pose
    return Scene(model, data={"ctrl": ctrl}, step_refresh=True, njmax=176)


class PassBall(Component):
    """Alternate the receiving hand after a cumulative 20 steps near it."""

    def __init__(self, env: Env, uniform_rotations: bool = False):
        self.uniform_rotations = uniform_rotations
        model, data = env.sim.mjm, env.sim.data.torch
        self.hands = {side: env.sim.entity(f"{side}/rh_") for side in ("right", "left")}
        self.tips, self.tip_roots = {}, {}
        for side in ("right", "left"):
            ids = [model.body(f"{side}/rh_{finger}distal").id for finger in ("ff", "mf", "rf", "lf", "th")]
            self.tips[side] = torch.tensor(ids, device=data.qpos.device)
            self.tip_roots[side] = torch.as_tensor(model.body_rootid[ids], device=data.qpos.device)
        self.ctrl_limits = data.ctrl.new_tensor(model.actuator_ctrlrange)
        joint_ids = self.hands["right"].joint_ids + self.hands["left"].joint_ids
        self.length_from_joint = data.qpos.new_tensor(actuator_coordinates(model, joint_ids))
        """Each drive's target per joint angle of both hands."""
        self.hold_positions = data.qpos.new_tensor(((0, -0.36, 0.54), (0, -0.64, 0.54)))
        """The ball's place at the right hand and at the left."""
        self.left = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.steps_near = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.passed, self.fallen = torch.zeros_like(self.left), torch.zeros_like(self.left)
        self.value = data.qpos.new_zeros(env.num_envs)

    def initialize(self, env: Env, mask: torch.Tensor):
        """Return both hands near home and start the ball at either hand."""
        mdp.reset_sim(env, mask)
        data = env.sim.data.torch
        joint_pos = []
        for hand in self.hands.values():
            home = hand.data.default_joint_pos
            low, high = hand.data.soft_joint_pos_limits.unbind(1)
            q = home + 0.2 * (torch.rand_like(hand.data.joint_pos) * (high - low) + low - home)
            hand.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
            joint_pos.append(q)
        ctrl = torch.cat(joint_pos, 1) @ self.length_from_joint.T
        data.ctrl.copy_(torch.where(mask[:, None], ctrl, data.ctrl))
        self.left.copy_(torch.where(mask, torch.rand_like(self.value) < 0.5, self.left))
        right, left = self.hold_positions
        pos = torch.where(self.left[:, None], left, right)
        data.mocap_pos[:, 0].copy_(torch.where(mask[:, None], pos, data.mocap_pos[:, 0]))
        quat = data.mocap_quat[:, 0]
        quat.copy_(torch.where(mask[:, None], sample_rotation(quat, self.uniform_rotations), quat))
        spawn = torch.where(self.left[:, None], right, left) + 0.02 * torch.rand_like(pos) - 0.01
        ball = env.sim.entity("ball")
        ball.write_root_link_pose_to_sim(torch.cat((spawn, sample_rotation(quat, self.uniform_rotations)), 1), mask)
        ball.write_root_link_velocity_to_sim(torch.zeros_like(data.qvel[:, :6]), mask)
        self.steps_near.masked_fill_(mask, 0)
        self.passed.masked_fill_(mask, False)
        self.fallen.masked_fill_(mask, False)
        self.value.masked_fill_(mask, 0)

    def step(self, env: Env):
        """Score distance at the current destination before any transfer changes it."""
        data = env.sim.data.torch
        pos = env.sim.entity("ball").data.root_link_pos_w
        distance = (data.mocap_pos[:, 0] - pos).norm(dim=1)
        self.fallen.copy_((pos[:, 2] <= 0.24) | mdp.diverged(env))
        self.value.copy_(4 * torch.exp(-20 * distance))
        self.steps_near.add_(distance < 0.1)
        self.passed.copy_(self.steps_near >= 20)
        self.steps_near.masked_fill_(self.passed, 0)
        self.left.logical_xor_(self.passed)
        right, left = self.hold_positions
        data.mocap_pos[:, 0].copy_(torch.where(self.left[:, None], left, right))

    def reward(self, env: Env) -> torch.Tensor:
        """The ball transfer score for the current control."""
        return self.value

    def failed(self, env: Env) -> torch.Tensor:
        """Whether the task ended early."""
        return self.fallen

    def joint_targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Scale normalized commands to the joints' or tendons' position limits."""
        low, high = self.ctrl_limits.unbind(1)
        return torch.lerp(low, high, 0.5 * (action + 1.0))

    def observe(self, env: Env) -> torch.Tensor:
        """Both hands' proprioception, with the ball and destination in between."""
        data, ball = env.sim.data.torch, env.sim.entity("ball")
        T_world_ball = torch.cat((ball.data.root_link_pos_w, data.xquat[:, ball.root_body]), 1)
        linear, angular = ball.data.root_link_vel_w.split(3, dim=1)
        goal = data.mocap_quat[:, 0]
        error = quaternion_multiply(T_world_ball[:, 3:], quaternion_invert(goal))
        shared = torch.cat((T_world_ball, linear, 0.2 * angular, data.mocap_pos[:, 0], goal, error), 1)
        right = hand_proprioception(env, self.hands["right"], self.tips["right"], self.tip_roots["right"])
        left = hand_proprioception(env, self.hands["left"], self.tips["left"], self.tip_roots["left"])
        return mdp.pack_observation(env.num_envs, *right, env.action[:, :20], shared, *left, env.action[:, 20:])


SHADOW_HANDOVER = EnvConfig(
    num_envs=2048,
    dt=1 / 60,
    scene=build_scene,
    devices={"hand": MotorDriver},
    actions=Action(PassBall.joint_targets, clip=1, device="hand"),
    observations={"policy": [Observation(PassBall.observe, pure=True)]},
    rewards={"pass": Reward(PassBall.reward, weight=60.0)},
    terminations={"fell": Termination(PassBall.failed), "timeout": Termination.after_steps(450)},
    components={"pass": PassBall},
    resets={"pass": Reset(PassBall.initialize)},
)
SHADOW_HANDOVER_UNIFORM = replace(
    SHADOW_HANDOVER,
    rewards={"pass": Reward(PassBall.reward, weight=1.0)},
    components={"pass": Use(PassBall, uniform_rotations=True)},
)


__all__ = ["SHADOW_HANDOVER", "SHADOW_HANDOVER_UNIFORM"]
