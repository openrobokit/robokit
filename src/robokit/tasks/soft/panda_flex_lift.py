"""Franka Panda picks up a deformable beam, cloth or cable and moves it to a target."""

from dataclasses import replace
from typing import Literal

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import MotorDriver, mjcf_scene


def build_scene(object_shape: Literal["beam", "cloth", "cable"] = "beam") -> Scene:
    """Build a Panda, a tabletop, and a deformable object from a regular node grid."""
    robot_spec = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH)
    for geom in robot_spec.geoms:
        geom.contype = geom.conaffinity = 0
    for side in ("left", "right"):
        pad = robot_spec.body(f"panda_{side}finger").geoms[3]
        pad.conaffinity = 1
        pad.friction = (1.0, 0.02, 0.001)
    robot_spec.body("panda_link7").add_site(name="gripper", pos=(0, 0, 0.207))
    scene = mjcf_scene.build_scene_spec([(robot_spec, (0, 0, 0, 1, 0, 0, 0))], floor=False)
    scene.option.timestep = 1 / 240
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    scene.option.iterations, scene.option.ls_iterations = 12, 8
    for joint in scene.joints:
        joint.armature = 0.1
    for i, (kp, kv, effort, armature) in enumerate(
        [(600, 50, 87, 0.6057)] * 2 + [(600, 50, 87, 0.4625)] * 2
        + [(250, 30, 12, 0.2055), (150, 25, 12, 0.2055), (50, 15, 12, 0.2055)]
    ):  # fmt: skip
        joint = scene.joint(f"panda_joint{i + 1}")
        joint.armature = armature
        actuator = scene.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                      ctrlrange=joint.range, forcerange=(-effort, effort))  # fmt: skip
        actuator.set_to_position(kp=kp, kv=kv)
    gripper = scene.add_actuator(name="gripper", target="panda_finger_joint1", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                 ctrlrange=(0.0, 0.04), forcerange=(-500.0, 500.0))  # fmt: skip
    gripper.set_to_position(kp=1000.0, kv=100.0)
    mimic = scene.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="panda_finger_joint2", name2="panda_finger_joint1")
    mimic.data[:5] = (0, 1, 0, 0, 0)
    world = scene.worldbody
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.65, 0.45, 0.525),
                   pos=(0.5, 0.0, -0.525), rgba=(0.52, 0.37, 0.28, 1))  # fmt: skip
    marker = world.add_body(name="goal", mocap=True)
    marker.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.012, 0, 0), rgba=(0.2, 0.9, 0.45, 0.6),
                    contype=0, conaffinity=0)  # fmt: skip
    world.add_light(pos=(0.3, -0.35, 1.4), dir=(0.15, 0.3, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_camera(name="table", pos=(0.85, -0.55, 0.42), quat=(0.7720, 0.5080, 0.2114, 0.318), fovy=45)
    if object_shape == "cloth":
        for name, y in (("support_left", -0.02), ("support_right", 0.02)):
            support = world.add_body(name=name, mocap=True, pos=(0.4, y, 0.075))
            support.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.05, 0.01, 0.075), rgba=(0.2, 0.24, 0.28, 1))
        flex = world.make_flex(name="object", type="grid", dim=2, count=(7, 7, 1), spacing=(0.2 / 6,) * 3,
                               pos=(0.4, 0, 0.154), mass=0.04, radius=0.002)  # fmt: skip
        flex.young, flex.poisson, flex.damping, flex.thickness, flex.elastic2d = 500, 0.3, 0.03, 0.001, 1
        flex.rgba = (0.17, 0.52, 0.85, 1)
    elif object_shape == "cable":
        flex = world.make_flex(name="object", type="grid", dim=1, count=(13, 1, 1), spacing=(0.03,) * 3,
                               pos=(0.5, 0, 0.011), mass=0.028, radius=0.005, equality=1)  # fmt: skip
        flex.rgba = (0.90, 0.43, 0.14, 1)
    else:
        flex = world.make_flex(name="object", type="grid", dim=3, count=(7, 2, 2), spacing=(0.05, 0.04, 0.04),
                               pos=(0.5, 0, 0.05), mass=0.48, radius=0.0025)  # fmt: skip
        flex.young, flex.poisson, flex.damping = 2e5, 0.3, 0.03
        flex.rgba = (0.48, 0.36, 0.78, 1)
    flex.selfcollide = mujoco.mjtFlexSelf.mjFLEXSELF_NONE
    flex.condim = 4
    model = scene.compile()
    home = np.array((0, -0.569, 0, -2.810, 0, 3.037, 0.741, 0.04, 0.04))
    arm_ids = model.jnt_qposadr[[model.joint(f"panda_joint{i}").id for i in range(1, 8)]
                                + [model.joint(f"panda_finger_joint{i}").id for i in (1, 2)]]  # fmt: skip
    qpos = model.qpos0.copy()
    qpos[arm_ids] = home
    initial = {"qpos": qpos, "ctrl": home[:8]}
    return Scene(model, data=initial, step_refresh=True)


class LiftTarget(Component):
    """Place the object on the table or supports and score picking it up and moving it to the target."""

    def __init__(self, env: Env):
        mjm, q = env.sim.mjm, env.sim.data.torch.qpos
        self.object_shape = ("cable", "cloth", "beam")[int(mjm.flex_dim[0]) - 1]
        """The object, by its flex's dimension."""
        nodes = mjm.flex_vertbodyid
        self.nodes = torch.as_tensor(nodes.copy(), device=q.device)
        """The flex nodes' bodies."""
        self.sample = torch.as_tensor(np.rint(np.linspace(0, len(nodes) - 1, 20)).astype(int), device=q.device)
        """The 20 nodes a non-cable object's observation samples."""
        self.node_q = torch.as_tensor(mjm.jnt_qposadr[mjm.body_jntadr[nodes, None] + np.arange(3)], device=q.device)
        """Each node's three slide joints' `qpos` addresses."""
        self.node_y = q.new_tensor(mjm.body_pos[nodes, 1])
        """Each node's y at the start: the world's children, their slides at zero."""
        self.bounds = q.new_tensor(((0.0, -0.5, -0.02), (1.0, 0.5, 1.0)))
        self.speed_limits = q.new_tensor((2.175,) * 4 + (2.61,) * 3 + (2.0, 2.0))
        self.reached = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.ended = torch.zeros_like(self.reached)
        self.value = q.new_zeros(env.num_envs)
        self.offset_low = q.new_tensor((-0.15, -0.2, 0))
        self.offset_range = q.new_tensor((0.25, 0.4, 0))
        if self.object_shape == "cloth":
            self.offset_low[:] = q.new_tensor((-0.1, -0.25, 0))
            self.offset_range[:] = q.new_tensor((0.2, 0.5, 0))
        self.goal_low = q.new_tensor((0.4, -0.25, 0.25))
        self.goal_range = q.new_tensor((0.2, 0.5, 0.25))

    def initialize(self, env: Env, mask: torch.Tensor):
        """Reset selected flex nodes, the Panda's arm and fingers, and the target."""
        mdp.reset_sim(env, mask)
        data = env.sim.data.torch
        hand = env.sim.entity("panda_")
        home = hand.data.default_joint_pos
        q = home * (0.9 + 0.2 * torch.rand_like(hand.data.joint_pos))
        q[:, 7:] = home[7:] - 0.02 * torch.rand_like(q[:, 7:8])
        q.clamp_(*hand.data.soft_joint_pos_limits.unbind(1))
        hand.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
        data.ctrl.copy_(torch.where(mask[:, None], q[:, :8], data.ctrl))
        target = data.mocap_pos[:, int(env.sim.mjm.body("goal").mocapid[0])]
        offset = self.offset_low + self.offset_range * torch.rand_like(target)
        displacement = offset[:, None, :].expand(-1, len(self.nodes), -1)
        if self.object_shape == "cloth":
            span = 0.02 + 0.005 + 0.01 * torch.rand_like(offset[:, :1])
            y = self.node_y[None, :]
            overhang = (y.abs() - span).clamp_min(0)
            drape = torch.stack((torch.zeros_like(overhang), -0.8 * overhang * y.sign(), -0.98 * overhang), 2)
            displacement = displacement + drape
            supports = data.mocap_pos[:, 1:]
            x, y = offset[:, 0] + 0.4, offset[:, 1]
            half_spacing = span[:, 0] - 0.01
            supports[:, 0, 0] = torch.where(mask, x, supports[:, 0, 0])
            supports[:, 1, 0] = torch.where(mask, x, supports[:, 1, 0])
            supports[:, 0, 1] = torch.where(mask, y - half_spacing, supports[:, 0, 1])
            supports[:, 1, 1] = torch.where(mask, y + half_spacing, supports[:, 1, 1])
        node_q = self.node_q
        data.qpos[:, node_q] = torch.where(mask[:, None, None], displacement, data.qpos[:, node_q])
        sample = self.goal_low + self.goal_range * torch.rand_like(target)
        target.copy_(torch.where(mask[:, None], sample, target))
        self.reached.masked_fill_(mask, False)
        self.ended.masked_fill_(mask, False)
        self.value.masked_fill_(mask, 0.0)
        if env.cameras:
            env.sim.forward()  # refreshing poses alone leaves the rendered flex at its previous node positions

    def step(self, env: Env):
        """Track geometric progress and end worlds that left the workspace."""
        data = env.sim.data.torch
        nodes = data.xpos[:, self.nodes]
        gripper = data.site_xpos[:, env.sim.mjm.site("gripper").id]
        center = nodes.mean(1)
        shape = self.object_shape
        target = data.mocap_pos[:, int(env.sim.mjm.body("goal").mocapid[0])]
        if shape == "cable":
            segments = 0.5 * (nodes[:, 1:] + nodes[:, :-1])
            reach = (segments - gripper[:, None]).norm(dim=2).amin(1)
            error = (segments[:, 6] - target).norm(dim=1)
            lift = (segments[:, :, 2].mean(1).clamp_min(0) / 0.05).tanh()
            track = 1.0 - (error / 0.3).tanh()
            self.reached.copy_(error < 0.05)
            self.value.copy_((1.0 - (reach / 0.1).tanh()) + 5 * lift + 5 * track + 20 * self.reached)
        else:
            cloth = shape == "cloth"
            reach = (nodes - gripper[:, None]).norm(dim=2).amin(1) if cloth else (center - gripper).norm(dim=1)
            height = center[:, 2]
            lifted = height > 0
            error = (center - target).norm(dim=1)
            lift = ((height - (0.11 if cloth else 0.02)).clamp_min(0) / 0.1).tanh()
            track = lifted * (1.0 - (error / 0.3).tanh())
            self.reached.copy_(lifted & (error < 0.05))
            self.value.copy_(5 * (1.0 - (reach / 0.1).tanh()) + 5 * lift + 2 * track + 20 * self.reached)
        low, high = self.bounds
        outside = ((nodes < low) | (nodes > high)).any(dim=(1, 2))
        too_fast = (env.sim.entity("panda_").data.joint_vel.abs() > self.speed_limits).any(dim=1)
        self.ended.copy_(outside | too_fast | (gripper[:, 2] < 0) | mdp.diverged(env))

    def reward(self, env: Env) -> torch.Tensor:
        """The deformable lift score for the current control."""
        return self.value

    def failed(self, env: Env) -> torch.Tensor:
        """Whether the task ended early."""
        return self.ended


def joint_targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Relative arm joint offsets and an absolute target for the coupled fingers."""
    targets = env.sim.entity("panda_").data.joint_pos[:, :7] + 0.03 * action[:, :7]
    return torch.cat((targets, 0.02 * (action[:, 7:8].clamp(-1.0, 1.0) + 1.0)), 1)


def observation(env: Env, vision: bool = False) -> torch.Tensor:
    """Joint state, object samples or RGB, the destination, and the preceding command."""
    lift = env.component(LiftTarget)
    target = env.sim.data.torch.mocap_pos[:, int(env.sim.mjm.body("goal").mocapid[0])]
    q_wxyz_goal = target.new_zeros((env.num_envs, 4))
    q_wxyz_goal[:, 0] = 1.0
    if vision:
        points = mdp.rgb(env).permute(0, 3, 1, 2).float().div(255).sub(0.5)
    else:
        nodes = env.sim.data.torch.xpos[:, lift.nodes]
        points = 0.5 * (nodes[:, 1:] + nodes[:, :-1]) if lift.object_shape == "cable" else nodes[:, lift.sample]
    return mdp.pack_observation(
        env.num_envs,
        mdp.joint_pos(env, entity="panda_"),
        mdp.joint_vel(env, entity="panda_"),
        points,
        target,
        q_wxyz_goal,
        env.action,
    )


PANDA_SOFT_BEAM = EnvConfig(
    num_envs=2048,
    dt=1 / 30,
    scene=build_scene,
    devices={"arm": MotorDriver},
    actions=Action(joint_targets, device="arm"),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    rewards={
        "lift": Reward(LiftTarget.reward, weight=1.0),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.001),
    },
    terminations={"outside": Termination(LiftTarget.failed), "timeout": Termination.after_steps(150)},
    components={"lift": LiftTarget},
    resets={"lift": Reset(LiftTarget.initialize)},
)
PANDA_CLOTH = replace(PANDA_SOFT_BEAM, scene=Build(build_scene, object_shape="cloth"))
PANDA_CABLE = replace(PANDA_SOFT_BEAM, scene=Build(build_scene, object_shape="cable"))


__all__ = ["PANDA_CABLE", "PANDA_CLOTH", "PANDA_SOFT_BEAM"]
