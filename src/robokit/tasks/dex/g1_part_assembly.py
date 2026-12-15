"""A fixed-base G1 uses three-finger hands to lift, align, assemble, and place two parts."""

from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.assembly.g1_dex3 import attach_g1_dex3
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, RenderConfig, mjcf_scene
from robokit.xform.warp.torch_wrappers import quaternion_apply, quaternion_multiply


TRAY = (0.32, 0.10, 0.855)
"""The tray's center (m)."""


def build_scene() -> Scene:
    """Assemble RoboKit's G1 with three-finger hands, a hollow sleeve, a blunt rod and three cameras."""
    scene = mjcf_scene.build_scene_spec(timestep=1 / 200)
    scene.compiler.degree = False
    order = attach_g1_dex3(scene, (0, 0, 0.812, 1, 0, 0, 0))
    scene.option.iterations, scene.option.impratio = 16, 8.0
    scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    scene.body("robot/torso_link").add_camera(
        name="front",
        pos=(0.07, 0, 0.48),
        xyaxes=(0, -1, 0, 0.75, 0, 0.66),
        fovy=68,
    )
    for side, sign in (("left", 1), ("right", -1)):
        wrist = scene.body(f"robot/{side}_wrist_yaw_link")
        wrist.add_camera(
            name=f"{side}_wrist",
            pos=(-0.02, sign * 0.055, 0.08),
            xyaxes=(0, -1, 0, 0.8, 0, 0.6),
            fovy=61,
        )
    for name in order:
        joint = scene.joint(name)
        finger = "_hand_" in name
        arm = name.rsplit("/", 1)[-1].split("_")[1] in ("shoulder", "elbow", "wrist")
        kp, kv, effort = (32, 1.5, 2.5) if finger else (75, 5, 35) if arm else (150, 10, 90)
        actuator = scene.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                      ctrlrange=joint.range, forcerange=(-effort, effort))  # fmt: skip
        actuator.set_to_position(kp=kp, kv=kv)

    world = scene.worldbody
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0.47, 0, 0.825), size=(0.32, 0.42, 0.03),
                   rgba=(0.61, 0.52, 0.42, 1))  # fmt: skip
    tray = world.add_body(name="tray", mocap=True, pos=TRAY)
    tray.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, 0, 0.003), size=(0.139, 0.098, 0.003),
                  rgba=(0.27, 0.33, 0.4, 1))  # fmt: skip
    for name, position in (("sleeve", (0.26, 0.10, 0.889)), ("rod", (0.38, 0.10, 0.887))):
        part = world.add_body(name=name, pos=position, quat=(0.70710678, 0.70710678, 0, 0))
        part.add_freejoint(name=name)
        if name == "sleeve":
            for angle in np.arange(12) * (np.pi / 6):
                c, s = float(np.cos(angle)), float(np.sin(angle))
                part.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.003, 0.005, 0.06),
                              pos=(0.019 * c, 0.019 * s, 0), quat=(np.cos(angle / 2), 0, 0, np.sin(angle / 2)),
                              mass=0.007, rgba=(0.22, 0.60, 0.84, 1), condim=4)  # fmt: skip
        else:
            part.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(0.010, 0.056, 0), mass=0.035,
                          rgba=(0.91, 0.45, 0.15, 1), condim=4)  # fmt: skip
            part.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, 0, 0.055), size=(0.022, 0.015, 0.014),
                          mass=0.02, rgba=(0.72, 0.31, 0.14, 1), condim=4)  # fmt: skip
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0.41, -0.24, .856), size=(.13, .08, .001),
                   rgba=(0.16, 0.56, 0.32, 1), contype=0, conaffinity=0)  # fmt: skip
    model = scene.compile()
    qpos, ctrl = model.qpos0.copy(), np.zeros(model.nu)
    arm_home = dict(
        zip(order[15:29], (-0.45, 0.35, -0.15, 0.55, 0.25, -0.30, -0.25, -0.45, -0.35, 0.15, 0.50, -0.25, -0.30, 0.25))
    )
    for i, name in enumerate(order):
        adr = int(model.joint(name).qposadr[0])
        qpos[adr] = ctrl[i] = arm_home.get(name, 0.0)
    start = {"qpos": qpos, "ctrl": ctrl}
    return Scene(model, data=start, step_refresh=True, njmax=1280, nconmax=96)


class Assembly(Component):
    """Track lift, alignment, insertion and placement in order; the motors' joints, limits and reference offsets."""

    def __init__(self, env: Env, rotate_tray: bool = False):
        self.rotate_tray = rotate_tray
        model, data = env.sim.mjm, env.sim.data.torch
        q = data.qpos
        self.actuated_q = torch.as_tensor(model.jnt_qposadr[model.actuator_trnid[:, 0]], device=q.device)
        self.limits = q.new_tensor(model.actuator_ctrlrange)
        self.offset = q.new_tensor(
            [-0.3 if model.actuator(i).name.endswith("elbow_joint") else 0.0 for i in range(model.nu)]
        )
        self.tray_center = q.new_tensor(TRAY)
        self.stage = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.credit = data.qpos.new_zeros(env.num_envs)
        self.completed = torch.zeros_like(self.stage, dtype=torch.bool)
        self.dropped = torch.zeros_like(self.completed)

    def initialize(self, env: Env, mask: torch.Tensor):
        """Restore the scene and optionally use a reproducible tray yaw per world."""
        mdp.reset_sim(env, mask)
        self.stage.masked_fill_(mask, 0)
        self.credit.masked_fill_(mask, 0)
        self.completed.masked_fill_(mask, False)
        self.dropped.masked_fill_(mask, False)
        if not self.rotate_tray:
            return
        data = env.sim.data.torch
        yaw = 0.174533 * torch.rand(
            env.num_envs,
            device=env.device,
            generator=torch.Generator(device=env.device).manual_seed(torch.initial_seed()),
        )
        zero = torch.zeros_like(yaw)
        q_wxyz = torch.stack((yaw.mul(0.5).cos(), zero, zero, yaw.mul(0.5).sin()), 1)
        data.mocap_quat[:, 0].copy_(torch.where(mask[:, None], q_wxyz, data.mocap_quat[:, 0]))
        center = self.tray_center
        for part in (env.sim.entity("sleeve"), env.sim.entity("rod")):
            home = part.data.default_root_state[:7]
            pos = quaternion_apply(q_wxyz, (home[:3] - center).expand_as(data.mocap_pos[:, 0])) + center
            quat = quaternion_multiply(q_wxyz, home[3:].expand_as(q_wxyz))
            part.write_root_link_pose_to_sim(torch.cat((pos, quat), 1), mask)

    def step(self, env: Env):
        """Pay one unit as each successive physical condition is reached."""
        data = env.sim.data.torch
        sleeve, rod = env.sim.entity("sleeve").root_body, env.sim.entity("rod").root_body
        pos, shaft = data.xpos[:, (sleeve, rod)].unbind(1)
        axis, rod_axis = data.xmat[:, (sleeve, rod), :, 2].unbind(1)
        opening = pos + 0.06 * axis
        tip = shaft - 0.066 * rod_axis
        delta = tip - opening
        along = (delta * axis).sum(1)
        lateral = (delta - along[:, None] * axis).norm(dim=1)
        parallel = (axis * rod_axis).sum(1) > 0.9888
        aligned = (delta.norm(dim=1) < 0.015) & parallel
        inserted = parallel & (lateral < 0.012) & (along < -0.035) & ((shaft - pos).norm(dim=1) < 0.05)
        in_zone = (pos[:, 0] > 0.28) & (pos[:, 0] < 0.54) & (pos[:, 1] > -0.32) & (pos[:, 1] < -0.16)
        placed = in_zone & (pos[:, 2] < 0.94) & (pos[:, 2] > 0.85) & inserted
        lifted = (pos[:, 2] > 1.005) & (shaft[:, 2] > 1.005)
        advance = ((self.stage == 0) & lifted) | ((self.stage == 1) & aligned)
        advance |= ((self.stage == 2) & inserted) | ((self.stage == 3) & placed)
        self.stage.add_(advance)
        self.credit.copy_(advance)
        self.completed.copy_(self.stage >= 4)
        self.dropped.copy_((pos[:, 2] < 0.5) | (shaft[:, 2] < 0.5) | mdp.diverged(env))

    def reward(self, env: Env) -> torch.Tensor:
        """The current stage credit."""
        return self.credit

    def placed(self, env: Env) -> torch.Tensor:
        """Whether the part reached its final stage."""
        return self.completed

    def failed(self, env: Env) -> torch.Tensor:
        """Whether the part fell."""
        return self.dropped

    def joint_targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Use absolute position targets with the motor limits and elbow reference offsets."""
        return (action + self.offset).clamp(*self.limits.unbind(1))

    def observe(self, env: Env, critic: bool = False) -> torch.Tensor:
        """Use proprioception and the three RGB views, or proprioception and the parts' poses."""
        data = env.sim.data.torch
        q = data.qpos[:, self.actuated_q]
        if critic:
            ids = [env.sim.entity(part).root_body for part in ("sleeve", "rod")]
            return mdp.pack_observation(env.num_envs, q, data.xpos[:, ids], data.xquat[:, ids], self.stage)
        images = [mdp.rgb(env, name).float().div(255).sub(0.5) for name in ("front", "left_wrist", "right_wrist")]
        return mdp.pack_observation(env.num_envs, q, *images)


G1_PART_ASSEMBLY = EnvConfig(
    num_envs=1,
    dt=0.02,
    scene=build_scene,
    cameras={name: RenderConfig(name, (224, 224)) for name in ("front", "left_wrist", "right_wrist")},
    devices={"robot": MotorDriver},
    actions=Action(Assembly.joint_targets, device="robot"),
    observations={
        "policy": [Observation(Assembly.observe, pure=True)],
        "critic": [Observation(Assembly.observe, pure=True, critic=True)],
    },
    rewards={"stage": Reward(Assembly.reward, weight=50.0)},
    terminations={
        "placed": Termination(Assembly.placed),
        "dropped": Termination(Assembly.failed, time_out=True),
        "timeout": Termination.after_steps(1000),
    },
    components={"assembly": Assembly},
    resets={"assembly": Reset(Assembly.initialize)},
)
G1_PART_ASSEMBLY_EVAL = replace(G1_PART_ASSEMBLY, components={"assembly": Use(Assembly, rotate_tray=True)})


__all__ = ["G1_PART_ASSEMBLY", "G1_PART_ASSEMBLY_EVAL"]
