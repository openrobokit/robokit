"""A seven-joint iiwa and Allegro hand grasp a cube and carry it to a position or pose."""

from dataclasses import replace
from typing import List, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, RenderConfig, mjcf_scene
from robokit.xform.numpy import matrix_to_quaternion
from robokit.xform.warp.torch_wrappers import quaternion_apply


class ArmHand:
    """The iiwa and Allegro rest configuration, speed limits, palm and fingertips."""

    home = (0, 0, np.pi / 4, np.pi / 2, -np.pi / 2, -np.pi / 2, 0, *([0, 0.3, 0.3, 0.3] * 3), 1.5, 0.60, 0.34, 0.61)
    speed_limits = (1.7104, 1.7104, 1.7453, 2.2689, 2.4435, 3.1416, 3.1416) + (9.52,) * 16
    palm = "robot/hand/base_link"
    tips = tuple(f"robot/hand/link_{i}.0" for i in (3, 7, 11, 15))


def scene_spec(object_name: str = "cube") -> Tuple[mujoco.MjSpec, str, List[str]]:
    """Assemble the iiwa and Allegro hand with a table, object, and fingertip contacts."""
    from robokit.assets.robots.end_effectors import allegro_hand

    scene = mjcf_scene.build_scene_spec(timestep=1 / 120)
    scene.compiler.degree = False
    scene.option.iterations, scene.option.ls_iterations = 12, 12
    base = scene.worldbody.add_body(name="robot/base")
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.095, 0.075, 0), pos=(0, 0, 0.075),
                  conaffinity=0, contype=0, rgba=(0.25, 0.27, 0.30, 1))  # fmt: skip
    s = 2**-0.5
    wxyz_frames = ((1, 0, 0, 0), (0, 0, s, s), (0, 0, s, s), (s, s, 0, 0),
                   (0, 0, s, s), (s, s, 0, 0), (0, 0, s, s))  # fmt: skip
    offsets = ((0, 0, 0.1575), (0, 0, 0.1825), (0, 0.184, 0), (0, 0, 0.216),
               (0, 0.184, 0), (0, 0.0607, 0.216), (0, 0.081, 0.0607), (0, 0, 0.07))  # fmt: skip
    radius = (0.065, 0.058, 0.056, 0.052, 0.046, 0.04, 0.039)
    limits = np.deg2rad((170, 120, 170, 120, 170, 120, 175))
    effort = (176, 176, 110, 110, 110, 40, 40)
    damping = (42.2, 54.4, 45.6, 37.8, 25.3, 25.5, 23.5)
    armature = (1.836, 4.447, 3.242, 1.817, 1.392, 1.402, 1.392)
    link = base
    for i, (pos, wxyz) in enumerate(zip(offsets, wxyz_frames)):
        name = f"robot/iiwa7_joint_{i + 1}"
        link = link.add_body(name=f"robot/link{i + 1}", pos=pos, quat=wxyz, gravcomp=1.0)
        link.add_joint(name=name, axis=(0, 0, 1), range=(-limits[i], limits[i]), armature=armature[i], frictionloss=1)
        link.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(radius[i], 0, 0), fromto=(0, 0, 0, *offsets[i + 1]),
                      mass=(3.5, 3.5, 4.0, 3.5, 2.2, 2.4, 1.2)[i], rgba=(0.89, 0.55, 0.15, 1))  # fmt: skip
        drive = scene.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                   ctrlrange=(-limits[i], limits[i]), forcerange=(-effort[i], effort[i]))  # fmt: skip
        drive.set_to_position(kp=200, kv=damping[i])
    source = mujoco.MjSpec.from_file(str(allegro_hand.URDF_PATH_RIGHT))
    source.compiler.balanceinertia = True
    mount = link.add_frame(pos=(-0.00824, -0.02063, 0.15146), quat=(0.38268343, 0, 0, -0.92387953))
    palm = mount.attach_body(source.worldbody.first_body(), "robot/hand/", "")
    for i in range(16):
        joint = scene.joint(f"robot/hand/joint_{i}.0")
        joint.armature, joint.frictionloss = 0.136, 0.01
        drive = scene.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                   ctrlrange=joint.range, forcerange=(-0.7, 0.7))  # fmt: skip
        drive.set_to_position(kp=3.0, kv=0.1)
    for body in scene.bodies:
        if body.name.startswith("robot/hand/"):
            body.gravcomp = 1.0

    world = scene.worldbody
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(-0.55, 0, 0.235), size=(0.4, 0.75, 0.02),
                   rgba=(0.37, 0.32, 0.28, 1))  # fmt: skip
    cube = world.add_body(name=object_name, pos=(-0.55, 0.1, 0.281))
    cube.add_freejoint(name=object_name)
    cube.add_geom(name=object_name, type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.025,) * 3, mass=0.2,
                  rgba=(0.83, 0.29, 0.16, 1), friction=(0.75, 0.01, 0.0001))  # fmt: skip
    cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0.025, 0, 0), size=(0.0002, 0.023, 0.023),
                  rgba=(0.2, 0.7, 0.8, 1), contype=0, conaffinity=0, mass=0.0)  # fmt: skip
    target = world.add_body(name="target", mocap=True, pos=(-0.53, 0.0, 0.73))
    target.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.025,) * 3, rgba=(0.1, 0.8, 0.45, 0.3),
                    contype=0, conaffinity=0)  # fmt: skip
    eye = np.array((-1.25, -0.80, 1.02))
    back = eye - np.array((-0.56, 0, 0.48))
    back /= np.linalg.norm(back)
    right = np.cross((0, 0, 1), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    q_wxyz = matrix_to_quaternion(np.column_stack((right, up, back)))
    world.add_camera(name="table", pos=eye, quat=q_wxyz, fovy=49)

    tips = list(ArmHand.tips)
    for i, tip in enumerate(tips):
        mjcf_scene.build_contact_sensor(
            scene, f"grasp_{i}_force", (mujoco.mjtObj.mjOBJ_BODY, tip), (mujoco.mjtObj.mjOBJ_GEOM, object_name),
            data=("force",), reduce="netforce",
        )  # fmt: skip
    return scene, palm.name, tips


def build_scene() -> Scene:
    """Build the iiwa and Allegro cube scene with its table camera."""
    model = scene_spec()[0].compile()
    home = np.clip(ArmHand.home, *model.actuator_ctrlrange.T)
    start = {"qpos": np.r_[home, model.qpos0[len(home) :]], "ctrl": home}
    return Scene(model, data=start, step_refresh=True)  # entities "robot" and "cube", contact sensor "grasp"


def joint_targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Set each motor's target relative to its current joint angle."""
    return env.sim.entity("robot").data.joint_pos + 0.1 * action


class CubeGoal(Component):
    """Track commands lasting 4 to 6 seconds, a grasp and its progress, and five observation frames."""

    def __init__(self, env: Env, reorient: bool = False):
        self.reorient = reorient
        model, q = env.sim.mjm, env.sim.data.torch.qpos
        self.palm = model.body(ArmHand.palm).id
        self.tips = [model.body(name).id for name in (ArmHand.palm, *ArmHand.tips)]
        """The palm and fingertip bodies."""
        rng = np.random.default_rng(17)
        surface = rng.uniform(-0.025, 0.025, (64, 3))
        surface[np.arange(64), rng.integers(0, 3, 64)] = rng.choice([-0.025, 0.025], 64)
        self.surface = q.new_tensor(surface)
        """64 points on the cube's faces, in its frame."""
        self.speed_limits = q.new_tensor(ArmHand.speed_limits)
        self.history = q.new_zeros((env.num_envs, 5, 319))
        self.value = q.new_zeros(env.num_envs)
        self.remaining = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.reached = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.ended = torch.zeros_like(self.reached)
        self.best = q.new_full((env.num_envs, 2), torch.inf)
        self.goal_low = q.new_tensor((-0.7, -0.25, 0.55))
        self.goal_range = q.new_tensor((0.4, 0.5, 0.4))
        self.spawn_low = q.new_tensor((-0.74, -0.10, 0.281))
        self.spawn_range = q.new_tensor((0.38, 0.36, 0))
        self.palm_offset = q.new_tensor((0.055, 0, 0.056))
        self.pos_low, self.pos_high = q.new_tensor(((-1.5, -2.0, 0.255), (0.5, 2.0, 2.0))).unbind(0)

    def command(self, env: Env, mask: torch.Tensor):
        """Choose new positions and, for reorientation, orientations."""
        data = env.sim.data.torch
        t = data.mocap_pos[:, 0]
        t.copy_(torch.where(mask[:, None], self.goal_low + self.goal_range * torch.rand_like(t), t))
        if self.reorient:
            q = data.mocap_quat[:, 0]
            q.copy_(torch.where(mask[:, None], torch.nn.functional.normalize(torch.randn_like(q), dim=1), q))
        ttl = torch.randint(120, 181, self.remaining.shape, device=env.device)
        self.remaining.copy_(torch.where(mask, ttl, self.remaining))
        self.best.masked_fill_(mask[:, None], torch.inf)

    def initialize(self, env: Env, mask: torch.Tensor):
        """Randomize the arm and start the object on the table or just inside the fingers."""
        mdp.reset_sim(env, mask)
        data = env.sim.data.torch
        robot = env.sim.entity("robot")
        joint_pos = robot.data.default_joint_pos + 0.35 * (torch.rand_like(robot.data.joint_pos) * 2 - 1)
        joint_pos = joint_pos.clamp(*robot.data.soft_joint_pos_limits.unbind(1))
        robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), mask)
        data.ctrl.copy_(torch.where(mask[:, None], joint_pos, data.ctrl))
        env.sim.kinematics()
        cube = env.sim.entity("cube")
        palm = self.palm
        pos = self.spawn_low + self.spawn_range * torch.rand_like(data.xpos[:, palm])
        in_hand = torch.rand_like(pos[:, :1]) < 0.25
        palm_offset = self.palm_offset + 0.018 * (2 * torch.rand_like(pos) - 1)
        grasp = data.xpos[:, palm] + torch.einsum("nij,nj->ni", data.xmat[:, palm], palm_offset)
        t_world_cube = torch.where(in_hand, grasp, pos)
        q_wxyz_world_cube = torch.nn.functional.normalize(torch.randn_like(data.xquat[:, palm]), dim=1)
        q_wxyz_world_cube = torch.where(in_hand, q_wxyz_world_cube, data.xquat.new_tensor((1, 0, 0, 0)))
        cube.write_root_link_pose_to_sim(torch.cat((t_world_cube, q_wxyz_world_cube), 1), mask)
        cube.write_root_link_velocity_to_sim(torch.zeros_like(data.qvel[:, :6]), mask)
        self.command(env, mask)
        env.sim.kinematics()
        frame = self.frame(env, reset=True)
        self.history.copy_(torch.where(mask[:, None, None], frame[:, None], self.history))
        self.reached.masked_fill_(mask, False)
        self.ended.masked_fill_(mask, False)
        self.value.masked_fill_(mask, 0.0)

    def frame(self, env: Env, reset: bool = False) -> torch.Tensor:
        """Pack joint state, hand and goal poses, fingertip forces, and object surface points."""
        data = env.sim.data.torch
        cube, robot = env.sim.entity("cube"), env.sim.entity("robot").data
        quat = data.xquat[:, cube.root_body]
        points = self.surface.expand(env.num_envs, -1, -1)
        quat_rows = quat[:, None].expand(env.num_envs, points.shape[1], -1)
        surface = data.xpos[:, cube.root_body, None] + quaternion_apply(quat_rows, points)
        force = env.sim.contact("grasp").data.force
        action = env.action
        if reset:
            force, action = torch.zeros_like(force), torch.zeros_like(action)
        return mdp.pack_observation(
            env.num_envs, quat, data.mocap_pos[:, 0], data.mocap_quat[:, 0], action, robot.joint_pos, robot.joint_vel,
            data.xpos[:, self.tips], data.xquat[:, self.tips], force.clamp(-20.0, 20.0), surface,
        )  # fmt: skip

    def step(self, env: Env):
        """Score contact, improvements in pose error and a successful hold before advancing observations."""
        data = env.sim.data.torch
        cube = env.sim.entity("cube")
        pos, quat = data.xpos[:, cube.root_body], data.xquat[:, cube.root_body]
        t = (pos - data.mocap_pos[:, 0]).norm(dim=1)
        r = 2 * (quat * data.mocap_quat[:, 0]).sum(1).abs().clamp(max=1.0).acos()
        force = env.sim.contact("grasp").data.force.norm(dim=2)
        contact = force > 0.01
        grasp = contact[:, -1] & contact[:, :-1].any(1)
        tracking = (force[:, -1] > 0.1) & (force[:, :-1] > 0.1).any(1)
        error = torch.stack((t, r), 1)
        increment = error.new_tensor((0.0025, 0.015))
        progress = self.best.isfinite() & (self.best - error >= increment) & tracking[:, None]
        self.best.copy_(torch.where(progress | self.best.isinf(), error, self.best))
        within_rot = r < 0.5 if self.reorient else torch.ones_like(grasp)
        self.reached.copy_((t < 0.05) & within_rot & grasp)
        proximity = (data.xpos[:, self.tips] - pos[:, None]).norm(dim=2).amax(1)
        reach = (1 - (proximity / 0.4).tanh()) * (0.1 + 0.9 * grasp)
        success = 1 - (t / 0.05).tanh()
        success = success * (1 - (r / 0.5).tanh()) if self.reorient else success.square()
        too_fast = (env.sim.entity("robot").data.joint_vel.abs() > self.speed_limits).any(1)
        escaped = ((pos < self.pos_low) | (pos > self.pos_high)).any(1)
        self.value.copy_(grasp + .1 * contact.float().mean(1) + .05 * reach + 5 * progress[:, 0]
                         + (10 * progress[:, 1] if self.reorient else 0) + 10 * success * grasp
                         - .01 * env.action.square().sum(1) - 50 * too_fast)  # fmt: skip
        self.ended.copy_(too_fast | escaped | mdp.diverged(env))
        self.remaining.sub_(1)
        self.command(env, self.remaining <= 0)
        self.history.copy_(torch.roll(self.history, -1, 1))
        self.history[:, -1] = self.frame(env)

    def reward(self, env: Env) -> torch.Tensor:
        """The lift or pose score for the current control."""
        return self.value

    def failed(self, env: Env) -> torch.Tensor:
        """Whether the task ended early."""
        return self.ended


def observe(env: Env, vision: bool = False) -> torch.Tensor:
    """Return the state history, or proprioception and the RGB view for the camera policy."""
    history = env.component(CubeGoal).history
    if not vision:
        return history.flatten(1)
    pixels = mdp.rgb(env).permute(0, 3, 1, 2).float().div(255).sub(0.5)
    return mdp.pack_observation(env.num_envs, history[:, :, 4:127], pixels)


KUKA_ALLEGRO_LIFT = EnvConfig(
    num_envs=4096,
    dt=1 / 30,
    scene=build_scene,
    devices={"arm": MotorDriver},
    actions=Action(joint_targets, device="arm"),
    observations={"policy": [Observation(observe, pure=True)], "critic": [Observation(observe, pure=True)]},
    rewards={"goal": Reward(CubeGoal.reward, weight=1.0)},
    terminations={"escaped": Termination(CubeGoal.failed), "timeout": Termination.after_steps(360)},
    components={"goal": CubeGoal},
    resets={"goal": Reset(CubeGoal.initialize)},
    reset_kinematics=False,
)
KUKA_ALLEGRO_REORIENT = replace(KUKA_ALLEGRO_LIFT, components={"goal": Use(CubeGoal, reorient=True)})
KUKA_ALLEGRO_LIFT_RGB = replace(
    KUKA_ALLEGRO_LIFT, num_envs=256, cameras={"camera": RenderConfig("table")},
    observations={**KUKA_ALLEGRO_LIFT.observations, "policy": [Observation(observe, pure=True, vision=True)]},
)  # fmt: skip
KUKA_ALLEGRO_REORIENT_RGB = replace(KUKA_ALLEGRO_LIFT_RGB, components=KUKA_ALLEGRO_REORIENT.components)


__all__ = ["KUKA_ALLEGRO_LIFT", "KUKA_ALLEGRO_LIFT_RGB", "KUKA_ALLEGRO_REORIENT", "KUKA_ALLEGRO_REORIENT_RGB"]
