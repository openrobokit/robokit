"""G1 tracking: a Unitree G1 learns to track a LAFAN1 dance on MuJoCo Warp worlds; `G1_TRACKING` is its config."""

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Literal, Tuple

import numpy as np
import torch

from robokit import mdp
from robokit.assets import ROBOKIT_HOME
from robokit.assets.datasets import lafan1
from robokit.assets.robots.humanoids import unitree_g1
from robokit.env import Action, Component, Env, EnvConfig, Event, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, Sim, mjcf_scene
from robokit.tasks.locomotion import g1_lafan1
from robokit.xform.numpy import quaternion_to_matrix
from robokit.xform.utils import matrix_to_quaternion


MOTION = "dance1_subject1"  # the G1 LAFAN1 clip tracked by default
BODIES = (  # the tracked bodies
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
PUSH = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)  # m/s x, y, z; rad/s roll, pitch, yaw: pushes and reset velocities
MotionReward = Literal[  # `Motion`'s rewards, then its metrics
    "root_pos", "root_ori", "body_pos", "body_ori", "body_lin_vel", "body_ang_vel",
    "mpkpe", "r_mpkpe", "joint_vel_error", "ee_pos_error", "ee_ori_error",
]  # fmt: skip


def build_scene() -> Scene:
    """The G1 on a floor, 10 solver iterations; its encoder bias, foot friction and torso's center of mass random."""
    robot_spec = mjcf_scene.build_robot_spec(unitree_g1.MJCF_PATH, prefix="robot/")
    scene_spec = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))])
    leg = [-0.312, 0.0, 0.0, 0.669, -0.363, 0.0]  # hip pitch, roll and yaw, knee, ankle pitch and roll
    arms = [0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0]  # each shoulder's, elbow's and wrist's
    home = np.array([0, 0, 0.76, 1, 0, 0, 0, *leg, *leg, 0, 0, 0, *arms])  # the base, the legs, the waist, the arms
    model = scene_spec.compile()
    scene_spec.add_key(name="init_state", qpos=home, ctrl=home[model.jnt_qposadr[model.actuator_trnid[:, 0]]])
    for sensor in [s for s in scene_spec.sensors if not s.name.startswith("robot/self_collision")]:
        scene_spec.delete(sensor)  # only the self-collision sensor
    scene_spec.add_numeric(name="contact_sensor_maxmatch", data=[64])  # contacts a contact sensor can match
    physics = SceneConfig(iterations=10, ls_iterations=20, ccd_iterations=50)
    # sensor "robot/self_collision", the G1's, from its MJCF
    return Scene(physics.apply(scene_spec), setup=_setup, torch_stream=True, key="init_state", njmax=250, nconmax=35)


def _setup(sim: Sim) -> None:
    """Randomize the encoder bias, the feet's friction (one draw per world for all) and the torso's center of mass."""
    mjm = sim.mjm
    robot = sim.entity("robot", 0.9)  # 90% of each joint's range is penalty-free; the task reads this one's bias
    robot.data.encoder_bias.uniform_(-0.01, 0.01)  # rad
    feet = [g for g in range(mjm.ngeom) if mjm.geom(g).name.startswith(("robot/left_foot", "robot/right_foot"))]
    sim.set_random("geom_friction", (feet, 0), 0.3, 1.2)
    torso = robot.body_ids[robot.find_bodies(["torso_link"])[0]]
    sim.set_random("body_ipos", (torso,), (-0.025, -0.05, -0.05), (0.025, 0.05, 0.05), add=True)  # m


def motion_path(clip: str = MOTION) -> Path:
    """G1 LAFAN1 `clip` (`lafan1.g1_dir`) as an npz at 50 Hz, every G1 body in order, built once."""
    path = ROBOKIT_HOME / "motions" / f"lafan_{clip}.npz"
    if not path.exists():
        task = g1_lafan1.Task(torch.device("cpu"))  # every clip at 50 Hz
        names = [f.stem for f in sorted((lafan1.g1_dir() / "g1").glob("*.csv"))]
        f = task.clip_id == names.index(clip)
        q, qd = task.q[f], task.qd[f]
        p, R, v, w = task.fk(task.root_p[f], task.root_R[f], task.root_v[f], task.root_w[f], q, qd, every=True)
        arrays = {"joint_pos": q, "joint_vel": qd, "body_pos_w": p, "body_quat_w": matrix_to_quaternion(R)}
        arrays.update(body_lin_vel_w=v, body_ang_vel_w=w)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")  # a whole file or none
        with part.open("wb") as file:
            np.savez(file, fps=np.array([50.0]), **{k: x.numpy() for k, x in arrays.items()})
        part.replace(path)
    return path


class Motion(Component):
    """The reference motion and each world's frame in it; a reset starts at a frame adaptive sampling draws, perturbed.

    Args:
        clip: The G1 LAFAN1 clip to track (`motion_path`).
        offsets: The start pose's offsets' ranges: m x, y, z; rad roll, pitch, yaw.
        velocity: The start velocity's offsets' ranges: m/s x, y, z; rad/s roll, pitch, yaw.
    """

    def __init__(
        self,
        env: Env,
        clip: str = MOTION,
        offsets: Tuple[float, ...] = (0.05, 0.05, 0.01, 0.1, 0.1, 0.2),
        velocity: Tuple[float, ...] = PUSH,
    ):
        self.robot = robot = env.sim.entity("robot", 0.9)  # its encoder bias and soft joint limits the task's
        bodies = robot.find_bodies(BODIES)
        self.bodies = torch.tensor(bodies, device=env.device)  # the tracked bodies, on the device: no host syncs
        self.ee = torch.tensor([3, 6, 10, 13], device=env.device)  # the ankles and wrists among them
        imu = robot.site_ids[robot.find_sites(["imu_in_pelvis"])[0]]
        self.imu_pos_b = torch.tensor(env.sim.mjm.site_pos[imu][None], device=env.device, dtype=torch.float32)
        motion, n = np.load(motion_path(clip)), env.num_envs
        f32: Dict[str, Any] = {"device": env.device, "dtype": torch.float32}
        self.anchor = BODIES.index("torso_link")
        self.joint_pos = torch.tensor(motion["joint_pos"], **f32)
        self.joint_vel = torch.tensor(motion["joint_vel"], **f32)
        self.q_wxyz_world_base = torch.tensor(motion["body_quat_w"][:, 0], **f32)
        self.body_pos_w = torch.tensor(motion["body_pos_w"][:, bodies], **f32)
        self.body_mat_w = torch.tensor(quaternion_to_matrix(motion["body_quat_w"][:, bodies]), **f32)
        self.body_lin_vel_w = torch.tensor(motion["body_lin_vel_w"][:, bodies], **f32)
        self.body_ang_vel_w = torch.tensor(motion["body_ang_vel_w"][:, bodies], **f32)
        self.bins = len(self.joint_pos) // round(1 / env.dt) + 1  # adaptive sampling's: one per second
        self.range = torch.tensor(offsets + velocity, **f32)
        self.frame = torch.zeros(n, dtype=torch.long, device=env.device)
        self.fail_rate = torch.zeros(self.bins, device=env.device)  # each bin's, a slow average of its failures
        # the reference re-anchored to the robot as the policy last observed it, which the rewards compare with
        self.anchored_pos = torch.zeros(n, len(BODIES), 3, device=env.device)
        self.anchored_mat = torch.zeros(n, len(BODIES), 3, 3, device=env.device)
        names = (
            "root_pos root_ori body_pos body_ori body_lin_vel body_ang_vel mpkpe r_mpkpe joint_vel_error ee_pos_error"
        )
        self.rewards = {name: torch.zeros(n, device=env.device) for name in (*names.split(), "ee_ori_error")}
        self.fell = torch.zeros(n, dtype=torch.bool, device=env.device)

    def restart(self, env: Env, mask: torch.Tensor):
        """Start the masked worlds' episodes at drawn frames: `Reset(Motion.restart)`."""
        self.frame.copy_(torch.where(mask, self.start(env, mask) + 1, self.frame))  # in place: CUDA graphs replay it

    def reward(self, env: Env, name: MotionReward) -> torch.Tensor:
        """The step's tracking reward or metric `name`: `Reward(Motion.reward, weight=..., name=...)`."""
        return self.rewards[name]

    def fallen(self, env: Env) -> torch.Tensor:
        """The step's `fell` flags: `Termination(Motion.fallen)`."""
        return self.fell

    @torch.compile
    def step(self, env: Env):
        """Score the step against the reference at each world's frame: the tracking `rewards`, and `fell`."""
        robot, bodies, ee = self.robot.data, self.bodies, self.ee
        anchor = self.anchor
        body_pos, body_mat = robot.body_link_pos_w[:, bodies], robot.body_link_mat_w[:, bodies]
        ref_pos, ref_mat = self.body_pos_w[self.frame], self.body_mat_w[self.frame]
        anchored_error, anchored_angle = self.anchored_pos - body_pos, self.angle(self.anchored_mat, body_mat)
        lin_vel_error = (self.body_lin_vel_w[self.frame] - robot.body_link_lin_vel_w[:, bodies]) ** 2
        ang_vel_error = (self.body_ang_vel_w[self.frame] - robot.body_link_ang_vel_w[:, bodies]) ** 2
        rewards = {  # rewards exp(-error^2 / std^2); metrics: mean errors (m, rad), the joint velocities' RMS (rad/s)
            "root_pos": torch.exp(-((ref_pos[:, anchor] - body_pos[:, anchor]) ** 2).sum(1) / 0.3**2),
            "root_ori": torch.exp(-(self.angle(ref_mat[:, anchor], body_mat[:, anchor]) ** 2) / 0.4**2),
            "body_pos": torch.exp(-(anchored_error**2).sum(-1).mean(1) / 0.3**2),
            "body_ori": torch.exp(-(anchored_angle**2).mean(1) / 0.4**2),
            "body_lin_vel": torch.exp(-lin_vel_error.sum(-1).mean(1) / 1.0**2),
            "body_ang_vel": torch.exp(-ang_vel_error.sum(-1).mean(1) / 3.14**2),
            "mpkpe": (ref_pos - body_pos).norm(dim=-1).mean(1),
            "r_mpkpe": anchored_error.norm(dim=-1).mean(1),
            "joint_vel_error": (self.joint_vel[self.frame] - robot.joint_vel).pow(2).mean(1).sqrt(),
            "ee_pos_error": anchored_error[:, ee].norm(dim=-1).mean(1),
            "ee_ori_error": anchored_angle[:, ee].mean(1),
        }
        for name, value in rewards.items():
            self.rewards[name].copy_(value)
        # fell: the anchor's height off by 0.25 m or its up axis by 0.8, or an ankle's or wrist's height by 0.25 m
        anchor_off = (ref_pos[:, anchor, 2] - body_pos[:, anchor, 2]).abs() > 0.25
        anchor_tilted = (ref_mat[:, anchor, 2, 2] - body_mat[:, anchor, 2, 2]).abs() > 0.8
        ends_off = ((self.anchored_pos[:, ee, 2] - body_pos[:, ee, 2]).abs() > 0.25).any(1)
        self.fell.copy_(anchor_off | anchor_tilted | ends_off)

    @torch.compile
    def start(self, env: Env, mask: torch.Tensor) -> torch.Tensor:
        """Draw each world's start frame by the bins' failure rates; write its perturbed state into the masked ones."""
        n, device, robot = env.num_envs, env.device, self.robot
        frames, bins = len(self.joint_pos), self.bins
        cdf = (self.fail_rate + 0.1 / bins).cumsum(0)
        drawn = torch.searchsorted(cdf, torch.rand(n, 1, device=device) * cdf[-1]).squeeze(1).clamp(max=bins - 1)
        start = ((drawn + torch.rand(n, device=device)) / bins * (frames - 1)).long().clamp(max=frames - 2)

        # the start frame's base pose and velocity and joint state, perturbed
        offset = (2 * torch.rand(n, 12, device=device) - 1) * self.range
        cos_roll, cos_pitch, cos_yaw = (offset[:, 3:6] / 2).cos().T
        sin_roll, sin_pitch, sin_yaw = (offset[:, 3:6] / 2).sin().T
        q_wxyz_tilt = torch.stack(
            [
                cos_yaw * cos_roll * cos_pitch + sin_yaw * sin_roll * sin_pitch,
                cos_yaw * sin_roll * cos_pitch - sin_yaw * cos_roll * sin_pitch,
                cos_yaw * cos_roll * sin_pitch + sin_yaw * sin_roll * cos_pitch,
                sin_yaw * cos_roll * cos_pitch - cos_yaw * sin_roll * sin_pitch,
            ],
            1,
        )
        q_wxyz_ref = self.q_wxyz_world_base[start]
        # the Hamilton product: the reference's orientation, then the tilt
        w_tilt, xyz_tilt, w_ref, xyz_ref = q_wxyz_tilt[:, :1], q_wxyz_tilt[:, 1:], q_wxyz_ref[:, :1], q_wxyz_ref[:, 1:]
        w_base = w_tilt * w_ref - (xyz_tilt * xyz_ref).sum(1, keepdim=True)
        xyz_base = w_tilt * xyz_ref + w_ref * xyz_tilt + torch.cross(xyz_tilt, xyz_ref, dim=1)
        t_world_base = self.body_pos_w[start, 0] + offset[:, :3]
        robot.write_root_link_pose_to_sim(torch.cat([t_world_base, w_base, xyz_base], 1), mask)
        lin_vel_w = self.body_lin_vel_w[start, 0] + offset[:, 6:9]
        ang_vel_w = self.body_ang_vel_w[start, 0] + offset[:, 9:]
        robot.write_root_link_velocity_to_sim(torch.cat([lin_vel_w, ang_vel_w], 1), mask)
        joint_offset = 0.1 * (2 * torch.rand(n, len(robot.joint_names), device=device) - 1)  # rad
        joint_pos = (self.joint_pos[start] + joint_offset).clamp(*robot.data.soft_joint_pos_limits.T)
        robot.write_joint_state_to_sim(joint_pos, self.joint_vel[start], mask)
        warmstart = env.sim.data.torch.qacc_warmstart
        warmstart.copy_(torch.where(mask[:, None], 0.0, warmstart))
        return start

    @torch.compile
    def advance(self, env: Env):
        """An event: the step's failures counted at their frames' bins, each frame on, past the end restarting."""
        frames, bins = len(self.joint_pos), self.bins
        failed_bins = (self.frame * bins // frames).clamp(max=bins - 1)
        failures = torch.zeros(bins, device=env.device).scatter_add_(0, failed_bins, env.terminated.float())
        self.fail_rate.copy_(0.001 * failures + 0.999 * self.fail_rate)
        wrap = self.frame + 1 >= frames
        self.frame.copy_(torch.where(wrap, self.start(env, wrap), self.frame + 1))

    @torch.compile
    def tracking(self, env: Env, privileged: bool = False, state_estimation: bool = True) -> torch.Tensor:
        """Reference joints and anchor pose, velocities, joints, the action: the actor's noisy, `privileged` exact."""
        robot, frame, bodies, anchor = self.robot.data, self.frame, self.bodies, self.anchor
        ref_pos, ref_mat = self.body_pos_w[frame], self.body_mat_w[frame]
        body_pos, body_mat = robot.body_link_pos_w[:, bodies], robot.body_link_mat_w[:, bodies]
        if not privileged:  # the reference re-anchored to the anchor's position and heading, for the next rewards
            R_heading = body_mat[:, anchor] @ ref_mat[:, anchor].mT
            yaw = torch.atan2(R_heading[:, 1, 0], R_heading[:, 0, 0])
            zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
            R_yaw = torch.stack([yaw.cos(), -yaw.sin(), zero, yaw.sin(), yaw.cos(), zero, zero, zero, one], 1)
            R_yaw = R_yaw.view(env.num_envs, 1, 3, 3)
            origin = torch.cat([body_pos[:, anchor, :2], ref_pos[:, anchor, 2:]], 1)[:, None]
            self.anchored_pos.copy_(origin + (R_yaw @ (ref_pos - ref_pos[:, anchor, None])[..., None]).squeeze(-1))
            self.anchored_mat.copy_(R_yaw @ ref_mat)
        R_anchor_world = body_mat[:, anchor].mT
        anchor_pos = (R_anchor_world @ (ref_pos[:, anchor] - body_pos[:, anchor])[..., None]).squeeze(-1)
        anchor_ori = (R_anchor_world @ ref_mat[:, anchor])[..., :2].flatten(1)  # the reference anchor's, two columns
        ang_vel_b = robot.root_link_ang_vel_b
        imu_lin_vel_b = robot.root_link_lin_vel_b + torch.linalg.cross(ang_vel_b, self.imu_pos_b)
        command = torch.cat([self.joint_pos[frame], self.joint_vel[frame]], 1)
        if privileged:  # also the bodies' poses in the anchor's frame
            body_pos_b = (R_anchor_world[:, None] @ (body_pos - body_pos[:, anchor, None])[..., None]).flatten(1)
            body_ori_b = (R_anchor_world[:, None] @ body_mat)[..., :2].flatten(1)
            state = [anchor_pos, anchor_ori, body_pos_b, body_ori_b, imu_lin_vel_b, ang_vel_b]
            return torch.cat(
                [command, *state, robot.joint_pos - robot.default_joint_pos, robot.joint_vel, env.action], 1
            )
        sensed = [noisy(anchor_pos, 0.25)] if state_estimation else []  # the actor's: noisy, the encoders biased
        sensed.append(noisy(anchor_ori, 0.05))
        if state_estimation:
            sensed.append(noisy(imu_lin_vel_b, 0.5))
        sensed += [
            noisy(ang_vel_b, 0.2),
            noisy(robot.joint_pos_biased - robot.default_joint_pos, 0.01),
            noisy(robot.joint_vel, 0.5),
        ]
        return torch.cat([command, *sensed, env.action], 1)

    @staticmethod
    def forget(env: Env, step: int):
        """No curriculum; at step 0 (a fresh start, or `ppo.evaluate`) adaptive sampling forgets its failures."""
        if step == 0:
            env.component(Motion).fail_rate.zero_()

    @staticmethod
    def angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The angle (rad) of the rotation between rotation matrices `a` and `b` `(..., 3, 3)`."""
        twice_sin = torch.linalg.cross(a.mT, b.mT, dim=-1).sum(-2).norm(dim=-1)
        return torch.atan2(twice_sin, (a * b).sum((-2, -1)) - 1)  # 2 cos: trace(a b^T) - 1


def noisy(x: torch.Tensor, scale: float) -> torch.Tensor:
    """`x` plus uniform noise in [-`scale`, `scale`]."""
    return x + scale * (2 * torch.rand_like(x) - 1)


def survived(env: Env) -> torch.Tensor:
    """The episode's length where it timed out (the `timeout` termination's), so its mean over steps counts those."""
    return env.truncated * float(env.config.terminations["timeout"].params["steps"])


G1_TRACKING = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"robot": mdp.joint_driver},
    actions=Action(mdp.JointTarget.targets, device="robot"),
    observations={
        "policy": [Observation(Motion.tracking)],
        "critic": [Observation(Motion.tracking, privileged=True)],
    },
    components={
        "action": Use(mdp.JointTarget, biased=True, soft=0.9),
        "motion": Use(Motion, clip=MOTION),
        "push": Use(mdp.Push, push=PUSH),
    },
    rewards={  # `Motion`'s rewards
        "motion_global_root_pos": Reward(Motion.reward, weight=0.5, name="root_pos"),
        "motion_global_root_ori": Reward(Motion.reward, weight=0.5, name="root_ori"),
        "motion_body_pos": Reward(Motion.reward, weight=1.0, name="body_pos"),
        "motion_body_ori": Reward(Motion.reward, weight=1.0, name="body_ori"),
        "motion_body_lin_vel": Reward(Motion.reward, weight=1.0, name="body_lin_vel"),
        "motion_body_ang_vel": Reward(Motion.reward, weight=1.0, name="body_ang_vel"),
        "action_rate_l2": Reward(mdp.action_rate_l2, weight=-0.1),
        "joint_limit": Reward(mdp.joint_pos_limits, weight=-10.0, soft=0.9),
        "self_collisions": Reward(mdp.contact_force, weight=-10.0, sensor="robot/self_collision"),
        # metrics: the tracking errors and the success rate
        "mpkpe": Reward(Motion.reward, weight=0.0, name="mpkpe"),
        "r_mpkpe": Reward(Motion.reward, weight=0.0, name="r_mpkpe"),
        "joint_vel_error": Reward(Motion.reward, weight=0.0, name="joint_vel_error"),
        "ee_pos_error": Reward(Motion.reward, weight=0.0, name="ee_pos_error"),
        "ee_ori_error": Reward(Motion.reward, weight=0.0, name="ee_ori_error"),
        "success": Reward(survived, weight=0.0),
    },
    terminations={
        "fell": Termination(Motion.fallen),
        "diverged": Termination(mdp.diverged, max_speed=100.0),
        "timeout": Termination(mdp.time_out, time_out=True, steps=500),
    },
    resets={"motion": Reset(Motion.restart)},
    events={"push": Event(mdp.Push.apply), "advance": Event(Motion.advance)},
    curriculum=Motion.forget,
)
"""10 s episodes from perturbed frames of the dance, pushed every 1 to 3 s."""


G1_TRACKING_PROPRIO = replace(
    G1_TRACKING,
    observations={**G1_TRACKING.observations, "policy": [Observation(Motion.tracking, state_estimation=False)]},
)
"""The actor tracks without estimated anchor position or base linear velocity."""


__all__ = [
    "BODIES",
    "G1_TRACKING",
    "G1_TRACKING_PROPRIO",
    "MOTION",
    "Motion",
    "build_scene",
    "motion_path",
]
