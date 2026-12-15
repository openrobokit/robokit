"""Go1 getup: a Unitree Go1 dropped in a random pose learns to stand up in MuJoCo Warp; `GO1_GETUP` is its config."""

import math
from typing import Literal

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.quadrupeds import unitree_go1
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, Sim, SimDriver, mjcf_scene


STAND = (0.1, 0.9, -1.8, -0.1, 0.9, -1.8) * 2  # rad: the standing joint angles, legs FR, FL, RR, RL
HEIGHT = 0.275  # m: the IMU's standing height


def build_scene() -> Scene:
    """The Go1 on a floor, 4 ms Euler steps with 1 solver iteration, PD joint targets, its physics randomized."""
    robot_spec = mjcf_scene.build_robot_spec(unitree_go1.MJCF_PATH, prefix="robot/")
    scene_spec = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))])
    scene_spec.geom("floor").friction = (0.6, 0.005, 1e-4)
    scene_spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    # feet and floor with 3D contacts, the floor's friction winning; the rest frictionless
    for geom in scene_spec.geoms:
        geom.condim = 3 if geom.name == "floor" or geom.name.endswith("_foot_collision") else 1
        geom.priority = 1 if geom.name == "floor" else 0
    for actuator in list(scene_spec.actuators):  # replaced by position actuators in joint order
        scene_spec.delete(actuator)
    for leg in ("FR", "FL", "RR", "RL"):
        for part, frictionloss, force in (("hip", 0.3, 23.7), ("thigh", 0.3, 23.7), ("calf", 1.0, 35.55)):
            joint = scene_spec.joint(f"robot/{leg}_{part}_joint")
            joint.damping = [0.5, 0.0, 0.0]
            joint.armature = 0.005
            joint.frictionloss = frictionloss
            actuator = scene_spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            actuator.set_to_position(kp=35.0)
            actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            actuator.forcerange = [-force, force]
            actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            actuator.ctrlrange = joint.range
    # the scene's only sensors, at the IMU site: gyro, accelerometer, local linear and global angular velocity
    sensors = {
        "gyro": mujoco.mjtSensor.mjSENS_GYRO,
        "accelerometer": mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        "velocimeter": mujoco.mjtSensor.mjSENS_VELOCIMETER,
        "angular_velocity": mujoco.mjtSensor.mjSENS_FRAMEANGVEL,
    }
    for name, sensor_type in sensors.items():
        scene_spec.add_sensor(name=name, type=sensor_type, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="robot/imu")
    scene_spec.add_key(name="home", qpos=[0.0, 0.0, 0.278, 1.0, 0.0, 0.0, 0.0, *STAND], ctrl=STAND)
    physics = SceneConfig(
        timestep=0.004, integrator=mujoco.mjtIntegrator.mjINT_EULER, iterations=1, ls_iterations=5, ccd_iterations=20
    )
    return Scene(physics.apply(scene_spec), setup=_setup, torch_stream=True, key="home", njmax=250, nconmax=30)


def _setup(sim: Sim) -> None:
    """Randomize floor and joint friction, armature, zero pose, link masses, and the trunk's mass and center."""
    mjm, robot = sim.mjm, sim.entity("robot")  # its task's soft joint limits: 95% of each range is penalty-free
    joints = len(robot.joint_names)
    sim.set_random("geom_friction", (mjm.geom("floor").id, 0), 0.4, 1.0)
    dofs = (robot.data.joint_v_adr.tolist(),)
    sim.set_random("dof_frictionloss", dofs, [0.9] * joints, [1.1] * joints, scale=True)
    sim.set_random("dof_armature", dofs, [1.0] * joints, [1.05] * joints, scale=True)
    sim.set_random("qpos0", (robot.data.joint_q_adr.tolist(),), [-0.05] * joints, [0.05] * joints, add=True)  # rad
    sim.set_random("body_mass", (slice(None),), [0.9] * mjm.nbody, [1.1] * mjm.nbody, scale=True)
    sim.set_random("body_ipos", (robot.root_body,), [-0.05] * 3, [0.05] * 3, add=True)  # m
    sim.set_random("body_mass", (robot.root_body,), -1.0, 1.0, add=True)  # kg; then set_const for all the above


class Pool(Component):
    """A reset draws each world's state from `size` x `num_envs` states, each settled for 0.5 s from its start.

    Args:
        size: The pool's size in multiples of `num_envs`.
        drop: The share of starts dropped in a random pose and joint angles; the rest start at home.
        height: Drop height in meters.
        root_velocity: Half-width of the uniform initial root velocity distribution.
    """

    def __init__(self, env: Env, size: int = 16, drop: float = 0.6, height: float = 0.5, root_velocity: float = 0.5):
        n, device, robot, sim = env.num_envs, env.device, env.sim.entity("robot"), env.sim
        data = sim.data.torch
        self.state = [data.qpos, data.qvel, data.sensordata, data.actuator_force]  # what a reset restores
        low, high = torch.tensor(sim.mjm.jnt_range[robot.joint_ids], device=device, dtype=torch.float32).T
        t_world_drop = torch.tensor([0.0, 0.0, height], device=device).expand(n, 3)
        pool = []
        for _ in range(size):
            dropped = torch.rand(n, 1, device=device) < drop
            q_wxyz_world_drop = torch.randn(n, 4, device=device)  # a uniform rotation, once normalized
            q_wxyz_world_drop = q_wxyz_world_drop / (q_wxyz_world_drop.norm(dim=1, keepdim=True) + 1e-6)
            T_world_drop = torch.cat([t_world_drop, q_wxyz_world_drop], 1)
            robot.write_root_link_pose_to_sim(torch.where(dropped, T_world_drop, robot.data.default_root_state[:7]))
            joint_pos = low + (high - low) * torch.rand(n, len(low), device=device)
            joint_pos = torch.where(dropped, joint_pos, robot.data.default_joint_pos)
            robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
            robot.write_root_link_velocity_to_sim(
                root_velocity * (2 * torch.rand(n, 6, device=device) - 1)
            )  # m/s, rad/s
            env.devices["robot"].send_command(joint_pos)
            data.qacc_warmstart.zero_()
            for _ in range(round(0.5 / env.dt)):
                sim.step()
            pool.append(torch.cat([field.clone() for field in self.state], 1))
        self.pool, self.widths = torch.cat(pool), [field.shape[1] for field in self.state]

    @torch.compile
    def draw(self, env: Env, mask: torch.Tensor):
        """The reset: the worlds `mask` marks at states drawn from the pool."""
        drawn = self.pool[torch.randint(len(self.pool), (env.num_envs,), device=env.device)]
        for field, value in zip(self.state, drawn.split(self.widths, 1)):
            field.copy_(torch.where(mask[:, None], value, field))
        warmstart = env.sim.data.torch.qacc_warmstart
        warmstart.copy_(torch.where(mask[:, None], 0.0, warmstart))


class Standing(Component):
    """1 where upright within 5 mm of the standing height, a metric; the step's rewards (`rewards`); the IMU's site."""

    def __init__(self, env: Env):
        self.robot = env.sim.entity("robot")
        self.imu = self.robot.find_sites(["imu"])[0]  # on the trunk, its axes the trunk's
        self.value = torch.zeros(env.num_envs, device=env.device)
        names = ("orientation", "torso_height", "posture", "stand_still", "torques")
        self.rewards = {name: torch.zeros(env.num_envs, device=env.device) for name in names}

    def metric(self, env: Env) -> torch.Tensor:
        """1 where standing, else 0."""
        return self.value

    def reward(
        self, env: Env, name: Literal["orientation", "torso_height", "posture", "stand_still", "torques"]
    ) -> torch.Tensor:
        """Reward `name`, from this step."""
        return self.rewards[name]

    @torch.compile
    def privileged(self, env: Env) -> torch.Tensor:
        """The IMU's 4 readings, the joint angles, velocities and actuator forces, and the IMU's height."""
        robot, data = self.robot.data, env.sim.data.torch
        height = robot.site_pos_w[:, self.imu, 2:]
        return torch.cat([data.sensordata, robot.joint_pos, robot.joint_vel, data.actuator_force, height], 1)

    @torch.compile
    def step(self, env: Env):
        robot = self.robot.data
        gravity_b = robot.projected_gravity_b
        tilt = (gravity_b[:, :2] ** 2).sum(1) + (gravity_b[:, 2] + 1.0) ** 2  # gravity's from (0, 0, -1), squared
        height = robot.site_pos_w[:, self.imu, 2].clamp(max=HEIGHT)  # the IMU's, up to the standing height
        self.value.copy_((tilt < 0.01) & (HEIGHT - height < 0.005))
        torque = env.sim.data.torch.actuator_force
        rewards = {
            "orientation": torch.exp(-2.0 * tilt),  # 1 upright
            "torso_height": height.exp() - 1.0,
            "posture": (tilt < 0.01) * torch.exp(-0.5 * ((robot.joint_pos - robot.default_joint_pos) ** 2).sum(1)),
            "stand_still": self.value * torch.exp(-0.5 * (env.action**2).sum(1)),
            "torques": torque.norm(dim=1) + torque.abs().sum(1),  # the actuator forces' norm plus their absolute sum
        }
        for name, value in rewards.items():  # in place, as all state: CUDA graphs may replay the step
            self.rewards[name].copy_(value)


def gyro(env: Env) -> torch.Tensor:
    """The IMU's gyro reading `(num_envs, 3)` (rad/s)."""
    return env.sim.get_sensor("gyro")


POLICY = [  # gyro, gravity, joint angles from standing and joint velocities, uniformly noisy; the last action
    Observation(gyro, noise=0.2),
    Observation(mdp.projected_gravity, noise=0.05),
    Observation(mdp.joint_pos, noise=0.03),
    Observation(mdp.joint_vel, noise=1.5),
    Observation(mdp.last_action, previous=True),
]
GO1_GETUP = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(mdp.relative_target, device="robot", clip=1.0, scale=0.5),  # the joints + 0.5 x the action
    observations={"policy": POLICY, "critic": [*POLICY, Observation(Standing.privileged)]},
    components={"action_rate": mdp.ActionRate, "standing": Standing, "pool": Use(Pool, size=16, drop=0.6)},
    rewards={
        "orientation": Reward(Standing.reward, weight=1.0, name="orientation"),
        "torso_height": Reward(Standing.reward, weight=1.0, name="torso_height"),
        "posture": Reward(Standing.reward, weight=1.0, name="posture"),
        "stand_still": Reward(Standing.reward, weight=1.0, name="stand_still"),
        "action_rate": Reward(mdp.ActionRate.penalty, weight=-0.001),
        "dof_pos_limits": Reward(mdp.joint_pos_limits, weight=-0.1, soft=0.95),
        "torques": Reward(Standing.reward, weight=-1e-5, name="torques"),
        "dof_acc": Reward(mdp.joint_acc_l2, weight=-2.5e-7),
        "dof_vel": Reward(mdp.joint_vel_limits, weight=-0.1, limit=2 * math.pi),
        "standing": Reward(Standing.metric, weight=0.0),  # a metric, and the rewards above
    },
    terminations={
        "diverged": Termination(mdp.diverged),
        "timeout": Termination(mdp.time_out, time_out=True, steps=300),
    },
    resets={"pool": Reset(Pool.draw)},
    reward_clip=(0.0, 1e4),
)
"""6 s episodes from a pool of settled drops; the reward clipped to [0, 1e4] per step."""


__all__ = ["GO1_GETUP", "build_scene"]
