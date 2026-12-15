"""A Unitree Go1 balances on its front or hind feet as `GO1_HANDSTAND` and `GO1_FOOTSTAND`."""

from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.quadrupeds import unitree_go1
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, Sim, SimDriver, mjcf_scene


LEGS = ("FR", "FL", "RR", "RL")  # leg order
# the front legs' hip, thigh and calf geoms: on the floor, they end an episode
FRONT = tuple(
    f"{leg}_{part}_collision{k}"
    for leg in ("FL", "FR")
    for part, k in (("calf", 1), ("calf", 2), ("thigh", 1), ("thigh", 2), ("thigh", 3), ("hip", ""))
)


def build_scene(feet_only: bool = False, bumps: bool = False) -> Scene:
    """The Go1 with 4 ms Euler steps, PD joint targets and optional contact with its non-foot links."""
    robot_spec = mjcf_scene.build_robot_spec(unitree_go1.MJCF_PATH, prefix="robot/")
    scene_spec = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))], floor=not bumps)
    if bumps:
        h = np.random.default_rng(0).random((101, 101))
        h = (2 * h + np.roll(h, 1, 0) + np.roll(h, 1, 1)) / 4
        scene_spec.add_hfield(name="bumps", size=(10, 10, 0.05, 1), nrow=101, ncol=101, userdata=h.ravel().tolist())
        scene_spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="bumps")
    scene_spec.geom("floor").friction = (1.0 if bumps else 0.6, 0.005, 1e-4)
    scene_spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    # feet and floor with 3D contacts, the floor's friction winning; the rest frictionless
    for geom in scene_spec.geoms:
        geom.condim = 3 if geom.name == "floor" or geom.name.endswith("_foot_collision") else 1
        geom.priority = 1 if geom.name == "floor" else 0
        if feet_only:
            geom.contype = int(geom.name == "floor")
            geom.conaffinity = int(geom.name.endswith("_foot_collision"))
            if geom.conaffinity:
                geom.size[0] = 0.023
                geom.solimp = (0.9, 0.95, 0.023, 0.5, 2.0)
    for actuator in list(scene_spec.actuators):  # replaced by position actuators in joint order
        scene_spec.delete(actuator)
    for leg in LEGS:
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
    scene_spec.add_sensor(
        name="accelerometer",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="robot/imu",
    )
    floor = (mujoco.mjtObj.mjOBJ_GEOM, "floor")
    for leg in LEGS:  # each foot's contact flag against the floor
        foot = (mujoco.mjtObj.mjOBJ_GEOM, f"robot/{leg}_foot_collision")
        mjcf_scene.build_contact_sensor(scene_spec, f"foot_contact_{leg}_found", foot, floor, reduce="mindist")
    if not feet_only:
        for part in FRONT:  # each front-leg geom's contact flag against the floor
            geom = (mujoco.mjtObj.mjOBJ_GEOM, f"robot/{part}")
            mjcf_scene.build_contact_sensor(scene_spec, f"leg_contact_{part}_found", geom, floor, reduce="mindist")
    home = [0.1, 0.9, -1.8, -0.1, 0.9, -1.8] * 2  # standing joint angles (rad), in leg order
    scene_spec.add_key(name="home", qpos=[0.0, 0.0, 0.35 if bumps else 0.278, 1.0, 0.0, 0.0, 0.0, *home], ctrl=home)
    physics = SceneConfig(
        timestep=0.004, integrator=mujoco.mjtIntegrator.mjINT_EULER, iterations=1, ls_iterations=5, ccd_iterations=20
    )
    # sensors "foot_contact" (the feet's floor contacts), "leg_contact" (the front legs', not feet_only)
    return Scene(
        physics.apply(scene_spec),
        setup=None if feet_only else _setup,
        torch_stream=True,
        key="home",
        njmax=200,
        nconmax=30,
    )


def _setup(sim: Sim) -> None:
    """Randomize floor and joint friction, armature, zero pose, link masses, and the trunk's mass and center."""
    mjm, robot = sim.mjm, sim.entity("robot")
    trunk = robot.find_bodies(["trunk"])[0]
    sim.set_random("geom_friction", (mjm.geom("floor").id, 0), 0.4, 1.0)
    dofs = robot.data.joint_v_adr.tolist()
    frictionloss = mjm.dof_frictionloss[dofs]
    sim.set_random("dof_frictionloss", (dofs,), 0.9 * frictionloss, 1.1 * frictionloss)
    armature = mjm.dof_armature[dofs]
    sim.set_random("dof_armature", (dofs,), armature, 1.05 * armature)
    joints = len(robot.joint_names)
    sim.set_random("qpos0", (robot.data.joint_q_adr.tolist(),), [-0.05] * joints, [0.05] * joints, add=True)  # rad
    sim.set_random("body_ipos", (robot.body_ids[trunk],), [-0.05] * 3, [0.05] * 3, add=True)  # m
    mass = mjm.body_mass[robot.body_ids]
    sim.set_random("body_mass", (robot.body_ids,), 0.9 * mass, 1.1 * mass)
    sim.set_random("body_mass", (robot.body_ids[trunk],), -1.0, 1.0, add=True)  # kg


class Delta(Component):
    """Joint targets moved by `scale` x the action clipped to [-1, 1] each step, from home after a reset."""

    def __init__(self, env: Env, scale: float = 0.3):
        self.env, self.scale, self.target = env, scale, torch.zeros_like(env.action)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action's targets, moved in place."""
        return self.target.add_(self.scale * env.action)  # in place, as all state: CUDA graphs may replay the step

    def reset(self, mask: torch.Tensor):
        self.target.copy_(torch.where(mask[:, None], self.env.sim.entity("robot").data.default_joint_pos, self.target))


class Trunk(Component):
    """The trunk's body and the IMU's site on it (its frame the trunk's), indices into the robot's; the IMU's offset."""

    def __init__(self, env: Env):
        robot = env.sim.entity("robot")
        self.robot, self.trunk, self.imu = robot, robot.find_bodies(["trunk"])[0], robot.find_sites(["imu"])[0]
        offset = env.sim.mjm.site_pos[robot.site_ids[self.imu]][None]
        self.offset = torch.tensor(offset, device=env.device, dtype=torch.float32)
        """The IMU's position on the base `(1, 3)`."""

    @torch.compile
    def privileged(self, env: Env) -> torch.Tensor:
        """Clean velocities, acceleration, joints, joint torques (zero after a reset, at rest), the trunk's height."""
        robot = self.robot.data
        ang_vel_b = robot.root_link_ang_vel_b
        imu_lin_vel_b = robot.root_link_lin_vel_b + torch.linalg.cross(ang_vel_b, self.offset)
        acceleration = env.sim.get_sensor("accelerometer")
        joint_torque = torch.where(env.steps.eq(0)[:, None], 0.0, robot.qfrc_actuator)  # stale after a reset
        height = robot.site_pos_w[:, self.imu, 2:]
        ang_vel_w = robot.root_link_vel_w[:, 3:]
        sensed = [ang_vel_b, acceleration, imu_lin_vel_b, ang_vel_w, robot.joint_pos, robot.joint_vel, joint_torque]
        return torch.cat([*sensed, height], 1)

    @torch.compile
    def height(self, env: Env, target: float = 0.55) -> torch.Tensor:
        """exp(the IMU's height up to `target` (m) - `target`)."""
        return torch.exp(self.robot.data.site_pos_w[:, self.imu, 2].clamp(max=target) - target)

    @torch.compile
    def orientation(self, env: Env, forward_z: float = -1.0) -> torch.Tensor:
        """Score the trunk's forward axis against the vertical direction `forward_z`."""
        z = self.robot.data.body_link_mat_w[:, self.trunk, 2, 0]
        return (0.5 + 0.5 * forward_z * z).square()


POLICY = [  # the IMU's velocity, angular velocity, gravity, joint angles from home and velocities, noisy; the last action
    Observation(mdp.base_lin_vel, noise=0.1, point="robot/imu"),
    Observation(mdp.base_ang_vel, noise=0.2),
    Observation(mdp.projected_gravity, noise=0.05),
    Observation(mdp.joint_pos, noise=0.01),
    Observation(mdp.joint_vel, noise=1.5),
    Observation(mdp.last_action, previous=True),
]
GO1_HANDSTAND = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(Delta.targets, device="robot", clip=1.0),
    observations={"policy": POLICY, "critic": [*POLICY, Observation(Trunk.privileged)]},
    components={"action": Use(Delta, scale=0.3), "trunk": Trunk},
    rewards={
        "height": Reward(Trunk.height, weight=1.0, target=0.55),
        "orientation": Reward(Trunk.orientation, weight=1.0),
        "contact": Reward(mdp.contact, weight=-0.1, sensor="foot_contact"),  # a foot on the floor
        "dof_pos_limits": Reward(mdp.joint_pos_limits, weight=-0.5, soft=0.9),
        "pose": Reward(mdp.joint_deviation, weight=-0.1, joints=(6, 7, 8, 9, 10, 11)),  # the hind legs: RR, RL
    },
    terminations={
        "fell": Termination(mdp.tilted, up=-0.25, body="trunk"),  # the trunk upside down
        "legs": Termination(mdp.contact, sensor="leg_contact"),  # a front leg's hip, thigh or calf on the floor
        "diverged": Termination(mdp.diverged),
        "timeout": Termination(mdp.time_out, time_out=True, steps=500),
    },
    resets={  # at home and at rest, the base moved and moving up to 0.5 (m, m/s, rad/s), turned at random
        "base": Reset(mdp.reset_base, xy=0.5, yaw=3.14, velocity=0.5),
        "joints": Reset(mdp.reset_joints),
    },
    reward_clip=(0.0, 1e4),
)
"""10 s episodes from home, moved and turned; the reward clipped to [0, 1e4] per step."""


GO1_FOOTSTAND = replace(
    GO1_HANDSTAND,
    rewards={
        **GO1_HANDSTAND.rewards,
        "height": Reward(Trunk.height, weight=1.0, target=0.53),
        "orientation": Reward(Trunk.orientation, weight=1.0, forward_z=1.0),
        "pose": Reward(mdp.joint_deviation, weight=-0.1, joints=(0, 1, 2, 3, 4, 5)),
    },
)
"""Balance on the hind feet with the trunk raised while the front legs stay close to their home angles."""

__all__ = ["GO1_FOOTSTAND", "GO1_HANDSTAND", "build_scene"]
