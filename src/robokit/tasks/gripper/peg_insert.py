"""Seat a round peg in a close-fitting vertical socket with a pregrasped Panda."""

import math

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import mjcf_scene
from robokit.tasks.gripper.reach import PoseDriver, PoseTarget
from robokit.xform.warp.torch_wrappers import quaternion_invert, quaternion_multiply, quaternion_to_axis_angle


DT = 1 / 15
SOCKET_DEPTH = 0.025


PANDA_ASSEMBLY_HOME = (0.00161348, 0.43915388, -0.00164103, -2.03304118, 0.00112443, 2.47219424, 0.78464455)


def build_assembly_arm(wrist_force: bool = False) -> mujoco.MjSpec:
    """Create the Panda with compliant closing fingers and incremental position servos."""
    robot = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH, prefix="robot/")
    for body in robot.bodies:
        body.gravcomp = 1.0
    for geom in robot.geoms:
        geom.contype = geom.conaffinity = 0
    for side, sign in (("left", 1), ("right", -1)):
        robot.body(f"robot/panda_{side}finger").add_geom(
            name=f"robot/{side}_pad",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, sign * 0.0026, 0.046],
            size=[0.009, 0.0025, 0.011],
            contype=0,
            conaffinity=2,
            friction=[1.2, 0.01, 0.001],
            condim=4,
            group=3,
        )
    for joint in robot.joints:
        joint.damping[0] = joint.frictionloss = 0.0
        joint.armature = 0.1
    for i in (1, 2):
        finger = robot.joint(f"robot/panda_finger_joint{i}")
        finger.stiffness[0], finger.damping[0] = 2500.0, 40.0
    hand = robot.body(f"robot/{franka_panda.HAND_LINK_NAME}")
    hand.add_site(name="robot/tcp", pos=[0, 0, 0.107])
    spec = mjcf_scene.build_scene_spec([(robot, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))], timestep=1 / 120)
    if wrist_force:
        spec.add_sensor(
            name="robot/wrist_force",
            type=mujoco.mjtSensor.mjSENS_FORCE,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname="robot/tcp",
        )
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations, spec.option.ls_iterations = 12, 8
    for i, (stiffness, damping, limit) in enumerate([(800, 50, 87)] * 4 + [(250, 15, 12)] * 3, start=1):
        joint = spec.joint(f"robot/panda_joint{i}")
        drive = spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range,
            forcerange=[-limit, limit],
        )
        drive.set_to_position(kp=stiffness, kv=damping)
    return spec


def build_scene(wrist_force: bool = False) -> Scene:
    """Make a free 8 mm peg, a 25 mm-deep socket, and a Panda above the socket."""
    spec = build_assembly_arm(wrist_force)
    rod = spec.worldbody.add_body(name="peg", pos=[0.6, 0, 0.111], gravcomp=1.0)
    rod.add_freejoint(name="peg")
    rod.add_geom(
        name="rod",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.003993, 0.025, 0],
        mass=0.019,
        contype=2,
        conaffinity=1,
        friction=[1.0, 0.008, 0.001],
        rgba=[0.8, 0.65, 0.3, 1.0],
    )
    socket = spec.worldbody.add_body(name="socket", mocap=True, pos=[0.6, 0.0, 0.05])
    socket.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.025, 0], pos=[0, 0, -0.025])
    for i in range(16):
        angle = i * math.tau / 16
        socket.add_geom(
            name=f"wall{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.00805 * math.cos(angle), 0.00805 * math.sin(angle), SOCKET_DEPTH / 2],
            quat=[math.cos(angle / 2), 0, 0, math.sin(angle / 2)],
            size=[0.004, 0.0025, SOCKET_DEPTH / 2],
            friction=[0.25, 0.005, 0.001],
            solimp=[0.95, 0.995, 0.0001, 0.5, 2.0],
            rgba=[0.28, 0.39, 0.53, 1.0],
        )

    spec.add_key(
        name="home", qpos=[*PANDA_ASSEMBLY_HOME, 0.004, 0.004, 0.6, 0, 0.111, 1, 0, 0, 0], ctrl=PANDA_ASSEMBLY_HOME
    )
    return Scene(spec, key="home", njmax=192, nconmax=48, step_refresh=True)


class Assembly(Component):
    """The parts by name: entity `entity` with its `tcp` site and hand `tip`, the free `part`, the mocap `socket`."""

    def __init__(
        self, env: Env, part: str = "peg", socket: str = "socket", entity: str = "robot", tip: str = "robot/panda_hand"
    ):
        self.robot, self.part = env.sim.entity(entity), env.sim.entity(part)
        self.tcp, self.tip = self.robot.find_sites(["tcp"])[0], env.sim.mjm.body(tip).id
        self.socket = int(env.sim.mjm.body(socket).mocapid[0])
        self.noise = torch.zeros(env.num_envs, 3, device=env.device)
        """The socket's position error as the policy observes it, drawn at each reset."""


def reset(env: Env, mask: torch.Tensor):
    """Start with the peg between the closing fingers just above the socket's entrance."""
    mdp.reset_sim(env, mask)
    parts, data = env.component(Assembly), env.sim.data.torch
    robot, peg, socket = parts.robot, parts.part, parts.socket
    prior = data.mocap_pos[:, socket]
    offset = 0.016 * (2 * torch.rand_like(prior) - 1)
    offset[:, 2] = 0.0
    data.mocap_pos[:, socket] = torch.where(mask[:, None], prior.new_tensor((0.6, 0.0, 0.05)) + offset, prior)
    noise = parts.noise
    noise.copy_(torch.where(mask[:, None], 0.001 * torch.randn_like(noise), noise))
    home = robot.data.default_joint_pos.expand_as(robot.data.joint_pos)
    jitter = torch.zeros_like(home)
    jitter[:, :7] = 0.015 * (2 * torch.rand_like(jitter[:, :7]) - 1)
    q = home + jitter
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
    data.ctrl.copy_(torch.where(mask[:, None], q[:, :7], data.ctrl))
    env.sim.kinematics()
    tcp, tip = robot.data.site_pos_w[:, parts.tcp], parts.tip
    center = tcp + 0.009 * data.xmat[:, tip, :, 2]
    q_wxyz_world_peg = quaternion_multiply(
        data.xquat[:, tip].contiguous(), q.new_tensor((0.0, -1.0, 0.0, 0.0)).expand(env.num_envs, 4).contiguous()
    )
    peg.write_root_link_pose_to_sim(torch.cat((center, q_wxyz_world_peg), dim=1), mask)
    peg.write_root_link_velocity_to_sim(q.new_zeros((env.num_envs, 6)), mask)


class InsertTarget(Component):
    """Use damped joint targets to hold the peg upright while the policy moves its position and yaw."""

    def __init__(
        self, env: Env, ik: PoseTarget, assembly: Assembly, height: float = SOCKET_DEPTH, clockwise: bool = False
    ):
        self.ik, self.assembly = ik, assembly
        self.clockwise = clockwise
        self.filtered = torch.zeros(env.num_envs, 6, device=env.device)
        self.up = self.filtered.new_tensor((0.0, 0.0, height))

    def reset(self, mask: torch.Tensor):
        self.filtered.masked_fill_(mask[:, None], 0.0)
        if self.clockwise:
            self.filtered[:, 5].masked_fill_(mask, -1.0)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Resolve the current position and yaw request to servo targets."""
        self.filtered.lerp_(action, 0.2)
        parts, data = self.assembly, env.sim.data.torch
        tip = parts.tip
        tcp = parts.robot.data.site_pos_w[:, parts.tcp]
        entrance = data.mocap_pos[:, parts.socket] + self.up + parts.noise
        delta = (tcp - entrance + 0.02 * self.filtered[:, :3]).clamp(-0.05, 0.05) + entrance - tcp
        R_world_tip = data.xmat[:, tip]
        yaw_delta = -0.5 * (1 + self.filtered[:, 5]) if self.clockwise else self.filtered[:, 5]
        yaw = (torch.atan2(R_world_tip[:, 1, 0], R_world_tip[:, 0, 0]) + 0.097 * yaw_delta) / 2
        zero = torch.zeros_like(yaw)
        q_wxyz_world_goal = torch.stack((zero, yaw.cos(), yaw.sin(), zero), dim=1)
        rotation = quaternion_multiply(q_wxyz_world_goal, quaternion_invert(data.xquat[:, tip].contiguous()))
        return self.ik.solve(env, tcp, delta, quaternion_to_axis_angle(rotation))


def observation(env: Env, critic: bool = False, height: float = SOCKET_DEPTH) -> torch.Tensor:
    """Fingertip state relative to the socket, with privileged part state in the critic."""
    parts, data = env.component(Assembly), env.sim.data.torch
    robot = parts.robot.data
    tcp, tip = parts.tcp, parts.tip
    target = data.mocap_pos[:, parts.socket]
    pos = robot.site_pos_w[:, tcp]
    entrance = target + pos.new_tensor((0, 0, height))
    velocity = torch.cat((robot.site_lin_vel_w[:, tcp], data.cvel[:, tip, :3]), dim=1)
    velocity = torch.where(env.steps[:, None] > 0, velocity, 0.0)
    values = [pos - entrance - parts.noise, data.xquat[:, tip], velocity]
    if critic:
        part_id = parts.part.root_body
        part, q_wxyz_world_part = data.xpos[:, part_id], data.xquat[:, part_id]
        values = [pos, *values[1:], robot.joint_pos[:, :7], part, part - entrance, q_wxyz_world_part,
                  target, data.mocap_quat[:, parts.socket]]  # fmt: skip
    return torch.cat((*values, env.component(InsertTarget).filtered), dim=1)


def insertion(env: Env, success_only: bool = False) -> torch.Tensor:
    """Score seating the tip at the bottom of the socket while matching its axis."""
    parts, data = env.component(Assembly), env.sim.data.torch
    socket = data.mocap_pos[:, parts.socket]
    peg = parts.part.root_body
    axis = data.xmat[:, peg, :, 2]
    bottom = data.xpos[:, peg] - 0.025 * axis
    offset = bottom - socket
    centered = offset[:, :2].norm(dim=1) < 0.0025
    upright = axis[:, 2] > 0.999
    seated = centered & upright & (offset[:, 2].abs() <= 0.001)
    if success_only:
        return seated
    offsets = (
        offset[:, None]
        + axis.new_tensor((0, 0.05, 0.1, 0.15))[None, :, None] * (axis - axis.new_tensor((0, 0, 1)))[:, None]
    )
    dist = offsets.norm(dim=2).mean(dim=1)
    shaped = (2 * (dist * 5).cosh() + 4).reciprocal()
    shaped += (2 * (dist * 50).cosh() + 2).reciprocal() + (2 * (dist * 100).cosh()).reciprocal()
    engaged = centered & upright & (offset[:, 2] < 0.9 * SOCKET_DEPTH)
    return shaped + engaged + seated


PANDA_PEG_INSERT = EnvConfig(
    num_envs=4096,
    dt=DT,
    scene=build_scene,
    devices={"arm": PoseDriver},
    actions=Action(InsertTarget.targets, device="arm", clip=1),
    components={"assembly": Assembly, "ik": PoseTarget, "action": InsertTarget},
    observations={group: [Observation(observation, critic=group == "critic")] for group in ("policy", "critic")},
    rewards={"insertion": Reward(insertion, weight=1 / DT)},
    terminations={"timeout": Termination.after_steps(150)},
    resets={"parts": Reset(reset)},
)
