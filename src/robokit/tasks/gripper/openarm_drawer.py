"""Open the lower drawer of a cabinet with an OpenArm."""

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import openarm
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver
from robokit.tasks.gripper.openarm_lift import build_arm_spec, joint_target


def build_scene() -> Scene:
    """Build a cabinet with a spring-loaded lower drawer and a pull handle."""
    scene = build_arm_spec(1 / 60, 0.0)
    cabinet = scene.worldbody.add_body(name="cabinet", pos=(0.7, 0, 0.3))
    box = mujoco.mjtGeom.mjGEOM_BOX
    for name, position, size in (
        ("left", (0, 0.279, 0), (0.23, 0.009, 0.29)),
        ("right", (0, -0.279, 0), (0.23, 0.009, 0.29)),
        ("back", (0.222, 0, 0), (0.009, 0.27, 0.29)),
        ("top", (0, 0, 0.294), (0.24, 0.288, 0.009)),
        ("base", (0, 0, -0.28), (0.23, 0.27, 0.009)),
        ("doors", (-0.237, 0, -0.096), (0.008, 0.278, 0.188)),
        ("upper_drawer", (-0.237, 0, 0.239), (0.008, 0.278, 0.048)),
    ):
        cabinet.add_geom(
            name=name, type=box, pos=position, size=size, contype=2, conaffinity=1, rgba=(0.73, 0.64, 0.50, 1)
        )
    drawer = cabinet.add_body(name="drawer", pos=(-0.038625, 0, 0.1409625))
    drawer.add_joint(
        name="drawer", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(-1, 0, 0), range=(0, 0.4), stiffness=10, damping=1
    )
    for name, position, size in (
        ("drawer_front", (-0.198, 0, 0), (0.009, 0.279, 0.048)),
        ("drawer_floor", (0, 0, -0.041), (0.189, 0.269, 0.007)),
        ("drawer_left", (0, -0.264, -0.007), (0.189, 0.006, 0.031)),
        ("drawer_right", (0, 0.264, -0.007), (0.189, 0.006, 0.031)),
        ("drawer_back", (0.189, 0, -0.007), (0.007, 0.264, 0.031)),
    ):
        drawer.add_geom(
            name=name, type=box, pos=position, size=size, contype=2, conaffinity=1, rgba=(0.71, 0.63, 0.53, 1)
        )
    for name, position, size in (
        ("pull", (-0.227, 0, 0.005), (0.006, 0.063, 0.008)),
        ("pull_left", (-0.216, -0.054, 0.005), (0.010, 0.008, 0.008)),
        ("pull_right", (-0.216, 0.054, 0.005), (0.010, 0.008, 0.008)),
    ):
        drawer.add_geom(
            name=name,
            type=box,
            pos=position,
            size=size,
            contype=2,
            conaffinity=1,
            priority=1,
            friction=(2.125, 0.01, 0.001),
            rgba=(0.34, 0.34, 0.35, 1),
        )
    drawer.add_site(name="handle", pos=(-0.222, 0, 0.005), quat=(0.5, 0.5, 0.5, 0.5), size=(0.003, 0, 0))
    scene.body(f"robot/{openarm.TCP_LINK_NAME}").add_site(name="robot/gripper", pos=(0, 0, -0.005), size=(0.003, 0, 0))
    for finger, offset in (("left", -0.005), ("right", 0.005)):
        scene.body(f"robot/openarm_{finger}_finger").add_site(
            name=f"{finger}_tip", pos=(0, offset, 0.075), size=(0.003, 0, 0)
        )
    scene.add_key(name="home", qpos=(*openarm.HOME, 0), ctrl=openarm.HOME[:8])
    return Scene(scene, key="home", nconmax=80, njmax=250, step_refresh="kinematics")


def reset_arm(env: Env, mask: torch.Tensor):
    """Perturb joint positions within their limits before the gripper drive engages."""
    robot = env.sim.entity("robot")
    q = robot.data.default_joint_pos + 0.2 * (torch.rand_like(robot.data.joint_pos) - 0.5)
    q = q.clamp(*robot.data.soft_joint_pos_limits.T)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
    ctrl = env.sim.data.torch.ctrl
    ctrl.copy_(torch.where(mask[:, None], q[:, robot.actuated_ids], ctrl))


def observation(env: Env) -> torch.Tensor:
    """Observe arm and drawer state, handle displacement and the previous action."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    qadr, vadr = int(mjm.joint("drawer").qposadr[0]), int(mjm.joint("drawer").dofadr[0])
    q, qd = mdp.joint_pos(env), mdp.joint_vel(env)
    # Keep the two fixed hand-frame joints in the policy layout.
    fixed = torch.zeros_like(q[:, :2])
    return torch.cat(
        (
            q,
            fixed,
            qd,
            fixed,
            data.qpos[:, qadr : qadr + 1],
            data.qvel[:, vadr : vadr + 1],
            data.site_xpos[:, mjm.site("handle").id] - data.site_xpos[:, mjm.site("robot/gripper").id],
            env.action,
        ),
        dim=1,
    )


def grasp_and_open(env: Env) -> torch.Tensor:
    """Reward reaching the handle, aligning the grasp and pulling the drawer."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    gripper, handle_id = mjm.site("robot/gripper").id, mjm.site("handle").id
    handle = data.site_xpos[:, handle_id]
    distance = (handle - data.site_xpos[:, gripper]).norm(dim=1)
    approach = 2.0 * (1 + distance.square()).reciprocal().square() * (1 + (distance <= 0.2))
    R_world_gripper, R_world_handle = data.site_xmat[:, gripper], data.site_xmat[:, handle_id]
    facing = -(R_world_gripper[:, :, 2] * R_world_handle[:, :, 0]).sum(1)
    alignment = -(R_world_gripper[:, :, 0] * R_world_handle[:, :, 1]).sum(1)
    rotation = 0.25 * (facing * facing.abs() + alignment * alignment.abs())
    height = data.site_xpos[:, (mjm.site("left_tip").id, mjm.site("right_tip").id), 2] - handle[:, 2:3]
    straddle = ((height[:, 0] > 0) & (height[:, 1] < 0)).float()
    fingers_near = straddle * (0.525 - 5.0 * height.abs().sum(1))
    closed = 0.5 * (distance <= 0.03) * (0.044 - env.sim.entity("robot").data.joint_pos[:, -2:]).sum(1)
    opened = data.qpos[:, int(mjm.joint("drawer").qposadr[0])]
    milestones = 0.5 * (opened > 0.01) + straddle * ((opened > 0.2).float() + (opened > 0.3))
    return approach + rotation + fingers_near + closed + 7.5 * opened * (1 + straddle) + milestones


def joint_speed(env: Env) -> torch.Tensor:
    """The joints' squared velocities, summed."""
    return mdp.joint_vel(env).square().sum(1)


OPENARM_DRAWER = EnvConfig(
    num_envs=4096,
    dt=1 / 60,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(joint_target, device="arm", scale=1.0),
    observations={group: [Observation(observation, pure=True)] for group in ("policy", "critic")},
    rewards={
        "drawer": Reward(grasp_and_open, weight=1.0),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.01),
        "joint_speed": Reward(joint_speed, weight=-0.0001),
    },
    terminations={"timeout": Termination.after_steps(480)},
    resets={"sim": Reset(mdp.reset_sim), "arm": Reset(reset_arm)},
)
