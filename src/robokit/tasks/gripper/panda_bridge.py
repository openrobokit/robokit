"""Place a bridge over a staged tabletop assembly with the Franka Panda."""

import math

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene


DT = 0.05
HOME = (0, math.pi / 8, 0, -5 * math.pi / 8, 0, 3 * math.pi / 4, math.pi / 4, 0.04, 0.04)
GOAL = (0.135, 0.0, 0.048667, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
"""The bridge's pose seated on the uprights."""


def build_scene() -> Scene:
    """Build the table, staged peg and uprights, movable bridge and a separate reorientation cradle."""
    robot = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH)
    spec = mjcf_scene.build_scene_spec([(robot, (-0.615, 0, 0, 1, 0, 0, 0))], timestep=DT / 5)
    spec.geom("floor").pos[2] = -0.92
    world = spec.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX
    world.add_geom(type=box, pos=(-0.12, 0, -0.025), size=(0.6045, 1.209, 0.025), rgba=(0.52, 0.43, 0.32, 1))
    board = world.add_body(name="board", pos=(0.135, 0, 0.015))
    board.add_geom(type=box, size=(0.115, 0.115, 0.015), rgba=(0.31, 0.32, 0.34, 1))
    for y in (-0.096, 0, 0.096):
        board.add_geom(type=box, pos=(0, y, 0.02), size=(0.021, 0.011, 0.005), rgba=(0.42, 0.44, 0.47, 1))
    peg = world.add_body(name="peg", pos=(0.135, 0, 0.0585))
    peg.add_freejoint(name="peg")
    peg.add_geom(type=box, size=(0.0185, 0.1, 0.0185), density=850, rgba=(0.60, 0.37, 0.17, 1))
    for name, y in (("near_support", -0.068), ("far_support", 0.068)):
        support = world.add_body(name=name, pos=(0.135, y, 0.06375))
        support.add_freejoint(name=name)
        color = (0.22, 0.40, 0.55, 1)
        support.add_geom(type=box, pos=(0, 0, -0.02975), size=(0.04, 0.012, 0.004), density=850, rgba=color)
        for x in (-0.032, 0.032):
            support.add_geom(type=box, pos=(x, 0, 0.006), size=(0.008, 0.012, 0.032), density=850, rgba=color)
    cradle = world.add_body(name="cradle", pos=(0.05, 0.25, 0.0285))
    cradle.add_geom(type=box, pos=(0, 0, -0.0205), size=(0.064, 0.05, 0.008), rgba=(0.44, 0.46, 0.49, 1))
    for y in (-0.04, 0.04):
        cradle.add_geom(type=box, pos=(0, y, 0.006), size=(0.064, 0.01, 0.018), rgba=(0.44, 0.46, 0.49, 1))
    bridge = world.add_body(name="bridge", pos=(-0.13, 0.23, 0.0243335), quat=(0.5, 0.5, -0.5, 0.5))
    bridge.add_freejoint(name="bridge")
    color = (0.24, 0.53, 0.48, 1)
    bridge.add_geom(type=box, pos=(0, 0, 0.045), size=(0.015, 0.0805, 0.01), density=850, rgba=color)
    for y in (-0.067, 0.067):
        bridge.add_geom(type=box, pos=(0, y, 0.0106665), size=(0.014, 0.010, 0.0293335), density=850, rgba=color)

    joints = [spec.joint(f"panda_joint{i + 1}") for i in range(7)] + [spec.joint("panda_finger_joint1")]
    for joint in joints:
        limits = (-0.01, 0.04) if joint.name == "panda_finger_joint1" else joint.range
        actuator = spec.add_actuator(
            name=joint.name + "_drive",
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=limits,
            forcerange=(-100, 100),
        )
        actuator.set_to_position(kp=1000, kv=100)
    for name in ("panda_leftfinger", "panda_rightfinger"):
        for geom in spec.body(name).geoms:
            geom.friction[0] = 2.0
    parts = [spec.body(name) for name in ("peg", "near_support", "far_support", "bridge")]
    spec.add_key(name="home", qpos=[*HOME, *(v for body in parts for v in (*body.pos, *body.quat))], ctrl=HOME[:8])
    return Scene(spec, torch_stream=True, key="home", nconmax=96, njmax=352)


def _reset(env: Env, mask: torch.Tensor):
    data, robot, bridge = env.sim.data.torch, env.sim.entity("panda_"), env.sim.entity("bridge")
    q = robot.data.default_joint_pos.expand(env.num_envs, -1).clone()
    q[:, :7] += 0.02 * torch.randn_like(q[:, :7])
    q = q.clamp(*robot.data.soft_joint_pos_limits.T)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
    data.ctrl.copy_(torch.where(mask[:, None], q[:, :8], data.ctrl))
    T_world_bridge = bridge.data.default_root_state[:7].expand(env.num_envs, -1).clone()
    T_world_bridge[:, :2] += T_world_bridge.new_empty((env.num_envs, 2)).uniform_(-0.025, 0.025)
    bridge.write_root_link_pose_to_sim(T_world_bridge, mask)


def _action(env: Env, action: torch.Tensor) -> torch.Tensor:
    q = env.sim.entity("panda_").data.joint_pos
    return torch.cat((q[:, :7] + 0.1 * action[:, :7], 0.015 + 0.025 * action[:, 7:8]), dim=1)


def _state(env: Env) -> torch.Tensor:
    robot = env.sim.entity("panda_").data
    return torch.cat((robot.joint_pos, robot.joint_vel), dim=1)


class Bridge(Component):
    """The bridge's goal position."""

    def __init__(self, env: Env):
        self.goal = env.sim.data.torch.qpos.new_tensor(GOAL[:3])

    def placed(self, env: Env) -> torch.Tensor:
        """Whether the bridge is within 5 mm of its goal."""
        return (env.sim.entity("bridge").data.root_link_pos_w - self.goal).norm(dim=1) < 0.005


PANDA_ASSEMBLE_BRIDGE = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(_action, device="arm", clip=1.0),
    components={"bridge": Bridge},
    observations={group: [Observation(_state, pure=True)] for group in ("policy", "critic")},
    rewards={"placed": Reward(Bridge.placed, weight=1 / DT)},
    terminations={"placed": Termination(Bridge.placed), "timeout": Termination.after_steps(500)},
    resets={"sim": Reset(mdp.reset_sim), "scene": Reset(_reset)},
)

__all__ = ["PANDA_ASSEMBLE_BRIDGE"]
