"""Turn and carry a box between two tables using the fixed-base Unitree G1."""

from dataclasses import replace
from math import pi, sqrt
from typing import Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch
import warp as wp

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import RenderConfig, SimDriver, mjcf_scene
from robokit.tasks.gripper.g1_apple import JOINTS, Drives, build_upper_body, cameras


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Place both tables and the free cardboard box around the shared upper-body articulation."""
    spec = build_upper_body(-0.1)
    world = spec.worldbody
    box_type = mujoco.mjtGeom.mjGEOM_BOX
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01), friction=(0.3, 0.005, 0.0001))
    table_height = 0.630612274
    for side, y in (("source", -0.66), ("destination", 0.66)):
        world.add_geom(
            name=f"{side}_table",
            type=box_type,
            pos=(0, y, table_height / 2),
            size=(1.658057143 / 2, 0.829028571 / 2, table_height / 2),
            friction=(0.3, 0.005, 0.0001),
            rgba=(0.54, 0.43, 0.30, 1),
        )
    box = world.add_body(name="box", pos=(-0.1, -0.37, 0.7508))
    box.add_freejoint(name="box_free")
    box.add_geom(
        name="cardboard_box",
        type=box_type,
        size=(0.18, 0.12, 0.12),
        density=200,
        friction=(0.3, 0.005, 0.0001),
        rgba=(0.72, 0.47, 0.27, 1),
    )
    body = mujoco.mjtObj.mjOBJ_BODY
    for side, sign in (("right", 1), ("left", -1)):
        spec.body(f"{side}_palm_link").add_site(
            name=f"{side}_tcp", pos=(0.07, sign * 0.035, 0), size=(0.001, 0, 0), rgba=(0, 0, 0, 0)
        )
        for part in ("five", "three", "palm"):
            name = f"{side}_{part}_link"
            mjcf_scene.build_contact_sensor(
                spec, f"box_{name}_force", (body, name), (body, "box"), data=("force",), reduce="netforce"
            )
    length = sqrt(1 + 0.95**2)
    world.add_camera(name="base_camera", pos=(1, 0, 1.6), xyaxes=(0, 1, 0, -0.95 / length, 0, 1 / length), fovy=60)
    model = mjcf_scene.compile_with_lighting(spec)
    return Scene(
        model, device=device, cpu_state=True, step_refresh=True, njmax=160
    )  # contacts "box": the right, then the left hand's five, three and palm links' forces on the box


class Carry(Component):
    """The arms spread at home, and the right and left hands' grasp points on the box (m, in its frame)."""

    def __init__(self, env: Env):
        qpos = env.sim.data.torch.qpos
        self.home = qpos.new_zeros(25)
        self.home[JOINTS.index("left_shoulder_roll_joint")] = 1.25
        self.home[JOINTS.index("right_shoulder_roll_joint")] = -1.25
        self.grasp_offsets = qpos.new_tensor(((-0.165, 0.07, 0.05), (0.165, 0.07, 0.05)))


def reset(env: Env, mask: torch.Tensor):
    """Set the arm spread and randomize the box position and yaw on the source table."""
    env.sim.reset(wp.from_torch(mask))
    data, q_adr, home = env.sim.data.torch, env.component(Drives).q_adr, env.component(Carry).home
    data.qpos[:, q_adr] = torch.where(mask[:, None], home, data.qpos[:, q_adr])
    data.ctrl.copy_(torch.where(mask[:, None], home, data.ctrl))
    sample = data.qpos.new_empty((env.num_envs, 3)).uniform_(0, 1)
    start = int(env.sim.mjm.joint("box_free").qposadr[0])
    q = data.qpos[:, start : start + 7]
    T_world_box = q.new_zeros(q.shape)
    T_world_box[:, 0] = -0.15 + sample[:, 0] * 0.25
    T_world_box[:, 1] = -0.42 + sample[:, 1] * 0.10
    T_world_box[:, 2] = 0.7508
    half_yaw = sample[:, 2] * (pi / 12)
    T_world_box[:, 3], T_world_box[:, 6] = half_yaw.cos(), half_yaw.sin()
    q.copy_(torch.where(mask[:, None], T_world_box, q))


def observe(env: Env, rgb: bool = False) -> torch.Tensor:
    """Read the two hand frames and the optional privileged box state."""
    data, mjm, drives = env.sim.data.torch, env.sim.mjm, env.component(Drives)
    tcp = data.site_xpos[:, [mjm.site("right_tcp").id, mjm.site("left_tcp").id]]
    hands = torch.cat((tcp, data.xquat[:, [mjm.body("right_palm_link").id, mjm.body("left_palm_link").id]]), dim=2)
    fields = (data.qpos[:, drives.q_adr], data.qvel[:, drives.qd_adr], hands)
    if not rgb:
        start = int(mjm.joint("box_free").qposadr[0])
        T_world_box = data.qpos[:, start : start + 7]
        fields += (T_world_box, T_world_box[:, None, :3] - tcp)
    return mdp.pack_observation(env.num_envs, *fields)


def stages(env: Env) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read hand loading, grasp offsets and the source and destination stage predicates."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    start = int(mjm.joint("box_free").qposadr[0])
    t_world_box = data.qpos[:, start : start + 3]
    x, y, z = t_world_box.unbind(1)
    R_world_box = data.xmat[:, mjm.body("box").id].reshape(env.num_envs, 3, 3)
    t_world_grasp = t_world_box[:, None] + env.component(Carry).grasp_offsets @ R_world_box.transpose(1, 2)
    delta = data.site_xpos[:, [mjm.site("right_tcp").id, mjm.site("left_tcp").id]] - t_world_grasp
    force = env.sim.contact("box").data.force.reshape(env.num_envs, 2, 3, 3).sum(dim=2).abs().sum(dim=2)
    grasped = ((force > 10) & (delta[:, :, 2] < 0.04)).all(dim=1)
    destination = (x.abs() < 0.78) & (y > 0.3) & (y < 1.0)
    success = destination & (z > 0.750) & (z < 0.751) & ~grasped
    return success, destination, grasped, delta.norm(dim=2)


def placed(env: Env) -> torch.Tensor:
    """Require the box to rest at the destination height and be released."""
    return stages(env)[0]


def score(env: Env) -> torch.Tensor:
    """Score facing the source, grasping, carrying and releasing in order."""
    data = env.sim.data.torch
    torso, left_roll, right_roll = data.qpos[:, env.component(Drives).q_adr[[0, 3, 4]]].unbind(1)
    success, destination, grasped, distance = stages(env)
    facing = (torso > -1.7) & (torso < -1.4)
    turn = 1 - (torso + 1.4).abs().tanh()
    reach = 2 - (left_roll.abs().tanh() + right_roll.abs().tanh() + (3 * distance).tanh().sum(1)) / 4
    carry = 3 - ((torso - 1.4).abs() / 5).tanh()
    release = 4 - ((left_roll - 1.25).abs().tanh() + (right_roll + 1.25).abs().tanh()) / 2
    value = torch.where(facing, reach, turn)
    value = torch.where(grasped, carry, value)
    value = torch.where(destination, release, value)
    return torch.where(success, 5, value) / 5


G1_TRANSPORT_BOX = EnvConfig(
    num_envs=1024,
    dt=0.05,
    scene=build_scene,
    devices={"drives": SimDriver},
    actions=Action(Drives.targets, device="drives", clip=1.0),
    components={"drives": Drives, "carry": Carry},
    observations={"policy": [Observation(observe, pure=True)], "critic": [Observation(observe, pure=True)]},
    rewards={"transport": Reward(score, weight=20)},
    terminations={"success": Termination(placed), "timeout": Termination.after_steps(100)},
    resets={"transport": Reset(reset)},
)
G1_TRANSPORT_BOX_RGB = replace(
    G1_TRANSPORT_BOX,
    cameras={name: RenderConfig(name) for name in ("base_camera", "head_camera")},
    observations={
        "policy": [Observation(observe, pure=True, rgb=True)],
        "critic": [Observation(observe, pure=True)],
        "rgb": [Observation(cameras)],
    },
)
