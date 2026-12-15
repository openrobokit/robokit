"""Place an apple in a bowl using the fixed-base Unitree G1 and its articulated hands."""

from dataclasses import replace
from itertools import combinations
from math import cos, pi
from typing import Optional

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import trimesh
import warp as wp

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import RenderConfig, SimDriver, mjcf_scene
from robokit.tasks.locomotion.g1_stand import JOINTS as STANDING_JOINTS
from robokit.tasks.locomotion.g1_stand import build_spec
from robokit.xform.numpy import quaternion_to_matrix


JOINTS = tuple(name for name in STANDING_JOINTS if not any(part in name for part in ("hip", "knee", "ankle")))
_FINGERTIPS = ("right_two_link", "right_four_link", "right_six_link")


def build_upper_body(base_x: float) -> mujoco.MjSpec:
    """Build the fixed-base G1 and its measured upper-body contact geometry and drives."""
    spec = build_spec(standing=False)
    spec.body("pelvis_link").pos = (base_x, 0, 0.755)
    for joint in list(spec.joints):
        if joint.name not in JOINTS:
            spec.delete(joint)
    for body in spec.bodies:
        body.gravcomp = 1
    mesh_collision = mujoco.mjtGeom.mjGEOM_MESH
    cylinder, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    bounds = {
        "torso_link": ((-0.0843, -0.1276, -0.0263), (0.0855, 0.1279, 0.3207)),
        "head_link": ((-0.071, -0.0943, 0.3079), (0.0641, 0.0945, 0.5099)),
    }
    for side, sign in (("left", 1), ("right", -1)):
        for part, minimum, maximum in (
            ("shoulder_yaw", (-.0329, -.0352, -.1186), (.033, .0326, .0318)),
            ("elbow_pitch", (-.03, -.033, -.0335), (.1, .0326, .0335)),
            ("elbow_roll", (0, -.0303, -.0301), (.1211, .0299, .0298)),
            ("palm", (0, -.0169, -.0408), (.095, .0165, .0409)),
            ("three", (-.007, -.0126, -.012), (.0561, .0090, .0123)),
            ("five", (-.007, -.0126, -.012), (.0561, .0090, .0123)),
            ("four", (-.007, -.007, -.0118), (.0462, .007, .0120)),
            ("six", (-.007, -.007, -.0118), (.0462, .007, .0120)),
            ("two", (-.007, -.0462, -.012), (.007, .007, .0118)),
        ):  # fmt: skip
            mirrored_y = (minimum[1], maximum[1]) if sign > 0 else (-maximum[1], -minimum[1])
            bounds[f"{side}_{part}_link"] = (
                (minimum[0], mirrored_y[0], minimum[2]),
                (maximum[0], mirrored_y[1], maximum[2]),
            )
        spec.body(f"{side}_shoulder_roll_link").add_geom(
            type=cylinder,
            pos=(-0.004, sign * 0.006, -0.053),
            size=(0.03, 0.015, 0),
            friction=(0.3, 0.005, 0.0001),
            rgba=(0, 0, 0, 0),
        )
        spec.body(f"{side}_one_link").add_geom(
            type=box,
            pos=(-0.001, -sign * 0.032, 0),
            size=(0.01, 0.015, 0.01),
            friction=(2.0, 0.005, 0.0001),
            rgba=(0, 0, 0, 0),
        )
        links = [f"{side}_{part}_link" for part in ("elbow_roll", "palm", "one", "three", "four", "five", "six")]
        for first, second in combinations(links, 2):
            spec.add_exclude(bodyname1=first, bodyname2=second)
    for first, second in combinations(("torso_link", "left_shoulder_roll_link", "right_shoulder_roll_link"), 2):
        spec.add_exclude(bodyname1=first, bodyname2=second)
    for name, (minimum, maximum) in bounds.items():
        body = spec.body(name)
        source = spec.mesh(body.first_geom().meshname)
        local_bounds = trimesh.load_mesh(source.file).bounds
        scale = (np.asarray(maximum) - minimum) / (local_bounds[1] - local_bounds[0])
        offset = np.asarray(minimum) - scale * local_bounds[0]
        mesh = spec.add_mesh(name=f"{name}_contact", file=source.file, scale=scale)
        hand = name.split("_")[1] in ("palm", "two", "three", "four", "five", "six")
        body.add_geom(
            type=mesh_collision,
            meshname=mesh.name,
            pos=offset,
            rgba=(0, 0, 0, 0),
            friction=(2 if hand else 0.3, 0.005, 0.0001),
        )
    spec.body("head_link").add_camera(
        name="head_camera", pos=(0.05, 0, 0.46), xyaxes=(0, -1, 0, 0.5, 0, cos(pi / 6)), fovy=90
    )
    for name in JOINTS:
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=1000, kv=100)
        a.forcerange = (-100, 100)
        spec.joint(name).armature = 0.1  # kp dt^2: MuJoCo's explicit stiffness stays stable
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Set a fixed G1 beside an original counter, fruit and open bowl."""
    spec = build_upper_body(-0.3)
    mesh_collision = mujoco.mjtGeom.mjGEOM_MESH
    cylinder, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX

    world = spec.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01), friction=(0.3, 0.005, 0.0001))
    world.add_geom(
        name="counter",
        type=box,
        pos=(0.14, 0.022, 0.673),
        size=(0.274, 1.274, 0.02),
        friction=(0.3, 0.005, 0.0001),
        rgba=(0.78, 0.75, 0.69, 1),
    )
    world.add_geom(
        name="cabinet",
        type=box,
        pos=(0.165, 0.022, 0.325),
        size=(0.247, 1.26, 0.325),
        friction=(0.3, 0.005, 0.0001),
        rgba=(0.50, 0.34, 0.22, 1),
    )

    bowl = world.add_body(name="bowl", mocap=True, pos=(0, -0.4, 0.753))
    bowl_color = (0.91, 0.91, 0.86, 1)
    for pos, size in ((-0.049, (0.072, 0.011, 0)), (-0.028, (0.066, 0.006, 0))):
        bowl.add_geom(type=cylinder, pos=(0, 0, pos), size=size, friction=(0.3, 0.005, 0.0001), rgba=bowl_color)
    height_profile = ((0.062, 0.070, -0.028), (0.101, 0.109, -0.009), (0.130, 0.136, 0.046))
    for ring, (lower, upper) in enumerate(zip(height_profile, height_profile[1:])):
        for i in range(16):
            normals = np.array([np.cos(np.arange(i, i + 2) * pi / 8), np.sin(np.arange(i, i + 2) * pi / 8)]).T
            vertices = [
                (r * x, r * y, z) for inner, outer, z in (lower, upper) for r in (inner, outer) for x, y in normals
            ]
            name = f"bowl_wall_{ring}_{i}"
            spec.add_mesh(name=name, uservert=np.asarray(vertices).flatten())
            bowl.add_geom(type=mesh_collision, meshname=name, friction=(0.3, 0.005, 0.0001), rgba=bowl_color)
    apple = world.add_body(name="apple", pos=(0, 0, 0.7335))
    apple.add_freejoint(name="apple_free")
    apple.add_geom(
        name="apple_contact",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        size=(0.0329, 0.0320, 0.0328),
        mass=0.1515,
        friction=(0.3, 0.005, 0.0001),
        rgba=(0.7, 0.05, 0.03, 1),
    )
    apple.add_geom(
        type=cylinder,
        pos=(0, 0, 0.034),
        size=(0.002, 0.005, 0),
        mass=0,
        contype=0,
        conaffinity=0,
        rgba=(0.20, 0.12, 0.06, 1),
    )
    spec.body("right_palm_link").add_site(name="right_tcp", pos=(0.07, 0.035, 0), size=(0.001, 0, 0), rgba=(0, 0, 0, 0))
    for finger in _FINGERTIPS:
        body = mujoco.mjtObj.mjOBJ_BODY
        mjcf_scene.build_contact_sensor(
            spec, f"grasp_{finger}_force", (body, finger), (body, "apple"), data=("force",), reduce="netforce"
        )
    R_world_cam = quaternion_to_matrix(np.array((0.252428, 0.396735, 0.114442, -0.875091)))
    world.add_camera(
        name="base_camera",
        pos=(0.279123, 0.303438, 1.34794),
        xyaxes=np.stack((-R_world_cam[:, 1], R_world_cam[:, 2])).flatten(),
        fovy=90,
    )
    model = mjcf_scene.compile_with_lighting(spec)
    return Scene(
        model, device=device, cpu_state=True, step_refresh=True, njmax=176
    )  # contacts "grasp": each fingertip's force on the apple


class Drives(Component):
    """The drives of `JOINTS`: their joints' `qpos` and `qvel` addresses and each action's scale (rad)."""

    def __init__(self, env: Env):
        mjm, qpos = env.sim.mjm, env.sim.data.torch.qpos
        self.q_adr = torch.as_tensor([int(mjm.joint(name).qposadr[0]) for name in JOINTS], device=qpos.device)
        self.qd_adr = torch.as_tensor([int(mjm.joint(name).dofadr[0]) for name in JOINTS], device=qpos.device)
        self.scale = qpos.new_tensor([0.2] * 11 + [0.5] * 14)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Use one joint-relative increment per control step."""
        return env.sim.data.torch.qpos[:, self.q_adr] + self.scale * action


def reset(env: Env, mask: torch.Tensor):
    """Randomize the apple's xy and yaw and the bowl's xy independently."""
    env.sim.reset(wp.from_torch(mask))
    data, mjm = env.sim.data.torch, env.sim.mjm
    apple_q = int(mjm.joint("apple_free").qposadr[0])
    q = data.qpos[:, apple_q : apple_q + 7]
    sample = q.new_empty((env.num_envs, 5)).uniform_(-1, 1)
    yaw = sample[:, 4] * pi
    p = q.new_zeros(q.shape)
    p[:, :2] = sample[:, :2] * 0.025
    p[:, 2], p[:, 3], p[:, 6] = 0.7335, (yaw / 2).cos(), (yaw / 2).sin()
    q.copy_(torch.where(mask[:, None], p, q))
    bowl = data.mocap_pos[:, int(mjm.body("bowl").mocapid[0])]
    bowl_xyz = q.new_tensor((0, -0.4, 0.753)).expand_as(bowl).clone()
    bowl_xyz[:, :2] += sample[:, 2:4] * 0.025
    bowl.copy_(torch.where(mask[:, None], bowl_xyz, bowl))


def grasped(env: Env) -> torch.Tensor:
    """Detect opposing thumb and finger contacts on the apple."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    force = -env.sim.contact("grasp").data.force
    open_y = data.xmat[:, [mjm.body(name).id for name in _FINGERTIPS]].reshape(env.num_envs, 3, 3, 3)[:, :, :, 1]
    directions = open_y * open_y.new_tensor((1, -1, -1))[None, :, None]
    magnitude = force.norm(dim=-1)
    touching = (magnitude >= 0.5) & ((directions * force).sum(dim=-1) >= cos(110 * pi / 180) * magnitude)
    return touching[:, 0] & touching[:, 1:].any(dim=1)


def observe(env: Env, rgb: bool = False) -> torch.Tensor:
    """Read joint proprioception and TCP; add object and goal state in state mode."""
    data, mjm, drives = env.sim.data.torch, env.sim.mjm, env.component(Drives)
    tcp = data.site_xpos[:, mjm.site("right_tcp").id]
    fields = (
        data.qpos[:, drives.q_adr],
        data.qvel[:, drives.qd_adr],
        grasped(env),
        tcp,
        data.xquat[:, mjm.body("right_palm_link").id],
    )
    if not rgb:
        bowl = data.mocap_pos[:, int(mjm.body("bowl").mocapid[0])]
        apple_q = int(mjm.joint("apple_free").qposadr[0])
        apple = data.qpos[:, apple_q : apple_q + 7]
        fields += (bowl, apple, apple[:, :3] - tcp, bowl - apple[:, :3])
    return mdp.pack_observation(env.num_envs, *fields)


def placed(env: Env) -> torch.Tensor:
    """Require the fruit within 5 cm of the bowl and the TCP above its rim."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    bowl = data.mocap_pos[:, int(mjm.body("bowl").mocapid[0])]
    apple_q = int(mjm.joint("apple_free").qposadr[0])
    apple = data.qpos[:, apple_q : apple_q + 3]
    return ((bowl - apple).norm(dim=1) <= 0.05) & (data.site_xpos[:, mjm.site("right_tcp").id, 2] > bowl[:, 2] + 0.125)


def score(env: Env) -> torch.Tensor:
    """Score approach, grasp, lift above the bowl, and release after placement."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    tcp = data.site_xpos[:, mjm.site("right_tcp").id]
    bowl = data.mocap_pos[:, int(mjm.body("bowl").mocapid[0])]
    apple_q = int(mjm.joint("apple_free").qposadr[0])
    apple = data.qpos[:, apple_q : apple_q + 3]
    grip = grasped(env)
    above = (bowl + bowl.new_tensor((0, 0, 0.15)) - apple).norm(dim=1)
    place = 1 - (5 * above).tanh()
    reach = 1 - (5 * (apple - tcp).norm(dim=1)).tanh()
    fingers = [JOINTS.index(f"right_{part}_joint") for part in ("one", "two", "three", "four", "five", "six")]
    release = 1 - data.qpos[:, env.component(Drives).q_adr[fingers]].abs().mean(dim=1).tanh()
    reward = reach + grip * (1 + place)
    return torch.where(placed(env), 8 + place + release, torch.where(above < 0.025, 4 + place + release, reward)) / 10


def cameras(env: Env) -> torch.Tensor:
    """Return the base and head images together in camera order."""
    return torch.stack([env.cameras[name].render() for name in ("base_camera", "head_camera")], dim=1)


G1_PLACE_APPLE = EnvConfig(
    num_envs=1024,
    dt=0.05,
    scene=build_scene,
    devices={"drives": SimDriver},
    actions=Action(Drives.targets, device="drives", clip=1.0),
    components={"drives": Drives},
    observations={"policy": [Observation(observe, pure=True)], "critic": [Observation(observe, pure=True)]},
    rewards={"placement": Reward(score, weight=20)},
    terminations={"success": Termination(placed), "timeout": Termination.after_steps(100)},
    resets={"placement": Reset(reset)},
)
G1_PLACE_APPLE_RGB = replace(
    G1_PLACE_APPLE,
    cameras={name: RenderConfig(name) for name in ("base_camera", "head_camera")},
    observations={
        "policy": [Observation(observe, pure=True, rgb=True)],
        "critic": [Observation(observe, pure=True)],
        "rgb": [Observation(cameras)],
    },
)
