"""G1 carry: a Unitree G1 carries a box 1.4 m, tracking a retargeted human OMOMO clip; `G1_CARRY` is its config."""

import functools
from dataclasses import dataclass

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import trimesh
import warp as wp

from robokit import mdp
from robokit.assets import fetch
from robokit.assets.datasets import omomo
from robokit.assets.robots.humanoids import unitree_g1
from robokit.costs import StateCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline, build_interaction_mesh_frame
from robokit.helpers.humanoid_retargeting.loaders import load_omomo_clip
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_interaction
from robokit.sim import SimDriver
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy import matrix_to_quaternion, quaternion_to_matrix


@dataclass(frozen=True)
class Clip:
    """The OMOMO clip, 30 Hz: a person picks a box off the floor, carries it and sets it down; the G1 scene."""

    subject: str = "sub3"
    obj: str = "largebox"
    name: str = f"{subject}_{obj}_003"
    repo: str = "retarget/retarget_example"
    revision: str = "8b0cdf2b24cc86d1c859050c5b0317ddbec59a63"
    scene: str = "processed/amass/unitree_g1/humanoid/sprint/scene.xml"


CLIP = Clip()
CAPSULES = {  # extra collision capsules on each side: forearm, wrist, shin, thigh
    "elbow": ([-0.01, 0, -0.01, 0.08, 0, -0.01], 0.035),
    "wrist_pitch": ([-0.01, 0, 0, 0.06, 0, 0], 0.035),
    "knee": ([0.01, 0, 0, 0.01, 0, -0.15], 0.045),
    "hip_yaw": ([0, 0, -0.03, -0.06, 0, -0.17], 0.055),
}


@functools.cache
def _load() -> np.ndarray:
    """The reference `qpos_ref`, the G1's then the box's, at the 50 Hz sim step; retargets once."""
    # the human's joints and the box's pose scaled to the G1, the box full size; a solve per frame keeps the hands on it
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    clip = str(omomo.clip_path(CLIP.name)), str(omomo.height_dict_path())
    T_world_human, T_world_object_vec7, _, _ = load_omomo_clip(
        *clip, CLIP.subject, g1_interaction.human_joint_names, robot_height=unitree_g1.HEIGHT
    )
    box = trimesh.load(str(omomo.mesh_path(CLIP.obj)), force="mesh")
    assert isinstance(box, trimesh.Trimesh)
    points, _ = trimesh.sample.sample_surface_even(box, 100, seed=42)
    T_world_object = np.tile(np.eye(4, dtype=np.float32), (len(T_world_object_vec7), 1, 1))
    T_world_object[:, :3, :3] = quaternion_to_matrix(T_world_object_vec7[:, 3:])
    T_world_object[:, :3, 3] = T_world_object_vec7[:, :3]
    poses = wp.from_numpy(T_world_object[:1], dtype=wp.mat44, device=device)
    world = WarpScene(1, device).add("mesh", [box], poses=poses).add("plane")
    retargeter = HumanoidRetargeterOnline(g1_interaction, robot=g1_interaction.load_robot(), scene=world, device=device)
    keys = [retargeter.human_joint_names.index(entry.human_joint) for entry in g1_interaction.link_mapping.values()]
    frame = build_interaction_mesh_frame(T_world_human[0, keys, :3], points, T_world_object_vec7[0])
    retargeter.interaction_task.set_frame(*frame)
    retargeter.warmup(1)
    base = T_world_human[0, retargeter.human_joint_names.index(g1_interaction.human_root_name), :3]
    yaw = np.arctan2(*(T_world_object_vec7[0, :2] - base[:2])[::-1])
    T_world_base = np.array([*base, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
    retargeter.reset(wp.from_numpy(T_world_base[None], dtype=wp_vec7, device=device))
    retargeted = []
    for i in range(len(T_world_human)):
        world.update(0, poses=wp.from_numpy(T_world_object[i : i + 1], dtype=wp.mat44, device=device))
        frame = build_interaction_mesh_frame(T_world_human[i, keys, :3], points, T_world_object_vec7[i])
        retargeter.interaction_task.set_frame(*frame)
        retargeted.append(retargeter.solve_numpy(T_world_human[i : i + 1])[0])
    # robot and box upsampled from 30 Hz to the 50 Hz sim step
    ref = np.c_[np.stack(retargeted), T_world_object_vec7]
    for a in (3, 39):  # no sign flips between neighboring quaternions
        ref[1:, a : a + 4] *= np.cumprod(np.sign(np.sum(ref[1:, a : a + 4] * ref[:-1, a : a + 4], 1)))[:, None]
    t = np.arange(0, len(ref) - 1, 0.6)
    qpos_ref = np.stack([np.interp(t, np.arange(len(ref)), c) for c in ref.T], 1)
    for a in (3, 39):
        qpos_ref[:, a : a + 4] /= np.linalg.norm(qpos_ref[:, a : a + 4], axis=1, keepdims=True)
    return qpos_ref


def build_spec() -> mujoco.MjSpec:
    """The G1 scene, where feet, hands, arms, legs and torso touch a free 1 kg cuboid fit to the box."""
    root = fetch([CLIP.scene, "processed/amass/assets/robots/unitree_g1/**"], CLIP.revision, CLIP.repo)
    scene = mujoco.MjSpec.from_file(str(root / CLIP.scene))
    scene.meshdir = str((root / CLIP.scene).parent / scene.meshdir)  # absolute, so the viewer's copy finds the meshes
    scene.option.timestep, scene.option.iterations, scene.option.ls_iterations = 0.02, 5, 10
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # a 1 kg cuboid fit to the box in its clip frame
    T_cuboid_object, extents = trimesh.bounds.oriented_bounds(
        trimesh.load(str(omomo.mesh_path(CLIP.obj)), force="mesh")
    )
    T_object_cuboid = np.linalg.inv(T_cuboid_object)
    body = scene.worldbody.add_body(name="box")
    body.add_freejoint()
    body.add_geom(
        name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=extents / 2, pos=T_object_cuboid[:3, 3],
        quat=matrix_to_quaternion(T_object_cuboid[:3, :3]), mass=1.0, contype=0, conaffinity=0, rgba=[0.8, 0.6, 0.4, 1],
    )  # fmt: skip
    # it rests on the floor, and the feet, hands, arms, legs and torso touch it
    touching = [p.geomname1 for p in scene.pairs]
    for side in ("left", "right"):
        for link, (fromto, radius) in CAPSULES.items():
            g = scene.body(f"{side}_{link}_link").add_geom(name=f"{side}_{link}", type=mujoco.mjtGeom.mjGEOM_CAPSULE)
            g.fromto, g.size, g.contype, g.conaffinity = fromto, [radius, 0, 0], 0, 0
            touching.append(g.name)
    g = scene.body("torso_link").add_geom(name="torso", type=mujoco.mjtGeom.mjGEOM_CAPSULE)
    g.fromto, g.size, g.contype, g.conaffinity = [0.01, 0, 0.08, 0.01, 0, 0.2], [0.07, 0, 0], 0, 0
    floor = scene.pairs[0]
    for name in [*touching, "torso", "floor"]:
        scene.add_pair(geomname1=name, geomname2="box", condim=3, friction=floor.friction, solref=floor.solref)
    return scene


def build_scene() -> Scene:
    """The G1 and box at the reference's first frame."""
    qpos_ref = _load()
    state = {"qpos": qpos_ref[0], "ctrl": qpos_ref[0, 7:36]}
    return Scene(build_spec().compile(), data=state, nconmax=120, njmax=500)


class Reference(Component):
    """The retargeted reference, its joints as the actuators' reference, and the cost of tracking it."""

    def __init__(self, env: Env):
        self.qpos_ref = _load()
        """The reference `(T, 43)`, the G1's then the box's, at the 50 Hz sim step."""
        self.ctrl_ref = self.qpos_ref[:, 7:36]
        """The reference joints `(T, 29)`, the actuators' reference (`mdp.ReferenceTarget`)."""
        weight = np.r_[3.0, 3.0, 3.0, np.ones(32), 3.0, 3.0, 3.0, 1.0, 1.0, 1.0]
        self.state = StateCost(self.qpos_ref, np.zeros((len(self.qpos_ref), env.sim.mjm.nv)), weight)
        """The pelvis and box positions' (3x), joints' and box turn's tracking cost (`mdp.CostReward`)."""


G1_CARRY = EnvConfig(
    num_envs=1,
    dt=0.02,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="robot"),  # offsets from the reference joints
    observations={"policy": [Observation(mdp.measurement, device="robot")]},
    components={
        "reference": Reference,
        "action": Use(mdp.ReferenceTarget, ref="reference.ctrl_ref"),
        "state": Use(mdp.CostReward, term="reference.state"),
    },
    rewards={"state": Reward(mdp.CostReward.cost, weight=-1.0)},  # track the G1 and the box
)
