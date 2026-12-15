"""G1 climb: a Unitree G1 climbs a 0.7 m box on hands and knees, tracking retargeted mocap; `G1_CLIMB` is its config."""

import copy
import functools
from dataclasses import dataclass, replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import trimesh
import warp as wp

from robokit import mdp
from robokit.assets import fetch
from robokit.assets.datasets import climb
from robokit.assets.robots.humanoids import unitree_g1
from robokit.costs import SensorCost, StateCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline, LinkMapping, build_interaction_mesh_frame
from robokit.helpers.humanoid_retargeting.loaders import load_mocap_clip
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_interaction
from robokit.sim import SimDriver, build_sim
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy import matrix_to_quaternion


@dataclass(frozen=True)
class Clip:
    """The mocap clip, at 30 Hz: hands on a high box, a person climbs it from a low step; the G1 scene it plays in."""

    name: str = "mocap_climb_seq_1"
    start: int = 84  # the first retargeted frame SimMPC tracks
    frames: int = 300  # the frames retargeted
    repo: str = "retarget/retarget_example"
    revision: str = "8b0cdf2b24cc86d1c859050c5b0317ddbec59a63"
    scene: str = "processed/amass/unitree_g1/humanoid/sprint/scene.xml"


CLIP = Clip()
# the sphere-hand G1's links at the mocap joints: the interaction mesh over them and the boxes keeps contacts
RETARGETING = replace(
    copy.deepcopy(g1_interaction),
    urdf_path=str(unitree_g1.URDF_SPHEREHAND_PATH),
    collision_spheres_path=str(unitree_g1.COLLISION_SPHERE_FULL_BODY_SPHEREHAND_PATH),
    human_root_name="Spine1",
    link_mapping={
        "pelvis_contour_link": LinkMapping("Spine1"),
        "left_hip_pitch_link": LinkMapping("LeftUpLeg"),
        "right_hip_pitch_link": LinkMapping("RightUpLeg"),
        "left_knee_link": LinkMapping("LeftLeg"),
        "right_knee_link": LinkMapping("RightLeg"),
        "left_shoulder_roll_link": LinkMapping("LeftArm"),
        "right_shoulder_roll_link": LinkMapping("RightArm"),
        "left_elbow_link": LinkMapping("LeftForeArm"),
        "right_elbow_link": LinkMapping("RightForeArm"),
        "left_ankle_intermediate_1_link": LinkMapping("LeftFoot"),
        "right_ankle_intermediate_1_link": LinkMapping("RightFoot"),
        "left_ankle_roll_sphere_5_link": LinkMapping("LeftToeBase"),
        "right_ankle_roll_sphere_5_link": LinkMapping("RightToeBase"),
        "left_sphere_hand_link": LinkMapping("LeftHandMiddle3"),
        "right_sphere_hand_link": LinkMapping("RightHandMiddle3"),
    },
)
SITES = ("left_foot", "right_foot", "left_palm", "right_palm")  # feet and palms, tracked in the world


@functools.cache
def _load() -> Tuple[np.ndarray, float]:
    """The reference `qpos_ref` at the 50 Hz sim step from frame `CLIP.start` on, and the human-to-G1 scale; once."""
    # the human's joints and the boxes scaled to the G1; a solve per frame keeps the feet and hands on the boxes
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    clip = climb.sequence_dir(CLIP.name)
    T_world_human, _, scale = load_mocap_clip(
        str(next(clip.glob("*.npy"))), RETARGETING.human_joint_names, robot_height=unitree_g1.HEIGHT
    )
    T_world_human = T_world_human[: CLIP.frames]
    terrain = trimesh.load(str(clip / "multi_boxes.obj"), force="mesh")
    assert isinstance(terrain, trimesh.Trimesh)
    terrain.apply_scale(scale)
    points, _ = trimesh.sample.sample_surface_even(terrain, 100, seed=42)
    world = WarpScene(1, device).add("mesh", [terrain]).add("plane")
    retargeter = HumanoidRetargeterOnline(RETARGETING, robot=RETARGETING.load_robot(), scene=world, device=device)
    keys = [retargeter.human_joint_names.index(entry.human_joint) for entry in RETARGETING.link_mapping.values()]
    T_world_terrain = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    retargeter.interaction_task.set_frame(
        *build_interaction_mesh_frame(T_world_human[0, keys, :3], points, T_world_terrain)
    )
    retargeter.warmup(1)
    base = T_world_human[0, retargeter.human_joint_names.index(RETARGETING.human_root_name), :3]
    yaw = np.arctan2(*(points.mean(0)[:2] - base[:2])[::-1])
    T_world_base = np.array([*base, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
    retargeter.reset(wp.from_numpy(T_world_base[None], dtype=wp_vec7, device=device))
    retargeted = []
    for frame in T_world_human:
        retargeter.interaction_task.set_frame(*build_interaction_mesh_frame(frame[keys, :3], points, T_world_terrain))
        retargeted.append(retargeter.solve_numpy(frame[None])[0])
    # upsampled from 30 Hz to the 50 Hz sim step, from frame `CLIP.start`, so the start pose has settled
    ref = np.stack(retargeted)[CLIP.start :]
    ref[1:, 3:7] *= np.cumprod(np.sign(np.sum(ref[1:, 3:7] * ref[:-1, 3:7], 1)))[:, None]  # no quaternion sign flips
    t = np.arange(0, len(ref) - 1, 0.6)
    qpos_ref = np.stack([np.interp(t, np.arange(len(ref)), c) for c in ref.T], 1)
    qpos_ref[:, 3:7] /= np.linalg.norm(qpos_ref[:, 3:7], axis=1, keepdims=True)
    return qpos_ref, scale


def build_spec() -> mujoco.MjSpec:
    """The G1 scene, where only the feet, hands and knees touch the floor, plus a cuboid fit to each box."""
    _, scale = _load()
    root = fetch([CLIP.scene, "processed/amass/assets/robots/unitree_g1/**"], CLIP.revision, CLIP.repo)
    scene = mujoco.MjSpec.from_file(str(root / CLIP.scene))
    scene.meshdir = str((root / CLIP.scene).parent / scene.meshdir)  # absolute, so the viewer's copy finds the meshes
    scene.option.timestep, scene.option.iterations, scene.option.ls_iterations = 0.02, 5, 10
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for side in ("left", "right"):
        knee = scene.body(f"{side}_knee_link").add_geom(name=f"{side}_knee", type=mujoco.mjtGeom.mjGEOM_CAPSULE)
        knee.fromto, knee.size, knee.contype, knee.conaffinity = [0.01, 0, 0, 0.01, 0, -0.15], [0.045, 0, 0], 0, 0
    floor, touching = scene.pairs[0], [p.geomname1 for p in scene.pairs] + ["left_knee", "right_knee"]
    # feet, hands and knees touch each box like the floor
    for i, path in enumerate(sorted(climb.sequence_dir(CLIP.name).glob("box_models/*.obj"))):
        mesh = trimesh.load(str(path), force="mesh")
        mesh.apply_scale(scale)
        T_cuboid_world, extents = trimesh.bounds.oriented_bounds(mesh)
        T_world_cuboid = np.linalg.inv(T_cuboid_world)
        scene.worldbody.add_geom(
            name=f"box{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=extents / 2, pos=T_world_cuboid[:3, 3],
            quat=matrix_to_quaternion(T_world_cuboid[:3, :3]), contype=0, conaffinity=0, rgba=[0.55, 0.6, 0.7, 1],
        )  # fmt: skip
        for g in touching:
            scene.add_pair(geomname1=g, geomname2=f"box{i}", condim=3, friction=floor.friction, solref=floor.solref)
    for site in SITES:  # position sensors on the feet and palms
        scene.add_sensor(
            name=site, type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site
        )
    return scene


def build_scene() -> Scene:
    """The G1 at the reference's start."""
    qpos_ref, _ = _load()
    state = {"qpos": qpos_ref[0], "ctrl": qpos_ref[0, 7:]}
    return Scene(build_spec().compile(), data=state, nconmax=120, njmax=500)


class Reference(Component):
    """The retargeted reference, its joints as the actuators' reference, and the costs of tracking it."""

    def __init__(self, env: Env):
        self.qpos_ref, _ = _load()
        """The reference `(T, 36)` at the 50 Hz sim step, from frame `CLIP.start` on."""
        model = env.sim.mjm
        kin, sensor_ref = build_sim(model, "mujoco", 1, cpu_state=True), []
        for q in self.qpos_ref:  # the feet and palms where the reference puts them
            kin.data.qpos.assign(q[None])
            kin.forward()
            sensor_ref.append(kin.data.sensordata.numpy()[0].copy())
        self.ctrl_ref = self.qpos_ref[:, 7:]
        """The reference joints `(T, 29)`, the actuators' reference (`mdp.ReferenceTarget`)."""
        weight = np.r_[3.0, 3.0, 3.0, np.ones(model.nv - 3)]
        self.state = StateCost(self.qpos_ref, np.zeros((len(self.qpos_ref), model.nv)), weight)
        """The pelvis's (position 3x) and joints' tracking cost (`mdp.CostReward`)."""
        self.sites = SensorCost(np.array(sensor_ref), dict.fromkeys(SITES, 10.0))
        """The feet's and palms' tracking cost in the world (`mdp.CostReward`)."""


G1_CLIMB = EnvConfig(
    num_envs=1,
    dt=0.02,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="robot"),  # offsets from the reference joints
    observations={"policy": [Observation(mdp.measurement, device="robot")]},
    components={  # the reference, then each reward's `CostReward`, named like it
        "reference": Reference,
        "action": Use(mdp.ReferenceTarget, ref="reference.ctrl_ref"),
        "state": Use(mdp.CostReward, term="reference.state"),
        "sites": Use(mdp.CostReward, term="reference.sites"),
    },
    rewards={  # track the pelvis (position 3x) and joints, and the feet and palms in the world, to clear box edges
        "state": Reward(mdp.CostReward.cost, weight=-1.0),
        "sites": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
