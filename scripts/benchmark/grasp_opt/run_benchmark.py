# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = [
#   "robokit[mj,pt-cu126]",
#   "warp-lang==1.13.0",
#   "tyro",
# ]
#
# [tool.uv.sources]
# robokit = { path = "../../..", editable = true }
# ///
"""Synthesize 10 floating-hand grasps per DGN_2k object with RoboKit, in DexGraspBench's format for `eval.py`.

Usage:
    uv run scripts/benchmark/grasp_opt/run_benchmark.py
    uv run scripts/benchmark/grasp_opt/run_benchmark.py --hands shadow --methods LM-sdf --num-objects 20
"""

import json
import math
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple
from xml.etree import ElementTree

import mujoco
import numpy as np
import torch
import trimesh
import tyro
import warp as wp
import yaml

from robokit.assets import ROBOKIT_HOME, RUNS_DIR
from robokit.assets.datasets.dexgraspnet import dgn_2k_dir
from robokit.assets.robots.end_effectors import allegro_hand, shadow_hand
from robokit.costs.dense.link_touch_cost import LinkTouchCost
from robokit.geom import SdfVolume, WarpScene
from robokit.helpers.grasp import ContactSamplerConfig, GraspContext, GraspOptimizer, presets
from robokit.opt.gd.optimizer import AnnealedGDOptimizer
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
from robokit.opt.sampler import roberts_samples
from robokit.robo import Robot
from robokit.robo.robot_spec import CollisionGeom, RobotSpec
from robokit.utils.benchmark_utils import run_info, time_ms
from robokit.utils.ee_coord_utils import OPENGL_HAND_COORD_SPEC, HandCoordinateSpec, ee_coord_conversion
from robokit.xform.numpy import matrix_to_quaternion as matrix_to_quaternion_np
from robokit.xform.numpy import quaternion_to_matrix as quaternion_to_matrix_np
from robokit.xform.utils import look_at_rotation
from robokit.xform.warp.torch_wrappers import (
    euler_angles_to_matrix,
    matrix_to_euler_angles,
    matrix_to_quaternion,
    quaternion_to_matrix,
)


@dataclass(frozen=True)
class Paths:
    """The objects, setup_data.py's checkouts and files derived from them, and the outputs."""

    objects: Path = field(default_factory=dgn_2k_dir)
    cache: Path = ROBOKIT_HOME / "grasp_opt"  # setup_data.py's
    outputs: Path = RUNS_DIR / "benchmark/grasp_opt"
    dgb_hands: Path = cache / "DexGraspBench/assets/hand"  # the MJCFs DexGraspBench evaluates
    bodex_content: Path = cache / "BODex/src/curobo/content"


@dataclass(frozen=True)
class Scene:
    """One floating object at one scale: DGN_2k's simplified mesh at the origin."""

    scene_id: str  # `<object>/<scale file>`
    obj: str
    mesh: str
    scale: float


@dataclass(frozen=True)
class Hand:
    """A floating hand as the LM and GD baselines load it (graspkit 0.1.0's setup of DexGraspBench's hands)."""

    path: Path  # URDF or MJCF
    spheres: Path
    ignore: Optional[Path]  # the sphere pairs self-collision skips
    init_q: Tuple[float, ...]  # the seeds' mean joints: curled, so grasps start wrapping
    contacts: Optional[Dict[str, int]]  # candidate contact points per link; None: 10 on every link
    thumb: Tuple[str, ...]  # links whose candidates face the fingers' up axis, the others the palm's
    fingertips: Tuple[str, ...]  # LM draws each one's closest sphere onto the object
    mount: str  # the link `spec` describes
    spec: HandCoordinateSpec
    R_urdf_mj: np.ndarray  # DexGraspBench's palm in the hand's root frame
    keep_world_link: bool = False


PATHS = Paths()
HANDS = {
    "shadow": Hand(
        shadow_hand.MJ_DESCRIPTION_DIR_RIGHT / "right_hand.xml",  # DexGraspBench's own Shadow model
        shadow_hand.MJ_COLLISION_SPHERE_PATH_RIGHT,
        None,
        # FF, MF, RF: J4 spread, J3 / J2 / J1 flex; LF: J5 metacarpal, then as they; TH: J5 base, J4 opposition, J3-J1
        (0.0, 0.3, 0.4, 0.4) * 3 + (0.0, 0.0, 0.3, 0.4, 0.4, 0.2, 0.8, 0.2, 0.3, 0.0),
        {"rh_thproximal": 5, "rh_thmiddle": 10, "rh_thdistal": 20}
        | {f"rh_{f}{part}": n for f in ("ff", "mf", "rf", "lf") for part, n in (("middle", 5), ("distal", 10))},
        ("rh_thproximal", "rh_thhub", "rh_thmiddle", "rh_thdistal"),
        ("rh_thdistal", "rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal"),
        "rh_palm",
        shadow_hand.EE_COORD_SPEC_RIGHT,
        np.eye(3),
        keep_world_link=True,  # the floating base at the MJCF's worldbody, DexGraspBench's free joint frame
    ),
    "allegro": Hand(
        allegro_hand.URDF_GLB_PATH_RIGHT,
        allegro_hand.COLLISION_SPHERE_PATH_RIGHT,
        allegro_hand.SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT,
        (0.0, 0.44, 0.33, 0.52, 0.0, 0.19, 0.73, 0.15, 0.0, 0.29, 0.56, 0.38, 1.2, 0.0, 0.0, 0.0),
        None,
        ("link_12.0", "link_13.0", "link_14.0", "link_15.0", "link_15.0_tip"),
        ("link_15.0_tip", "link_3.0_tip", "link_7.0_tip", "link_11.0_tip"),
        allegro_hand.MOUNT_LINK_NAME_RIGHT,
        allegro_hand.EE_COORD_SPEC_RIGHT,
        np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]),
    ),
}


def bodex_hand(hand: str) -> dict:
    """Load BODex's hand model and constants: URDF, collision and contact spheres, pressure groups and init joints.

    Returns:
        The hand's robot and shapes, with `T_root_mj` placing DexGraspBench's MJCF root in the URDF root's frame.
    """
    name = {"allegro": "allegro.yml", "shadow": "right_shadow_hand_sim.yml"}[hand]
    kin = yaml.safe_load((PATHS.bodex_content / "configs/robot" / name).read_text())["robot_cfg"]["kinematics"]
    manip = yaml.safe_load((PATHS.bodex_content / f"configs/manip/sim_{hand}/fc.yml").read_text())
    urdf = PATHS.bodex_content / "assets" / kin["urdf_path"]
    if hand == "shadow":  # rooted at the palm, J1 following J2 through the tendon; a copy keeps the mesh paths
        tree = ElementTree.parse(urdf)
        for elem in list(tree.getroot()):
            if elem.get("name") in ("rh_forearm", "rh_wrist", "rh_WRJ2", "rh_WRJ1"):
                tree.getroot().remove(elem)
            elif elem.tag == "joint" and elem.get("name", "").endswith("J1") and elem.get("name")[3:5] != "TH":
                ElementTree.SubElement(elem, "mimic", joint=elem.get("name")[:-1] + "2", multiplier="1", offset="0")
        urdf = urdf.with_name("right_sim_coupled.urdf")
        tree.write(urdf)
    contacts = [c.split("/") for c in manip["grasp_contact_strategy"]["contact_points_name"]]
    ignore = PATHS.cache / f"bodex_{hand}_ignore.yaml"
    ignore.write_text(yaml.safe_dump({"self_collision_ignore": kin["self_collision_ignore"]}))
    mj = mujoco.MjModel.from_xml_path(str(PATHS.dgb_hands / hand / "right_hand.xml"))
    mj_joints = [mj.joint(j).name for j in range(mj.njnt)]
    spheres = PATHS.bodex_content / "configs/robot" / kin["collision_spheres"]
    spec = RobotSpec.parse(urdf, load_meshes=True, load_collision_spheres=True, collision_spheres_path=spheres,
                           self_collision_ignore_path=ignore)  # fmt: skip
    T_root_mj = np.eye(4)
    if hand == "allegro":
        joint_names = [f"joint_{k}.0" for k in range(16)]  # the MJCF's ffj0 ... thj3, in order
        init = dict(zip(joint_names, manip["seeder_cfg"]["q"]))
        T_root_mj[:3, :3] = HANDS["allegro"].R_urdf_mj
    else:
        joint_names = mj_joints
        bodex_order = [n for n in mj_joints if "TH" in n] + [n for n in mj_joints if "TH" not in n]  # TH, FF ... LF
        init = dict(zip(bodex_order, manip["seeder_cfg"]["q"]))
        T_root_mj[2, 3] = -0.034  # the MJCF palm sits 3.4 cm above its world body
    # DexGraspBench's MJCF geoms at zero joints (root frame): fingertip candidates, the geoms and pairs MuJoCo collides
    data = mujoco.MjData(mj)
    mujoco.mj_kinematics(mj, data)
    tips = {"link_3.0_tip": "ff_tip", "link_7.0_tip": "mf_tip", "link_11.0_tip": "rf_tip", "link_15.0_tip": "th_tip"}
    kinds = {
        int(getattr(mujoco.mjtGeom, f"mjGEOM_{k.upper()}")): k for k in ("sphere", "capsule", "ellipsoid", "cylinder")
    }
    kinds |= {int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_MESH): "mesh"}
    geoms = [g for g in range(mj.ngeom) if mj.geom_contype[g] | mj.geom_conaffinity[g]]
    fingertips, self_geoms = [], []
    for g in geoms:
        c, R, size, kind = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3), mj.geom_size[g], int(mj.geom_type[g])
        body = mj.body(mj.geom_bodyid[g]).name
        vertices = None
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            adr, num = mj.mesh_vertadr[mj.geom_dataid[g]], mj.mesh_vertnum[mj.geom_dataid[g]]
            vertices = mj.mesh_vert[adr : adr + num].astype(np.float64)
        T_mj_geom = np.eye(4)
        T_mj_geom[:3, :3], T_mj_geom[:3, 3] = R, c
        self_geoms.append((body, kinds[kind], size.astype(np.float64), T_mj_geom, vertices))
        if body in [tips.get(link, link) for link, _ in contacts]:
            if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                axis = np.c_[np.zeros((9, 2)), np.linspace(-size[1], size[1], 9)]
                fingertips.append((body, axis @ R.T + c, float(size[0])))
            else:  # a mesh (or box) fingertip: samples of its convex hull
                mesh = trimesh.creation.box(2 * size) if vertices is None else trimesh.convex.convex_hull(vertices)
                fingertips.append(
                    (body, trimesh.sample.sample_surface(mesh, BENCH.tip_samples, seed=0)[0] @ R.T + c, 0.0)
                )
    order = [tips.get(link, link) for link, _ in contacts]
    fingertips = sorted(fingertips, key=lambda f: order.index(f[0]))
    bodies = [mj.geom_bodyid[g] for g in geoms]
    weld = [w if w else b for b, w in enumerate(mj.body_weldid)]  # the root, welded to the world, stays itself
    parent = [weld[mj.body_parentid[w]] if w else -1 for w in weld]
    excluded = {(e >> 16, e & 0xFFFF) for e in mj.exclude_signature}
    self_pairs = [
        (i, j)
        for i in range(len(geoms))
        for j in range(i + 1, len(geoms))
        if (wi := weld[bodies[i]]) != (wj := weld[bodies[j]])
        and wj != parent[wi]
        and wi != parent[wj]
        and not {(bodies[i], bodies[j]), (bodies[j], bodies[i])} & excluded
    ]
    transfer = yaml.safe_load((PATHS.bodex_content / "configs/robot" / kin["hand_pose_transfer_path"]).read_text())
    ((r, t),) = [(np.array(v["r"]), np.array(v["t"])) for v in transfer.values()]
    return {
        "transfer": (r, t),  # the init frame (axes palm, thumb, finger) in the root link's frame
        "seeder": manip["seeder_cfg"],
        "robot": Robot(spec),
        "init_q": tuple(init[n] for n in spec.actuated_joint_names),
        "contacts": contacts,
        "fingertips": fingertips,  # per contact: (MJCF body, candidate centers, radius)
        "self_geoms": self_geoms,  # per geom: (MJCF body, type, size, pose, mesh vertices)
        "self_pairs": self_pairs,
        "mj_bodies": [
            (mj.body(b).name, data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()) for b in range(1, mj.nbody)
        ],
        "groups": [(list(i), float(v)) for i, v in manip["grasp_cfg"]["ge_param"]["pressure_constraints"]],
        "T_root_mj": T_root_mj,
        "joint_names": joint_names,  # the URDF joint each MJCF joint is, in MJCF order
    }


# (optimizer or energy, collision geometry); sdf is a 64^3 SDF baked from the object mesh
METHODS = {
    "LM-mesh": ("lm", "mesh"),
    "GD-mesh": ("gd", "mesh"),
    "LM-sdf": ("lm", "sdf"),
    "GD-sdf": ("gd", "sdf"),
    "QP": ("qp", "sdf"),  # coarse to fine: the SDF for every seed, the exact mesh for the best two
}
SOLVE_TIMES: list[float] = []


@dataclass(frozen=True)
class Bench:
    """The baselines' seeds and budgets, and the QP method's (`presets.build_wrench_qp_config`) seeds and data."""

    gd_iters: int = 6000  # DexGraspNet's annealed-GD budget; LM runs graspkit's fixed 64 iterations
    pre_gap: float = 0.01  # BODex's fingertips this far off the surface (pre-grasp), then past it (squeeze)
    candidates: int = 16  # BODex's seeds per grasp
    touch_seeds: int = 2  # the seeds per grasp the fine touch refines
    tip_samples: int = 256  # samples of a mesh fingertip's convex hull, its contact candidates
    qp_scenes_per_batch: int = 100  # Shadow at 400 overflows a 3090's 24 GB
    sdf_voxel: float = 0.03  # mesh units: the median object (1.4) plus padding over 64 voxels
    sdf_padding: float = 0.25  # mesh units an object's SDF reaches past it
    sdf_resolution: int = 64  # voxels across an object's padded SDF volume
    lm_seeds: int = 24  # LM: each seed with 23 Roberts offsets of it, the best one kept
    lm_seed_q: float = 0.2  # the offsets' share of each joint's range ...
    lm_seed_base: float = 0.05  # ... and meters of the wrist
    seed_distance: Tuple[float, float] = (0.02, 0.2)  # the baselines' seeds: the palm this far off the object ...
    seed_spin: Tuple[float, float] = (-math.pi, math.pi)  # ... turned about its normal by this ...
    seed_tilt: Tuple[float, float] = (-math.pi / 18, math.pi / 18)  # ... and tilted this much about either other axis
    seed_jitter: float = 0.05  # the seeds' joint noise (rad)


BENCH = Bench()


def _timed(solve: Callable) -> Callable:
    """Wrap a solver's `solve` so only the iterations are timed, not scene loading, sampling or solver setup."""

    def wrapper(*args, **kwargs):
        ms, out = time_ms(lambda: solve(*args, **kwargs), iters=1, warmup=0)
        SOLVE_TIMES.append(float(ms[0]) / 1e3)
        return out

    return wrapper


for _solver in (PopulationSolver, AnnealedGDOptimizer):  # LM, GD
    _solver.solve = _timed(_solver.solve)


def object_scenes(scenes: list, kind: str, device: str, previous: Optional[WarpScene] = None) -> WarpScene:
    """The objects, one scene each: `mesh`, `sdf` (a 64-voxel SDF) or `fine` (exact near it); updates `previous`."""
    offsets = np.arange(len(scenes) + 1, dtype=np.int32)
    scales = wp.array(np.array([s.scale for s in scenes], np.float32), dtype=wp.float32, device=device)
    if kind == "sdf":  # the volume spans the mesh, padded, in mesh units
        volumes = []
        for s in scenes:
            bounds = trimesh.load(s.mesh, force="mesh").bounds
            voxel = float((bounds[1] - bounds[0] + 2.0 * BENCH.sdf_padding).max()) / BENCH.sdf_resolution
            volumes.append(SdfVolume.from_mesh(s.mesh, voxel, BENCH.sdf_padding, device=device, cache=True))
        if previous is None:
            return WarpScene(len(scenes), device).add("volume", volumes, offsets, scales=scales)
        previous.update(0, volumes, offsets, scales=scales)
        return previous
    paths = [s.mesh for s in scenes]
    if previous is None:
        sdf = {"enable_sdf": True, "sdf_voxel_size": BENCH.sdf_voxel, "sdf_padding": BENCH.sdf_padding}
        return WarpScene(len(scenes), device).add(
            "mesh", paths, offsets, scales=scales, **(sdf if kind == "fine" else {})
        )
    previous.update(0, paths, offsets, scales=scales)
    return previous


class StagedGraspOptimizer:
    """BODex's staged method (`presets.build_wrench_qp_config`) on its own hand model, seeded by BODex's seeder."""

    def __init__(self, hand: dict, device: torch.device):
        self.device, self.robot = device, hand["robot"]
        spec = self.robot.spec
        # the MJCF's shapes in their URDF links' frames, from FK at zero joints with the MJCF root at the origin
        T = np.linalg.inv(hand["T_root_mj"])
        T_world_base = np.r_[T[:3, 3], matrix_to_quaternion_np(T[:3, :3])].astype(np.float32)
        zero = np.zeros((1, self.robot.num_actuated_joints), np.float32)
        T_world_link = self.robot.forward_kinematics_numpy(zero, T_world_base[None], device=str(device))[0]
        R_link = quaternion_to_matrix_np(T_world_link[:, 3:])
        # each MJCF body's link is the one of its name, else the one whose frame it shares
        link_of = {name: spec.link_names.index(name) for name, _, _ in hand["mj_bodies"] if name in spec.link_names}
        for name, xpos, xmat in hand["mj_bodies"]:
            same = np.all(np.isclose(T_world_link[:, :3], xpos, atol=1e-4), 1) & np.all(
                np.isclose(R_link, xmat, atol=1e-3), (1, 2)
            )
            link_of.setdefault(name, int(np.flatnonzero(same)[0]) if same.any() else -1)
        to_link = lambda k, x: (x - T_world_link[k, :3]) @ R_link[k]
        tip_candidates = np.stack(  # in the frames of BODex's contact links, which carry them
            [
                to_link(spec.link_names.index(link), p)
                for (link, _), (_, p, _) in zip(hand["contacts"], hand["fingertips"])
            ]
        )
        tip_radii = np.array([r for _, _, r in hand["fingertips"]])
        self_geoms = []
        for body, kind, size, T_mj_geom, vertices in hand["self_geoms"]:
            k = link_of[body]
            T_link_mj = np.eye(4)
            T_link_mj[:3, :3], T_link_mj[:3, 3] = R_link[k].T, -R_link[k].T @ T_world_link[k, :3]
            self_geoms.append(CollisionGeom(spec.link_names[k], kind, size, T_link_mj @ T_mj_geom, vertices))
        self.config = presets.build_wrench_qp_config(
            self.robot,
            [(link, int(k)) for link, k in hand["contacts"]],
            hand["groups"],
            fingertips=(tip_candidates, tip_radii),
            hand_geoms=self_geoms,
            hand_pairs=hand["self_pairs"],
            seeds=BENCH.candidates,
            keep=BENCH.touch_seeds,
            gap=BENCH.pre_gap,
        )
        self.transfer, self.seeder, self.init_q = hand["transfer"], hand["seeder"], hand["init_q"]
        self.problems = {}

    def optimize(self, scenes: list, num_grasps: int) -> tuple:
        """Pre-grasp, grasp and squeeze `(n_scene, num_grasps, xyz + rxyz + q)` for each scene."""
        device, n_scene = self.device, len(scenes)
        info = [
            json.loads((PATHS.objects / "processed_data" / s.obj / "info/simplified.json").read_text()) for s in scenes
        ]
        scales = np.array([s.scale for s in scenes])
        centers = np.array([i["gravity_center"] for i in info]) * scales[:, None]
        lengths = np.linalg.norm(np.array([i["obb"] for i in info]) * scales[:, None], axis=1) / 2
        key, wp_device = (n_scene, num_grasps), f"cuda:{device.index or 0}"
        n_seed = n_scene * num_grasps * BENCH.candidates
        if key not in self.problems:  # the objects and their optimizer (its graphs) per batch layout, built once
            # the coarse object: its baked SDF; the fine one: its exact mesh within 4 voxels of the surface, SDF beyond
            coarse, fine = object_scenes(scenes, "sdf", wp_device), object_scenes(scenes, "fine", wp_device)
            self.problems[key] = (coarse, fine, GraspOptimizer(self.config, self.robot, None, coarse, fine=fine))
        coarse, fine, optimizer = self.problems[key]
        object_scenes(scenes, "sdf", wp_device, coarse)
        object_scenes(scenes, "fine", wp_device, fine)
        optimizer.set_objects(centers, lengths)
        sd = self.seeder
        surface = []  # BODex's seed points, on the object's hull inflated by 10 cm (its world update samples them)
        for s in scenes:
            mesh = trimesh.load(s.mesh, force="mesh").apply_scale(s.scale)
            mesh.vertices += sd["obj_sample"]["inflate"] * mesh.vertex_normals
            hull = mesh.convex_hull
            p, f = trimesh.sample.sample_surface_even(hull, sd["obj_sample"]["num"], seed=0)
            surface.append((np.asarray(p), hull.face_normals[f]))

        def staged() -> tuple:
            """Seeding, then the optimizer's solves, ranking, touch and squeeze; not scene setup."""
            # BODex's seeder: the palm faces a seed point, then jitters
            rng = np.random.default_rng(int(torch.randint(0, 2**31, (1,))))
            points, normals = [], []
            for p, nrm in surface:
                idx = rng.integers(0, len(p), num_grasps * BENCH.candidates)
                points.append(p[idx])
                normals.append(nrm[idx])
            points, palm = np.concatenate(points), -np.concatenate(normals)
            ref = np.where(np.abs(palm[:, 1:2]) > 0.99, [[0.0, 0.0, 1.0]], [[0.0, 1.0, 0.0]])
            thumb = ref - (ref * palm).sum(1, keepdims=True) * palm
            thumb /= np.linalg.norm(thumb, axis=1, keepdims=True)
            lo, hi = sd["jitter_dist"][0] + sd["jitter_angle"][0], sd["jitter_dist"][1] + sd["jitter_angle"][1]
            jit = rng.uniform(lo, hi, (n_seed, 6))
            ang = torch.as_tensor(np.deg2rad(jit[:, 3:]), dtype=torch.float32)
            R = np.stack([palm, thumb, np.cross(palm, thumb)], -1)  # init frame: palm, thumb, finger axes
            R = R @ euler_angles_to_matrix(ang.flip(-1), "ZYX").numpy()  # BODex: roll about the palm axis, then tilt
            t = points - (R @ jit[:, :3, None])[..., 0]
            r_tr, t_tr = self.transfer
            R_root = torch.as_tensor(R @ r_tr, dtype=torch.float32)
            base = torch.cat([torch.as_tensor(t + R @ t_tr, dtype=torch.float32), matrix_to_quaternion(R_root)], -1)
            q = torch.as_tensor(self.init_q, dtype=torch.float32, device=device).expand(n_seed, -1).contiguous()
            q_g, base_g, _ = optimizer.solve_torch(q, base.to(device))
            pre_q, pre_base, squeeze_q = (wp.to_torch(x) for x in (*optimizer.pre_grasp, optimizer.squeeze_q))
            results = []
            for q_s, base_s in ((pre_q, pre_base), (q_g, base_g), (squeeze_q, base_g)):
                euler = matrix_to_euler_angles(quaternion_to_matrix(base_s[:, 3:]), "rxyz")
                results.append(torch.cat([base_s[:, :3], euler, q_s], -1).reshape(n_scene, num_grasps, -1))
            return tuple(results)

        timed = len(SOLVE_TIMES)
        ms, out = time_ms(staged, iters=1, warmup=0)
        SOLVE_TIMES[timed:] = [float(ms[0]) / 1e3]
        return out


class BaselineGraspOptimizer:
    """graspkit 0.1.0's LM or GD baseline on RoboKit's `GraspOptimizer`: its seeds, contact candidates and energy."""

    def __init__(self, name: str, robot: Robot, lm: bool, geometry: str, device: torch.device):
        self.hand, self.robot, self.lm, self.geometry, self.device = HANDS[name], robot, lm, geometry, device
        hand, spec = self.hand, robot.spec
        # the palm's and the fingers' axes in the hand's root frame, which the seeds and the candidates face
        zero = np.zeros((1, robot.num_actuated_joints), np.float32)
        R_link = quaternion_to_matrix_np(robot.forward_kinematics_numpy(zero)[0, :, 3:])
        R_root_mount = np.round(R_link[0].T @ R_link[spec.link_names.index(hand.mount)])  # axis-aligned
        palm, fingers = (R_root_mount @ v for v in (hand.spec.palm_forward_vec, hand.spec.four_fingers_up_vec))
        R_opengl_mount = ee_coord_conversion(hand.spec, OPENGL_HAND_COORD_SPEC)
        self.to_opengl = torch.from_numpy((R_opengl_mount @ R_root_mount.T).astype(np.float32))
        # contact candidates: per link, n farthest-point samples of its mesh facing the palm's (thumb: fingers') axis
        meshes = Robot.load(hand.path, load_meshes=True)
        R_mesh = quaternion_to_matrix_np(
            meshes.forward_kinematics_numpy(zero[:, : meshes.num_actuated_joints])[0, :, 3:]
        )
        points = {}
        for k, link in enumerate(meshes.spec.link_names):
            if hand.contacts is not None and link not in hand.contacts:
                continue
            n = 10 if hand.contacts is None else hand.contacts[link]
            mesh = meshes.spec.get_link_mesh(link, mode="collision", return_mesh=True)
            if len(mesh.faces) == 0:
                continue
            dense, faces = mesh.sample(100 * n, return_index=True, seed=0)
            facing = fingers if link in hand.thumb else palm
            pts = dense[(mesh.face_normals[faces] @ R_mesh[k].T) @ facing > 0.7]
            if len(pts) > n:
                keep, gap = np.zeros(n, np.int64), np.full(len(pts), np.inf, np.float32)
                for i in range(1, n):
                    gap = np.minimum(gap, np.sum((pts - pts[keep[i - 1]]) ** 2, axis=-1))
                    keep[i] = int(np.argmax(gap))
                pts = pts[keep]
            if len(pts):
                points[link] = pts.tolist()
        self.contacts = PATHS.cache / f"{name}_contact_points.json"
        self.contacts.write_text(json.dumps(points))
        if lm:  # LM on raw residuals; 24 seeds a grasp, contacts redrawn every 8 iterations, the fingertips drawn in
            config = presets.build_lm_config(num_contacts=4)
            lm_config = LMOptimizerConfig(max_iter=64, lm_lambda=1.0, cuda_graph_mode="iter", early_stopping_interval=0)
            config.solver = PopulationSolverConfig(
                stages=[Stage(64, BENCH.lm_seeds, lm_config, sample_every=8)],
                samplers=[ContactSamplerConfig()],
                cuda_graph_mode="iter",
                use_early_stopping=False,
            )
            ctx = GraspContext
            touch = LinkTouchCost(
                link_names=hand.fingertips, scene=ctx.TARGET, scene_indices=ctx.SCENE_INDICES, weight=10.0
            )
            config.add(touch, name="fingertips")
        else:  # DexGraspNet's annealing
            config = presets.build_annealed_gd_config(num_contacts=4)
            config.solver = replace(config.solver, max_iter=BENCH.gd_iters)
        self.config, self.problems = config, {}

    def optimize(self, scenes: list, num_grasps: int) -> torch.Tensor:
        """Grasps `(n_scene, num_grasps, xyz + rxyz + q)` from graspkit's floating-hand seeds."""
        robot, device, n_scene, wp_device = self.robot, self.device, len(scenes), f"cuda:{self.device.index or 0}"
        if n_scene in self.problems:  # each batch size's objects, updated in place under its captured graphs
            meshes, solved, optimizer = self.problems[n_scene]
            for scene in meshes:
                object_scenes(scenes, "mesh", wp_device, scene)
            for scene in solved if self.geometry == "sdf" else ():
                object_scenes(scenes, "sdf", wp_device, scene)
        else:  # the objects twice, as targets and as obstacles: exact for the seeds, `geometry` for the optimizer
            meshes = tuple(object_scenes(scenes, "mesh", wp_device) for _ in range(2))
            solved = (
                meshes if self.geometry == "mesh" else tuple(object_scenes(scenes, "sdf", wp_device) for _ in range(2))
            )
            optimizer = GraspOptimizer(self.config, robot, self.contacts, *solved)
            self.problems[n_scene] = (meshes, solved, optimizer)
        # seeds: per grasp 10 points in [-1, 1]^3, the palm facing each one's nearest object point; those outside
        n_pts = 10 * num_grasps
        rand = torch.rand((n_scene, n_pts, 3), device=device) * 2.0 - 1.0
        offsets = torch.arange(0, n_scene * n_pts + 1, n_pts, device=device)
        nearest = meshes[0].query_sdf_torch(rand.reshape(-1, 3), offsets)[2].reshape_as(rand)
        lo, hi = BENCH.seed_distance
        tl = nearest + (lo + (hi - lo) * torch.rand_like(rand[..., 0:1])) * torch.nn.functional.normalize(
            rand - nearest, dim=-1
        )
        R = look_at_rotation(tl, nearest, torch.tensor([0.0, 0.0, 1.0], device=device))
        (spin_lo, spin_hi), (tilt_lo, tilt_hi) = BENCH.seed_spin, BENCH.seed_tilt
        spin = spin_lo + (spin_hi - spin_lo) * torch.rand_like(tl[..., 0])
        tilt = [tilt_lo + (tilt_hi - tilt_lo) * torch.rand_like(tl[..., 0]) for _ in range(2)]
        R = R @ euler_angles_to_matrix(torch.stack([spin, *tilt], -1), axes="szyx")
        R = R @ self.to_opengl.to(device)
        outside = meshes[1].query_sdf_torch(tl.reshape(-1, 3), offsets)[0].reshape(n_scene, n_pts) > 0
        picks = []
        for row in outside:
            valid = torch.nonzero(row).squeeze(1)
            if len(valid) == 0:
                picks.append(torch.randint(0, n_pts, (num_grasps,), device=device))
            elif len(valid) < num_grasps:
                picks.append(valid[torch.randint(0, len(valid), (num_grasps,), device=device)])
            else:
                picks.append(valid[torch.randperm(len(valid))[:num_grasps]])
        pick = torch.stack(picks)
        R, tl = R.gather(1, pick[..., None, None].expand(-1, -1, 3, 3)), tl.gather(1, pick[..., None].expand(-1, -1, 3))
        limits = torch.as_tensor(robot.spec.actuated_joint_limits, dtype=torch.float32, device=device)
        q = torch.tensor(self.hand.init_q, device=device).expand(n_scene, num_grasps, -1)
        q = (q + torch.randn_like(q) * BENCH.seed_jitter).clamp(limits[:, 0], limits[:, 1])
        x = torch.cat([tl, matrix_to_euler_angles(R, "rxyz"), q], -1).reshape(n_scene * num_grasps, -1)
        if self.lm:  # each seed and 23 Roberts offsets of it
            n, seeds = len(x), BENCH.lm_seeds
            x = x.repeat_interleave(seeds, 0)
            dq = torch.as_tensor(roberts_samples(seeds, x.shape[1] - 6) - 0.5, dtype=torch.float32, device=device)
            dt = torch.as_tensor(roberts_samples(seeds, 3) - 0.5, dtype=torch.float32, device=device)
            q = x[:, 6:] + dq.repeat(n, 1) * BENCH.lm_seed_q * (limits[:, 1] - limits[:, 0])
            q = torch.max(torch.min(q, limits[:, 1]), limits[:, 0])
            x = torch.cat([x[:, :3] + dt.repeat(n, 1) * BENCH.lm_seed_base, x[:, 3:6], q], -1)
        base = torch.cat([x[:, :3], matrix_to_quaternion(euler_angles_to_matrix(x[:, 3:6], "rxyz"))], -1)
        q, base, _ = optimizer.solve_torch(x[:, 6:], base, seed=int(torch.initial_seed() % 2147483647))
        euler = matrix_to_euler_angles(quaternion_to_matrix(base[:, 3:]), "rxyz")
        return torch.cat([base[:, :3], euler, q], -1).reshape(n_scene, num_grasps, -1)


@dataclass
class Config:
    hands: tuple[str, ...] = tuple(HANDS)
    methods: tuple[str, ...] = tuple(METHODS)
    num_objects: int = 0
    """Evenly spaced subset of the 2,397 objects for quick runs; 0 uses all of them (the paper's 9,588 scenes)."""
    grasps_per_scene: int = 10
    scenes_per_batch: int = 400
    seed: int = 0
    outputs: Path = PATHS.outputs  # runs go to <outputs>/<hand>/<method>/


def main(cfg: Config) -> None:
    objects = sorted(json.loads((PATHS.objects / "valid_split/all.json").read_text()))
    if cfg.num_objects:
        objects = objects[:: len(objects) // cfg.num_objects][: cfg.num_objects]
    scenes = []
    for obj in objects:
        for path in sorted((PATHS.objects / "scene_cfg" / obj / "floating").glob("*.npy")):  # scale006 ... scale012
            scale = float(np.load(path, allow_pickle=True).item()["scene"][obj]["scale"][0])
            mesh = str(PATHS.objects / "processed_data" / obj / "mesh/simplified.obj")
            scenes.append(Scene(f"{obj}/{path.stem}", obj, mesh, scale))
    print(f"{len(objects)} objects, {len(scenes)} scenes x {cfg.grasps_per_scene} grasps")

    for hand in cfg.hands:
        for name in cfg.methods:
            backend, geometry = METHODS[name]
            size = min(cfg.scenes_per_batch, BENCH.qp_scenes_per_batch) if backend == "qp" else cfg.scenes_per_batch
            batches = [scenes[i : i + size] for i in range(0, len(scenes), size)]
            T_root_mj, joint_names = np.eye(4), None
            T_root_mj[:3, :3] = HANDS[hand].R_urdf_mj
            if backend == "qp":  # the staged method plans on BODex's own hand model
                bodex = bodex_hand(hand)
                robot, T_root_mj, joint_names = bodex["robot"], bodex["T_root_mj"], bodex["joint_names"]
            else:
                h = HANDS[hand]
                robot = Robot(RobotSpec.parse(h.path, load_meshes=True, load_collision_spheres=True,
                                              collision_spheres_path=h.spheres, self_collision_ignore_path=h.ignore,
                                              keep_mjcf_world_link=h.keep_world_link))  # fmt: skip
            # DexGraspBench wants every MJCF joint, in file order
            mj_joints = [robot.spec.joint_names.index(n) for n in joint_names or robot.spec.nonfixed_joint_names]
            T_root_mj = torch.tensor(T_root_mj, dtype=torch.float32)
            out = cfg.outputs / hand / name
            shutil.rmtree(out, ignore_errors=True)  # first, so a stale timing.json never marks this run done
            device = torch.device("cuda")
            if backend == "qp":
                optimizer = StagedGraspOptimizer(bodex, device)
            else:
                optimizer = BaselineGraspOptimizer(hand, robot, backend == "lm", geometry, device)
            for batch in {len(b): b for b in batches}.values():  # untimed warm-up per batch size: kernels, graphs
                optimizer.optimize(batch, cfg.grasps_per_scene)
            SOLVE_TIMES.clear()

            def to_mj(q: torch.Tensor) -> tuple:
                """`xyz + rxyz + joints` -> DexGraspBench's root `xyz + wxyz` and every MJCF joint."""
                q = q.cpu()
                joints = robot.map_to_full_joint_values_torch(q[..., 6:])[..., mj_joints]
                R_world_root = euler_angles_to_matrix(q[..., 3:6], "rxyz")
                xyz = q[..., :3] + (R_world_root @ T_root_mj[:3, 3:]).squeeze(-1)
                q_wxyz = matrix_to_quaternion(R_world_root @ T_root_mj[:3, :3])
                return torch.cat([xyz, q_wxyz], -1).numpy(), joints.numpy()

            for b, batch in enumerate(batches):
                torch.manual_seed(cfg.seed + b)  # the seeds' draws; GD's and the contacts' RNG take it too
                timed = len(SOLVE_TIMES)
                out_q = optimizer.optimize(batch, cfg.grasps_per_scene)  # (scenes, grasps, xyz + rxyz + joints)
                if isinstance(out_q, tuple):  # staged: its own pre-grasp, grasp and squeeze
                    (pre_root, pre_joints), (root, joints), (squeeze_root, squeeze_joints) = map(to_mj, out_q)
                else:  # the paper's rule for methods without a pre-grasp
                    root, joints = to_mj(out_q)
                    pre_root, pre_joints, squeeze_root, squeeze_joints = root, 0.9 * joints, root, 1.1 * joints
                for i, scene in enumerate(batch):
                    obj, scale_name = scene.scene_id.split("/")
                    (out / "graspdata" / obj / scale_name).mkdir(parents=True)
                    for k in range(cfg.grasps_per_scene):
                        grasp = {
                            "obj_path": f"assets/object/DGN_2k/processed_data/{obj}",  # relative to DexGraspBench
                            "obj_scale": scene.scale,
                            "obj_pose": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                            "pregrasp_qpos": np.r_[pre_root[i, k], pre_joints[i, k]],
                            "grasp_qpos": np.r_[root[i, k], joints[i, k]],
                            "squeeze_qpos": np.r_[squeeze_root[i, k], squeeze_joints[i, k]],
                        }
                        np.save(out / "graspdata" / obj / scale_name / f"{k}.npy", grasp)
                print(f"[{hand} {name}] batch {b + 1}/{len(batches)} solve={sum(SOLVE_TIMES[timed:]):.2f}s")
            timing = {
                "grasps": len(scenes) * cfg.grasps_per_scene,
                "time_s": sum(SOLVE_TIMES),
                "scenes_per_solve": size,
                "seed": cfg.seed,
                **run_info(),
            }
            (out / "timing.json").write_text(json.dumps(timing, indent=1))
            print(f"[{hand} {name}] {timing['grasps']} grasps in {timing['time_s']:.1f}s -> {out}")
            del optimizer
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(tyro.cli(Config))
