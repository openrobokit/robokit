# /// script
# requires-python = ">=3.10"
# dependencies = [  # `physics`: the offline benchmark's sim stack (run_benchmark.py)
#   "robokit[mjwarp,pt-cu126]",
#   "mujoco==3.17.0",
#   "mujoco-warp==3.17.0",
#   "warp-lang==1.18.0",
# ]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""Dataset example: a dataset's hands retargeted onto any hand around their objects, viewed, then simulated.

Usage:
    uv run src/robokit/examples/optimization/hand_retargeting/08_datasets.py kinematic  # DexYCB on the Sharpa hand
    uv run src/robokit/examples/optimization/hand_retargeting/08_datasets.py view  # its clips, played back
    uv run src/robokit/examples/optimization/hand_retargeting/08_datasets.py kinematic --dataset gigahands --hand shadow
    uv run src/robokit/examples/optimization/hand_retargeting/08_datasets.py kinematic --dataset gigahands --side left
    uv run src/robokit/examples/optimization/hand_retargeting/08_datasets.py physics  # the saved windows, in MuJoCo
    # MANO: docs/guide/assets.md#user-provided-body-models; ARCTIC, GRAB: <NAME>_USERNAME/_PASSWORD
"""

import importlib
import json
import time
from dataclasses import dataclass
from typing import Annotated, Literal, Tuple, Union

import numpy as np
import tyro
import viser
import warp as wp
from viser.extras import ViserUrdf

from robokit.assets import RUNS_DIR
from robokit.assets.datasets import FPS, HandDataset, Side, fill_tracks, gaussian
from robokit.assets.robots.end_effectors import physics_spec
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.robo import Robot
from robokit.utils.visualize_utils import ViserHandSkeleton
from robokit.xform.numpy import matrix_to_euler_angles, quaternion_to_matrix


Hand = Literal["ability", "allegro", "inspire", "leap", "paxini", "shadow", "sharpa", "svh", "wuji", "xhand"]
ASSETS = {"ability": "ability_hand", "allegro": "allegro_hand", "inspire": "inspire_hand", "leap": "leap_hand",
          "paxini": "paxini_hand", "shadow": "shadow_hand", "sharpa": "sharpa_hand", "svh": "schunk_hand",
          "wuji": "wuji_hand_2_2", "xhand": "xhand"}  # fmt: skip
"""Each hand's module in `robokit.assets.robots.end_effectors`; its retargeting preset has its name."""
OUT = RUNS_DIR / "hand_datasets"  # <dataset>/<hand>/<side>/<clip>.npz


@dataclass
class Kinematic:
    """Retarget a dataset's windows onto a hand in one solve, kept out of their objects; save each, print the rate."""

    dataset: HandDataset = "dexycb"
    hand: Hand = "sharpa"
    side: Side = "right"
    """The hands retargeted; "left" or "both": a hand with left collision spheres (`physics`: a left MJCF too)."""
    clips: int = 0
    """The dataset's first clips with objects; 0: all of them."""
    names: Tuple[str, ...] = ()
    """These clips instead, by name."""
    seconds: float = 20.0
    """A window's longest, from its start: the dataset's segments (stages, actions, cycles), or the clip."""


@dataclass
class View:
    """Play the saved windows of a dataset, hand and side over the human's; a dropdown picks another."""

    dataset: HandDataset = "dexycb"
    hand: Hand = "sharpa"
    side: Side = "right"


@dataclass
class Physics:
    """Track the windows `kinematic` saved in physics, on the hands' physics MJCFs; save each, print the scores."""

    dataset: HandDataset = "dexycb"
    hand: Literal["allegro", "inspire", "sharpa", "xhand", "wuji", "leap"] = "sharpa"
    """A hand of `end_effectors.NAMES`, "allegro" or "inspire": SPIDER's MJCF, its preset `spider_<hand>`."""
    side: Side = "right"
    """The hands tracked, as `kinematic` retargeted them."""
    shard: Tuple[int, int] = (0, 1)
    """(k, n): every n-th window from the k-th."""
    batch: int = 50
    """Windows simulated at once: one object's windows together, else a clip's own (their models differ)."""


def kinematic(config: Kinematic) -> None:
    """Load the windows; retarget each hand around every object, all windows at once; save each window."""
    import torch

    from robokit.geom import WarpScene
    from robokit.helpers.hand_retargeting.presets import TARGET_NAMES

    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    wp.init()
    module = importlib.import_module(f"robokit.assets.datasets.{config.dataset}")
    sides = ("right", "left") if config.side == "both" else (config.side,)
    names = list(config.names) or module.clip_names(config.side, objects=True)[: config.clips or None]
    windows = []  # each window's name, clip, frames, hands, objects (mesh, poses)
    for name in names:
        hands, tracks = module.load_clip(name, device=str(wp.get_device()), objects=True, side=config.side)
        tracks = [(mesh, gaussian(T, 2.0)) for mesh, T in fill_tracks(tracks)]  # a noisy track shakes the hand
        if set(hands) != set(sides) or not tracks:
            continue
        tracks = [
            (mesh, np.c_[T[:, :3], T[:, 3:] / np.linalg.norm(T[:, 3:], axis=1, keepdims=True)]) for mesh, T in tracks
        ]
        stages = module.segments(name, config.side)  # the dataset's own segments; none: the whole clip
        for stage, (first, last) in (stages or {0: (0, len(tracks[0][1]))}).items():
            w = slice(first, min(last, first + round(config.seconds * FPS), len(tracks[0][1])))
            if w.stop - w.start < 2:  # a label past the clip's tracked frames
                continue
            T_w = np.stack([T[w] for _, T in tracks], 1)  # (frames, objects, 7)
            moved = np.linalg.norm(T_w[:, :, :3] - T_w[0, :, :3], axis=2).max()
            dot = np.abs(np.einsum("tki,ki->tk", T_w[:, :, 3:], T_w[0, :, 3:])).min()
            if moved < 0.05 and 2 * np.arccos(min(dot, 1.0)) < np.radians(30):  # left alone, it passes: no task
                continue  # every object within DexRetargetBench's success limits (5 cm, 30 deg) of its start
            windows.append((f"{name}__st{stage:02d}" if stages else name, name, (w.start, w.stop),
                            {s: {key: v[w] for key, v in hands[s].items()} for s in sides},
                            [(mesh, T[w]) for mesh, T in tracks]))  # fmt: skip
    if not windows:
        raise SystemExit(f"none of {len(names)} clips has {' and '.join(sides)} hands and objects")
    assets = importlib.import_module(f"robokit.assets.robots.end_effectors.{ASSETS[config.hand]}")
    spider = config.hand in ("allegro", "inspire")  # SPIDER's MJCF and its preset, `spider_<hand>`
    preset = importlib.import_module(
        f"robokit.helpers.hand_retargeting.presets.{'spider_' if spider else ''}{config.hand}"
    )
    # a scene a frame: every object of its window at its pose then, each mesh built once
    lengths = [len(objects[0][1]) for *_, objects in windows]
    starts = np.cumsum([0, *lengths])
    frame_scenes = [np.arange(a, b) for a, b in zip(starts[:-1], starts[1:])]
    built = [[wp.Mesh(points=wp.array(m.vertices.astype(np.float32), dtype=wp.vec3),
                      indices=wp.array(m.faces.astype(np.int32).ravel(), dtype=int)) for m, _ in objects]
             for *_, objects in windows]  # fmt: skip
    meshes = [m for b, n in zip(built, lengths) for _ in range(n) for m in b]
    T = np.concatenate([np.stack([T for _, T in objects], 1).reshape(-1, 7) for *_, objects in windows])
    poses = np.tile(np.eye(4, dtype=np.float32), (len(T), 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = quaternion_to_matrix(T[:, 3:]), T[:, :3]
    counts = np.concatenate([np.full(n, len(objects)) for n, (*_, objects) in zip(lengths, windows)])
    scene = WarpScene(int(starts[-1]), device=wp.get_device())
    scene.add("mesh", meshes, np.r_[0, np.cumsum(counts)], poses=poses)
    packed, qpos, seconds = [[] for _ in windows], [[] for _ in windows], 0.0  # each window's, a hand
    for s, suffix in [(s, "" if s == "right" else "_left") for s in sides]:  # each hand around every object
        path, spheres = (
            (assets.DEX_MJCF_RIGHT, preset.COLLISION_SPHERES)
            if spider
            else (getattr(assets, f"URDF_PATH_{s.upper()}"), getattr(assets, f"COLLISION_SPHERE_PATH_{s.upper()}"))
        )
        spec = getattr(preset, f"spec{suffix}")
        robot = spec.build_robot(
            Robot.load(str(path), load_collision_spheres=True, collision_spheres_path=str(spheres))
        )
        solver = HandRetargeterOffline(getattr(preset, f"offline_object_collision{suffix}"), robot, spec, scene=scene)
        pick = [TARGET_NAMES.index(target) for target in spec.target_names]  # the MANO keypoints its targets are
        tic = time.perf_counter()
        solved = solver.solve_clips([h[s]["keypoints"][:, pick].astype(np.float32) for *_, h, _ in windows],
                                    [h[s]["q_wxyz_world_wrist"].astype(np.float32) for *_, h, _ in windows],
                                    scene_indices=frame_scenes)  # fmt: skip
        seconds += time.perf_counter() - tic
        for i, p in enumerate(solved):
            angles = np.unwrap(matrix_to_euler_angles(quaternion_to_matrix(p[:, 3:7]), "rxyz"), axis=0)
            joints = robot.map_to_full_joint_values_torch(torch.from_numpy(p[:, 7:])).numpy()  # mimics too
            packed[i].append(p)
            qpos[i].append(np.c_[p[:, :3], angles, joints[:, robot.spec.joint_types > 0]])  # the MJCF's moving ones
    frames = sum(len(p[0]) for p in packed) * len(sides)
    print(
        f"{len(windows)} windows of {len(names)} clips: {frames:,} frames in {seconds:.2f} s ({frames / seconds:,.0f}/s)"
    )
    root = OUT / config.dataset / config.hand / config.side
    for (label, name, span, _, objects), p, q in zip(windows, packed, qpos):  # `view`, `physics` reload the clip
        path = root / f"{label}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        reference = np.concatenate([*q, *(T for _, T in objects)], 1)  # the hands' bases and joints; the objects' poses
        np.savez(path, packed=p[0], reference=reference, clip=name, frames=span)
    root.mkdir(parents=True, exist_ok=True)
    (root / "windows.json").write_text(json.dumps([label for label, *_ in windows]))  # this run's, for `physics`
    print(f"saved in {root}")


def physics(config: Physics) -> None:
    """Track each window `kinematic` saved on the hands' physics MJCFs and its objects; save each, print the scores."""
    from dataclasses import replace

    from robokit.env import Build, Env
    from robokit.helpers.sim_mpc import SimMPC, presets
    from robokit.tasks.dex.hoi_tracking import COMPLIANT_SCENE, HOI_TRACKING_COMPLIANT, Reference, build_scene

    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    k, n = config.shard
    module = importlib.import_module(f"robokit.assets.datasets.{config.dataset}")
    sides = ("right", "left") if config.side == "both" else (config.side,)
    solved = OUT / config.dataset / config.hand / config.side
    if not (solved / "windows.json").exists():
        raise SystemExit(f"no windows in {solved}: run `kinematic` with the same dataset, hand and side first")
    files = [solved / f"{label}.npz" for label in json.loads((solved / "windows.json").read_text())][k::n]
    references, objects, articulation, tables = [], [], [], []  # each window's, as `kinematic` loaded it
    meshes, joints = {}, {}  # each clip's
    for path in files:
        saved, clip = np.load(path), str(path.relative_to(solved).with_suffix(""))
        if str(saved["clip"]) not in meshes:  # a clip's windows share its meshes
            tracks = module.load_clip(str(saved["clip"]), device="cpu", objects=True, side=config.side)[1]
            meshes[str(saved["clip"])] = [mesh for mesh, _ in fill_tracks(tracks)]
            joints[str(saved["clip"])] = module.articulation(str(saved["clip"]), tracks)
        references.append({"qpos": saved["reference"], "dt": 1 / FPS, "clip": clip})
        objects.append(meshes[str(saved["clip"])])
        articulation.append(joints[str(saved["clip"])])
        tables.append(module.table(str(saved["clip"])))
    assets = importlib.import_module(f"robokit.assets.robots.end_effectors.{ASSETS[config.hand]}")
    order = sorted(range(len(files)), key=lambda i: -len(references[i]["qpos"]))  # a batch steps as long as its longest
    groups = {}  # windows whose models merge: those of one object, else a clip's own
    for i in order:
        groups.setdefault("" if len(objects[i]) == 1 else id(objects[i]), []).append(i)
    batches = [g[b : b + config.batch] for g in groups.values() for b in range(0, len(g), config.batch)]
    print(f"{len(files)} windows with {' and '.join(sides)} hands and objects", flush=True)
    root, rows, seconds = OUT / "physics" / config.dataset / config.hand / config.side, [], 0.0
    for batch in batches:
        env = planner = None  # the last batch's worlds freed first: two don't fit a 24 GB card
        hands = [physics_spec(assets, sides) for _ in batch]  # the hands' physics MJCFs, the right first
        r = [references[i] for i in batch]
        scene = Build(
            build_scene,
            **COMPLIANT_SCENE,  # DexRetargetBench's physics, as its benchmark runs ours
            scenes=hands,
            references=r,
            objects=[objects[i] for i in batch],
            up=module.UP,
            floor=module.TABLE,
            tables=[tables[i] for i in batch],  # a dataset's own tables: ARCTIC's
            articulation=[articulation[i] for i in batch],  # a dataset's articulated objects: ARCTIC's, OakInk2's
            nconmax=64 * len(sides),
        )
        task = replace(HOI_TRACKING_COMPLIANT, num_envs=len(r), scene=scene)
        env = Env(replace(task, rewards={}))  # it executes; the rollouts score
        planner = SimMPC(presets.hand_retargeting, env, task)
        qpos_ref = env.component(Reference).qpos_ref  # per step, each held at its end
        tic = time.perf_counter()
        states = planner.run(qpos_ref.shape[1]).cpu().numpy().astype(np.float64)  # row k: the state after k steps
        seconds += time.perf_counter() - tic
        for i, ref in enumerate(r):
            q = states[i, : round((len(ref["qpos"]) - 1) / (FPS * env.dt)) + 1]  # the initial state, then its steps'
            model = env.scene.model[i].compile()
            row = HandRetargeterOffline.compute_metrics(model, q[1:], env.dt, palm=f"{sides[0]}_palm",
                                                        reference=qpos_ref[i, : len(q) - 1])  # fmt: skip
            row = {"dataset": config.dataset, "clip": ref["clip"]} | {
                key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()
            }
            path = root / f"{row['clip']}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                path, qpos=q, dt=env.dt, reference=qpos_ref[i], scene=env.scene.model[i].to_xml(), row=json.dumps(row)
            )  # dt: the states' step, not the scene's timestep
            rows.append(row)
    root.mkdir(parents=True, exist_ok=True)
    (root / f"rows_{k}_of_{n}.json").write_text(json.dumps(rows))
    if rows:  # success and ADD-AUC10 means, the rest medians
        m = {key: float(np.nanmedian([row[key] for row in rows])) for key in HandRetargeterOffline.METRICS}
        m |= {key: float(np.mean([row[key] for row in rows])) for key in ("success", "add_auc10")}
        m |= {key: float(np.median([row[key] for row in rows])) for key in ("obj_pos_err", "obj_quat_err")}
        print(f"{len(rows)} clips in {seconds:.0f} s: " + ", ".join(f"{key} {value:.3g}" for key, value in m.items()))
    print(f"saved in {root}")


def view(config: View) -> None:
    """Play the saved windows: the human (green) over the hand (the right one of both), at the clips' rate."""
    root = OUT / config.dataset / config.hand / config.side
    clips = sorted(str(p.relative_to(root).with_suffix("")) for p in root.rglob("*.npz"))
    if not clips:
        raise SystemExit(f"no windows in {root}: run `kinematic` with the same dataset, hand and side first")
    side = "right" if config.side == "both" else config.side
    assets = importlib.import_module(f"robokit.assets.robots.end_effectors.{ASSETS[config.hand]}")
    module = importlib.import_module(f"robokit.assets.datasets.{config.dataset}")
    server = viser.ViserServer()
    server.scene.set_up_direction(module.UP)
    base = server.scene.add_frame("/robot", show_axes=False)
    urdf = ViserUrdf(server, getattr(assets, f"URDF_PATH_{side.upper()}"), root_node_name="/robot")
    human = ViserHandSkeleton(server, "/human")
    clip_menu = server.gui.add_dropdown("clip", options=clips)
    shown, frame, packed, keypoints = "", 0, np.zeros((1, 7)), np.zeros((1, 21, 3))
    while True:
        if clip_menu.value != shown:  # a new pick: its retarget, and its clip's window as `kinematic` loaded it
            shown, frame = clip_menu.value, 0
            saved = np.load(root / f"{shown}.npz")
            packed, (first, last) = saved["packed"], saved["frames"]
            hands = module.load_clip(str(saved["clip"]), device="cpu", side=config.side)[0]
            keypoints = hands[side]["keypoints"][first:last]
            for camera in [server.initial_camera, *(c.camera for c in server.get_clients().values())]:
                camera.look_at, camera.position = keypoints[0, 0], keypoints[0, 0] + 0.4
        with server.atomic():
            base.position, base.wxyz = packed[frame, :3], packed[frame, 3:7]
            urdf.update_cfg(packed[frame, 7:])
            human.update(keypoints[frame])
        frame = (frame + 1) % len(packed)
        time.sleep(1.0 / FPS)


if __name__ == "__main__":
    config = tyro.cli(Union[Annotated[Kinematic, tyro.conf.subcommand("kinematic")],
                            Annotated[Physics, tyro.conf.subcommand("physics")],
                            Annotated[View, tyro.conf.subcommand("view")]])  # fmt: skip
    if isinstance(config, Kinematic):
        kinematic(config)
    elif isinstance(config, Physics):
        physics(config)
    else:
        view(config)
