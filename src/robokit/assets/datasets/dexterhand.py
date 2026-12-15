"""DexterHand: one left hand flipping and turning 7 primitives in its palm at 60 fps (Apache-2.0), from its HF repo."""

import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from robokit.assets import ROBOKIT_HOME
from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, no_articulation, no_segments, no_table
from robokit.xform.numpy import axis_angle_to_matrix, quaternion_to_matrix, rot_tl_to_tf_mat


UP = (0.0, 0.0, -1.0)  # its world's up
TABLE = False  # its objects are held in the air, over no table: no floor
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole
REPO, REVISION = "pku-mocca/DexterHand", "b396b1356f2c786054e41391291172cf5d1e960d"  # DexRetargetBench's pin
DIR = ROBOKIT_HOME / "datasets" / "dexterhand"


def data_dir() -> Path:
    """Its 7 sessions' 60 fps files (`<session>-fps_60.npz`: MANO, object pose, metadata; 137 MB), once.

    >>> sorted(p.name for p in data_dir().glob("*.npz"))[0]  # doctest: +SKIP
    'Cuboid_00-fps_60.npz'
    """
    if not DIR.is_dir():
        from huggingface_hub import snapshot_download

        part = DIR.with_name("dexterhand.part")  # a whole folder or none; not the 20 fps files they interpolate
        snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=["*-fps_60.npz"], local_dir=part)
        shutil.rmtree(part / ".cache", ignore_errors=True)
        part.rename(DIR)
    return DIR


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Each session's action sequences (its `index_init_frame`) as `<session>_<first 60 fps frame>`.

    >>> clip_names()[:2]  # doctest: +SKIP
    ['Cuboid_00_0', 'Cuboid_00_3999']
    """
    names = []
    for path in sorted(data_dir().glob("*-fps_60.npz")):
        with np.load(path, allow_pickle=True) as data:  # its metadata is a pickled dict
            starts = data["metadata"].item()["index_init_frame"]
        names += [f"{path.name[: -len('-fps_60.npz')]}_{start}" for start in starts]
    return names


def object_mesh(kind: str, size: List[float]) -> trimesh.Trimesh:
    """A session's primitive (`object_class`, `object_size` in metres) as its viewer builds it: about local y.

    >>> object_mesh("Ring", [0.1, 0.08, 0.04]).extents.round(3).tolist()
    [0.1, 0.04, 0.1]
    >>> object_mesh("Prism", [0.06, 0.1]).bounds.round(3).tolist()  # an edge on -z, a corner on +z
    [[-0.03, -0.05, -0.017], [0.03, 0.05, 0.035]]
    """
    if kind == "Cuboid":  # length, width, height along x, y, z
        return trimesh.creation.box(extents=size)
    if kind == "Ring":  # outer and inner diameter, height
        ring = trimesh.creation.annulus(size[1] / 2, size[0] / 2, size[2], sections=64)
        return ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    # Cylinder, Plate (diameter, height) and Prism (side, height): profile points (r cos t, y, r sin t)
    sides, radius, offset = (3, size[0] / np.sqrt(3), 7 * np.pi / 6) if kind == "Prism" else (64, size[0] / 2, 0.0)
    t = 2 * np.pi * np.arange(sides) / sides + offset
    circle = np.stack([radius * np.cos(t), np.zeros(sides), radius * np.sin(t)], axis=1)
    half = np.array([0, size[1] / 2, 0])
    return trimesh.convex.convex_hull(np.concatenate([circle + half, circle - half]))


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """Left only, flat hand mean: the hand posed unturned, then `R v + t`; 60 fps (every 2nd)."""
    if side == "right":
        raise ValueError(f"dexterhand {clip}: no frame tracks the {side} hand")
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    session, start = clip.rsplit("_", 1)
    with np.load(data_dir() / f"{session}-fps_60.npz", allow_pickle=True) as data:  # pickled metadata
        meta = data["metadata"].item()
        end = min([s for s in meta["index_init_frame"] if s > int(start)] + [len(data["hand_poses"])])
        frames = {k: data[k][int(start) : end : 2] for k in data.files if k != "metadata"}
    pose = np.concatenate([np.zeros((len(frames["hand_poses"]), 1, 3)), frames["hand_poses"].reshape(-1, 15, 3)], 1)
    R_world_model = axis_angle_to_matrix(frames["hand_orientations_axis_angle"])  # about the world's origin
    t_world_model, transl = frames["hand_translations"], np.zeros((len(pose), 3))
    betas, valid = frames["hand_shapes"], np.ones(len(pose), bool)
    if objects:  # q_xyzw, t; `invalid_point_value` where unseen
        t_world_object = frames["object_translations"]
        R_world_object = quaternion_to_matrix(frames["object_orientations_quat_xyzw"][:, [3, 0, 1, 2]])
        T_world_object = rot_tl_to_tf_mat(R_world_object, t_world_object)
        T_world_object[(t_world_object == meta["invalid_point_value"]).all(1)] = np.nan
        tracks.append((object_mesh(meta["object_class"], meta["object_size"]), T_world_object))
    return mano_hand("dexterhand", clip, side, device, pose, betas, transl, valid, tracks, None, R_world_model,
                     t_world_model)  # fmt: skip


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "dexterhand", clip, device, objects, side)
