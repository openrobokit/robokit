"""OakInk v1's OakInk-Image: 792 videos of hands with 100 objects (CC BY-NC-SA 3.0), from our source repo."""

import os
import pickle
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, no_articulation, no_segments, no_table
from robokit.assets.retargeting import source
from robokit.xform.numpy import quaternion_to_axis_angle


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole


def anno_dir() -> Path:
    """`OAKINK_DIR` as is, else camera 0's hand annotations (`anno/general_info/*__0.pkl` of its 3.7 GB zip), once.

    >>> len(list((anno_dir() / "general_info").iterdir()))  # doctest: +SKIP
    78601
    """
    return Path(os.environ["OAKINK_DIR"]) if os.environ.get("OAKINK_DIR") else source("oakink", ["general_info/"])


def mesh_path(obj: str) -> Path:
    """One object's mesh in metres, from OakInk-Image's `obj.zip` (8 MB, fetched and unzipped once).

    >>> mesh_path("A01001").name  # doctest: +SKIP
    'A01001.obj'
    """
    root = source("oakink", ["image/obj.zip"])
    folder = root / "obj"
    if not folder.is_dir():
        with zipfile.ZipFile(root / "image/obj.zip") as zipped:
            zipped.extractall(root / "obj.part")  # its meshes are under `obj/`; a whole folder or none
        (root / "obj.part" / "obj").rename(folder)
        shutil.rmtree(root / "obj.part")
    return next(folder.glob(f"{obj}.*"))


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its sequences, `<sequence>__<time>__<subject>` without the time and subject (subject 1 receives a handover).

    >>> clip_names()[0]  # doctest: +SKIP
    'A01001_0001_0000'
    """
    return sorted({p.name.rsplit("__", 2)[0] for p in (anno_dir() / "general_info").iterdir()})


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """manotorch, as OakInk2: quaternions, flat hand mean, the wrist at `hand_tsl`; 30 fps; right hands only."""
    if side == "left":
        raise ValueError(f"oakink {clip}: the left hand is not read yet")
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    files = {int(f.name.rsplit("__", 2)[1]): f for f in (anno_dir() / "general_info").glob(f"{clip}__*__0.pkl")}
    infos = [pickle.loads(files[i].read_bytes()) if i in files else None for i in range(min(files), max(files) + 1)]
    hands = [info["hand_anno"] if info else None for info in infos]
    valid = np.array([h is not None for h in hands])  # its torch tensors need torch to unpickle
    quaternions = np.stack(
        [h["hand_pose"].numpy().reshape(16, 4) if h else np.eye(4)[np.zeros(16, int)] for h in hands]
    )
    pose = quaternion_to_axis_angle(quaternions)
    transl = np.stack([h["hand_tsl"].numpy() if h else np.zeros(3) for h in hands])
    betas = next(h for h in hands if h)["hand_shape"].numpy()
    if objects:  # `obj_anno`: `T_world_object` of the sequence's one object, about its mesh's bounding-box center
        mesh = trimesh.load_mesh(mesh_path(clip.split("_", 1)[0]), process=False)
        mesh.apply_translation(-mesh.bounds.mean(0))  # as oikit's `load_object`
        T_world_object = np.stack([info["obj_anno"].numpy() if info else np.full((4, 4), np.nan) for info in infos])
        tracks.append((mesh, T_world_object))
    return mano_hand("oakink", clip, side, device, pose, betas, transl, valid, tracks, center=True)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "oakink", clip, device, objects, side)
