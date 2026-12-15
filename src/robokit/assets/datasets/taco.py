"""TACO bimanual tool use (CC BY 4.0): its hand and object poses and meshes, from `openrobokit/retargeting`."""

import io
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, no_articulation, no_segments, no_table
from robokit.assets.retargeting import source, source_index


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """The release's 2,317 motions as `<triplet>/<sequence>`, from the source's file list.

    >>> clip_names()[0]  # doctest: +SKIP
    '(brush, brush, bowl)/20231005_001'
    """
    ends = "/right_hand.pkl"
    return sorted(n[len("Hand_Poses/") : -len(ends)] for n in source_index("taco") if n.endswith(ends))


def clip_dir(clip: str) -> Path:
    """One motion's MANO files (`{left,right}_hand.pkl` and `_shape.pkl`, ~20 MB), read by range once.

    >>> sorted(p.name for p in clip_dir(clip_names()[0]).iterdir())  # doctest: +SKIP
    ['left_hand.pkl', 'left_hand_shape.pkl', 'right_hand.pkl', 'right_hand_shape.pkl']
    """
    return source("taco", [f"Hand_Poses/{clip}/"]) / "Hand_Poses" / clip


def object_files(clip: str) -> List[Tuple[Path, Path]]:
    """One motion's target and tool: each one's mesh in metres and world poses per frame, (T, 4, 4), read by range once.

    >>> [p.name for p in object_files(clip_names()[0])[0]]  # doctest: +SKIP
    ['024.ply', 'target_024.npy']
    """
    folder = source("taco", [f"Object_Poses/{clip}/"]) / "Object_Poses" / clip
    files = []
    for poses in sorted(folder.glob("*.npy")):  # `target_<id>.npy`, `tool_<id>.npy`
        mesh = folder.parents[2] / "Object_Models" / f"{poses.stem.split('_')[1]}.ply"
        if not mesh.exists():  # shared by motions: its `<id>_cm.obj`, scaled to metres
            obj = f"object_models_released/{mesh.stem}_cm.obj"
            cm = trimesh.load_mesh(io.BytesIO((source("taco", [obj]) / obj).read_bytes()), file_type="obj")
            mesh.parent.mkdir(parents=True, exist_ok=True)
            trimesh.Trimesh(cm.vertices * 0.01, cm.faces).export(mesh.with_suffix(".part"), file_type="ply")
            mesh.with_suffix(".part").rename(mesh)
        files.append((mesh, poses))
    return files


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """manopth: 48 absolute axis-angles (flat hand mean), the wrist at `hand_trans`."""
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    folder = clip_dir(clip)
    frames = pickle.loads((folder / f"{side}_hand.pkl").read_bytes())  # its tensors need torch to unpickle
    pose = np.stack([frames[k]["hand_pose"].numpy() for k in sorted(frames)]).reshape(-1, 16, 3)
    transl = np.stack([frames[k]["hand_trans"].numpy() for k in sorted(frames)])
    betas = pickle.loads((folder / f"{side}_hand_shape.pkl").read_bytes())["hand_shape"].numpy()
    valid = np.ones(len(pose), bool)
    for mesh, path in object_files(clip) if objects else []:  # world poses at the hand's frames
        tracks.append((trimesh.load_mesh(mesh), np.load(path)))
    return mano_hand("taco", clip, side, device, pose, betas, transl, valid, tracks, center=True)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "taco", clip, device, objects, side)
