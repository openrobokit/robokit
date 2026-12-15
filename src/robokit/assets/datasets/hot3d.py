"""HOT3D-Clips: 150-frame Aria clips of two hands and 33 objects (hand poses CC BY-NC-SA 4.0), from our source repo."""

import dataclasses
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import msgspec
import numpy as np
import trimesh

from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, mano_spec, no_articulation, no_segments, no_table
from robokit.assets.retargeting import source, source_index
from robokit.smplx import BodyModelSpecTensors
from robokit.xform.numpy import quaternion_to_matrix, rot_tl_to_tf_mat


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """The 1,516 `train_aria` clips (`clip-002038`, ...), from the source's file list.

    >>> clip_names()[0]  # doctest: +SKIP
    'clip-001849'
    """
    return sorted({name.split("/")[1] for name in source_index("hot3d") if name.startswith("train_aria/")})


def clip_dir(clip: str) -> Path:
    """One clip's annotation JSONs (hands, objects, cameras; its images dropped), read by range once.

    >>> sorted(p.name for p in clip_dir("clip-002038").iterdir())[:2]  # doctest: +SKIP
    ['000000.cameras.json', '000000.hand_crops.json']
    """
    return source("hot3d", [f"train_aria/{clip}/"]) / "train_aria" / clip


def object_path(bop_id: int) -> Path:
    """One object's simplified mesh (`object_models_eval/obj_<id>.glb`, metres, ~100 KB), read once.

    >>> object_path(1).name  # doctest: +SKIP
    'obj_000001.glb'
    """
    path = f"object_models_eval/obj_{bop_id:06d}.glb"
    return source("hot3d", [path]) / path


class _Shapes(msgspec.Struct):
    mano: List[float]


class _Pose(msgspec.Struct):
    thetas: List[float]
    wrist_xform: List[float]


class _Hand(msgspec.Struct):
    mano_pose: Optional[_Pose] = None


class _Hands(msgspec.Struct):
    right: Optional[_Hand] = None
    left: Optional[_Hand] = None


class _Transform(msgspec.Struct):
    quaternion_wxyz: List[float]
    translation_xyz: List[float]


class _Object(msgspec.Struct):
    T_world_from_object: _Transform


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """The smplx layer with 15 PCA coefficients; frames without the hand are untracked."""
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    spec = mano_spec(side, device)
    hands_mean = np.asarray(spec.spec.metadata["hands_mean"], np.float32).reshape(15, 3)
    folder = clip_dir(clip)
    shapes = msgspec.json.decode((folder / "__hand_shapes.json__").read_bytes(), type=_Shapes)
    betas = np.asarray(shapes.mano, np.float32)
    if side == "left":  # its toolkit mirrors the left model's shape directions in x (smplx issue 48)
        shapedirs = spec.spec.shapedirs * np.array([-1, 1, 1], np.float32)[:, None]
        spec = BodyModelSpecTensors(dataclasses.replace(spec.spec, shapedirs=shapedirs), device=device)
    decoder = msgspec.json.Decoder(_Hands)
    found = [getattr(decoder.decode(p.read_bytes()), side) for p in sorted(folder.glob("*.hands.json"))]
    hands = [hand.mano_pose if hand else None for hand in found]
    valid = np.array([h is not None for h in hands])
    decoder = msgspec.json.Decoder(Dict[str, List[_Object]])
    frames = [decoder.decode(p.read_bytes()) for p in sorted(folder.glob("*.objects.json"))] if objects else []
    for bop_id in sorted({i for frame in frames for i in frame}, key=int):  # `T_world_from_object`, in metres
        T_world_object = np.full((len(frames), 4, 4), np.nan)
        for f, frame in enumerate(frames):
            if bop_id in frame:
                pose = frame[bop_id][0].T_world_from_object
                R = quaternion_to_matrix(np.asarray(pose.quaternion_wxyz))
                T_world_object[f] = rot_tl_to_tf_mat(R, np.asarray(pose.translation_xyz))
        tracks.append((trimesh.load_mesh(object_path(int(bop_id))), T_world_object))
    thetas = np.array([h.thetas if h else np.zeros(15) for h in hands])
    xform = np.array([h.wrist_xform if h else np.zeros(6) for h in hands])
    components = np.asarray(spec.spec.metadata["hands_components"], np.float32)[:15]
    fingers = (thetas @ components).reshape(-1, 15, 3) + hands_mean
    pose, transl = np.concatenate([xform[:, None, :3], fingers], axis=1), xform[:, 3:]
    return mano_hand("hot3d", clip, side, device, pose, betas, transl, valid, tracks, spec)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "hot3d", clip, device, objects, side)
