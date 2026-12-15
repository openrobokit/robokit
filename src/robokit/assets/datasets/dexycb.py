"""DexYCB hand-object dataset assets."""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import msgspec
import numpy as np
import trimesh

from robokit.assets import fetch
from robokit.assets.datasets import Hand, Side, hand_clip, no_articulation, no_segments, no_table
from robokit.assets.retargeting import source
from robokit.xform.numpy import quaternion_to_matrix, rot_tl_to_tf_mat, tf_mat_to_pose7


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole
_DIR = fetch(["datasets/dexycb/**"])
DIR: Path = _DIR / "datasets/dexycb"


def release_dir(prefixes: Sequence[str] = ("",)) -> Path:
    """Fetch the raw release's files under `prefixes` once (sequences' `meta.yml` and `pose.npz`, models, calibration).

    Args:
        prefixes: Paths in the release to fetch (folders end in `/`), all of it by default.

    Example:
        >>> (release_dir(["calibration/"]) / "calibration").is_dir()  # doctest: +SKIP
        True
    """
    return source("dexycb", prefixes)


_captures: Dict[str, Any] = {}  # each side's capture index (`DexYCBVideoDataset`), loaded once


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its captures of `side`'s hand (each capture is one hand's), every one with objects.

    >>> clip_names()[0]  # doctest: +SKIP
    '20200709-subject-01/20200709_141754'
    """
    from robokit.helpers.hand_retargeting.dexycb_utils import DexYCBVideoDataset

    side = "right" if side == "both" else side
    if side not in _captures:
        _captures[side] = DexYCBVideoDataset(DIR, is_right=side == "right")
    return [str(capture["id"]) for capture in _captures[side]._captures]


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """A capture's hand (a subject's left-hand ones use the left MANO model, same betas) and objects."""
    from robokit.assets.body_models import mano
    from robokit.helpers.hand_retargeting.dexycb_utils import DexYCBVideoDataset, load_dexycb_keypoints

    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []  # each object's mesh and `T_world_object` (4x4) per frame
    if side not in _captures:
        _captures[side] = DexYCBVideoDataset(DIR, is_right=side == "right")
    captures = _captures[side]
    ids = [str(c["id"]) for c in captures._captures]
    if clip not in ids:
        raise ValueError(f"dexycb {clip}: no frame tracks the {side} hand")
    index = ids.index(clip)
    capture = load_dexycb_keypoints(DIR, mano.DIR, index, side == "right", device, captures)
    meta = captures._captures[index]
    T_world_camera = np.linalg.inv(captures[index]["extrinsics"])
    y = captures._poses[meta["pose_keys"]["pose_y"]][capture["frame_indices"]]  # q_xyzw, t per object
    names = msgspec.json.decode((DIR / "index.json").read_bytes())["ycb_classes"]
    for i, ycb in enumerate(meta["ycb_ids"] if objects else []):
        T_camera_object = rot_tl_to_tf_mat(quaternion_to_matrix(y[:, i, [3, 0, 1, 2]]), y[:, i, 4:])
        mesh = trimesh.load_mesh(DIR / "models" / names[str(ycb)] / "textured_simple.obj")
        tracks.append((mesh, T_world_camera @ T_camera_object))
    whole = np.ones(len(capture["keypoints"]), bool)
    return capture["keypoints"], capture["wrist_quat_wxyz"], whole, [(m, tf_mat_to_pose7(T)) for m, T in tracks]


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "dexycb", clip, device, objects, side)
