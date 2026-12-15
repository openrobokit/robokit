"""ParaHome motions and object meshes (CC BY-NC-SA 4.0): robokit's copies, or its release's `seq.zip` and `scan.zip`."""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Literal, Tuple, cast

import numpy as np
import trimesh

from robokit.assets import fetch
from robokit.assets.datasets import Hand, Side, hand_clip, no_articulation, no_segments, no_table
from robokit.assets.retargeting import source, source_index
from robokit.xform.numpy import matrix_to_quaternion, tf_mat_to_pose7


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole


def data_root() -> Path:
    """Return the directory containing `seq` and `smplx_seq`."""
    return fetch(["datasets/parahome/seq/**", "datasets/parahome/smplx_seq/**"]) / "datasets/parahome"


def mesh_dir() -> Path:
    """Return the directory containing baked part meshes."""
    return fetch(["datasets/parahome/objects/**"]) / "datasets/parahome/objects"


def seq_dir() -> Path:
    """`PARAHOME_DIR` as is, else 207 sequences' joint positions and object transforms (of `seq.zip`, 2.2 GB), once.

    >>> len(list(seq_dir().glob("s*/object_transformations.pkl")))  # doctest: +SKIP
    207
    """
    if os.environ.get("PARAHOME_DIR"):
        return Path(os.environ["PARAHOME_DIR"])
    ends = ("/joint_positions.pkl", "/object_transformations.pkl")
    return (
        source("parahome", [n for n in source_index("parahome") if n.startswith("seq/") and n.endswith(ends)]) / "seq"
    )


def scan_dir() -> Path:
    """`PARAHOME_DIR`'s sibling `scan`, else its 22 objects' part meshes in metres (`scan.zip`, 135 MB), once.

    >>> sorted(p.name for p in (scan_dir() / "drawer" / "simplified").iterdir())  # doctest: +SKIP
    ['base.obj', 'part1.obj', 'part2.obj']
    """
    if os.environ.get("PARAHOME_DIR"):
        return Path(os.environ["PARAHOME_DIR"]).parent / "scan"
    return source("parahome", ["scan/"]) / "scan"


KEYPOINTS = (0, 1, 22, 23, 24, 18, 19, 20, 21, 14, 15, 16, 17, 10, 11, 12, 13, 6, 7, 8, 9)
"""Each hand's 25 joints in MANO-21's order."""


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its 207 sequences (`s1`, ...), each with both hands and objects.

    >>> clip_names()[0]  # doctest: +SKIP
    's1'
    """
    return sorted((p.name for p in seq_dir().iterdir()), key=lambda name: int(name[1:]))


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """Mocap joints, no MANO: the wrist's frame turns MANO's flat palm (wrist, 4 MCPs) onto them."""
    from robokit.assets.body_models import mano
    from robokit.geom.nearest_points import nearest_point_distances
    from robokit.smplx import load_mano

    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    joints = pickle.loads((seq_dir() / clip / "joint_positions.pkl").read_bytes())  # 23 body, then 2 hands
    first = 23 if side == "left" else 48  # the left hand's 25 joints, then the right's
    keypoints = joints[:, first : first + 25][:, list(KEYPOINTS)].astype(np.float32)
    rest = load_mano(mano.DIR / f"MANO_{side.upper()}.npz", side=cast(Literal["left", "right"], side))
    rest_joints = rest.J_regressor @ rest.v_template  # MANO's 16 joints, flat: wrist, index, middle, pinky, ring, thumb
    a = rest_joints[[1, 4, 10, 7]] - rest_joints[0]  # index, middle, ring, pinky MCPs
    b = keypoints[:, [5, 9, 13, 17]] - keypoints[:, :1]
    U, _, Vt = np.linalg.svd(np.einsum("pi,tpj->tij", a, b))  # Kabsch: R = V diag(1, 1, det) Uᵀ
    flip = np.sign(np.linalg.det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))
    D = np.broadcast_to(np.eye(3), (len(keypoints), 3, 3)).copy()
    D[:, 2, 2] = flip
    R_world_wrist = np.swapaxes(Vt, -1, -2) @ D @ np.swapaxes(U, -1, -2)
    q_wxyz_world_wrist = matrix_to_quaternion(R_world_wrist).astype(np.float32)
    if objects:  # the handled parts (`<object>_<part>`, `scan` meshes): moving, a fingertip once within 3 cm
        frames = pickle.loads((seq_dir() / clip / "object_transformations.pkl").read_bytes())
        for name in sorted({name for parts in frames.values() for name in parts}):
            T_world_part = np.full((len(keypoints), 4, 4), np.nan)
            for f, parts in frames.items():
                T_world_part[f] = parts.get(name, np.nan)
            ok = np.isfinite(T_world_part[:, 0, 0])
            if not ok.any() or np.ptp(T_world_part[ok, :3], axis=0).max() < 0.01:  # still: the room's furniture
                continue
            obj, part = name.rsplit("_", 1)
            mesh = trimesh.load_mesh(scan_dir() / obj / "simplified" / f"{part}.obj")
            tips = keypoints[ok][:, [4, 8, 12, 16, 20]] - T_world_part[ok, None, :3, 3]
            tips = np.einsum("tji,tpj->tpi", T_world_part[ok, :3, :3], tips)
            if (nearest_point_distances(tips, np.asarray(mesh.vertices, np.float32), device) < 0.03).any():
                tracks.append((mesh, T_world_part))
    whole = np.ones(len(keypoints), bool)
    return keypoints, q_wxyz_world_wrist, whole, [(m, tf_mat_to_pose7(T)) for m, T in tracks]


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "parahome", clip, device, objects, side)
