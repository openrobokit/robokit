"""HRDexDB human hand fits and object tracks (CC BY-NC 4.0): its calibrated human episodes, from our source repo."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import msgspec
import numpy as np
import trimesh

from robokit.assets.datasets import Hand, Side, hand_clip, no_articulation, no_segments, no_table
from robokit.assets.retargeting import source, source_index
from robokit.xform.numpy import matrix_to_quaternion, tf_mat_to_pose7


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """List captured human episodes with a calibration (335 of 441) as `<object>/<episode>`, from the file list.

    >>> clip_names()[0]  # doctest: +SKIP
    'apple/0'
    """
    index, folder = source_index("hrdexdb"), "object_6d_pose_v1/human/"
    clips = ("/".join(n[len(folder) : -len(".npz")].rsplit("_", 1)) for n in index if n.startswith(folder))
    return sorted(clip for clip in clips if f"human/{clip}/C2R.npy" in index)


def clip_files(clip: str, objects: bool) -> Tuple[List[Path], Path, Optional[Tuple[Path, Path]]]:
    """Fetch one episode's fitted hand frames, calibration and optional paired object mesh and track.

    >>> frames, calibration, object_files = clip_files("apple/0", objects=False)  # doctest: +SKIP
    >>> frames[0].name, calibration.name, object_files  # doctest: +SKIP
    ('00000.json', 'C2R.npy', None)
    """
    index, root = source_index("hrdexdb"), f"human/{clip}"
    names = sorted(n for n in index if n.startswith(f"{root}/hand/mano_params/") and n.endswith(".json"))
    if not names:
        raise ValueError(f"HRDexDB {clip}: no fitted hand frames")
    name, episode = clip.split("/", 1)
    track, mesh = f"object_6d_pose_v2/human/{name}_{episode}.npz", f"assets/mesh_v2/{name}/{name}.obj"
    if track not in index:
        track, mesh = f"object_6d_pose_v1/human/{name}_{episode}.npz", f"assets/mesh/{name}/{name}.obj"
    folder = source("hrdexdb", [f"{root}/", *([track, mesh] if objects else [])])
    return [folder / n for n in names], folder / root / "C2R.npy", (folder / mesh, folder / track) if objects else None


class _Frame(msgspec.Struct):  # the fields `load_clip` reads of a fitted frame's JSON: msgspec skips the rest
    joints: List[List[float]]
    global_orient: List[List[List[List[float]]]]


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """Fitted MANO-21 joints and wrist matrix in the capture frame at 30 fps; no left hand."""
    if side == "left":
        raise ValueError(f"hrdexdb {clip}: the left hand is not read yet")
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    files, calibration, object_files = clip_files(clip, objects)
    frame_ids = np.array([int(path.stem) for path in files])
    seen = frame_ids - frame_ids[0]  # the timeline is every frame id: one with no file is untracked
    decoder = msgspec.json.Decoder(_Frame)
    frames = [decoder.decode(path.read_bytes()) for path in files]
    keypoints = np.full((seen[-1] + 1, 21, 3), np.nan, np.float32)
    R_capture_wrist = np.full((len(keypoints), 3, 3), np.nan, np.float32)
    keypoints[seen] = np.asarray([frame.joints for frame in frames], np.float32)
    R_capture_wrist[seen] = np.asarray([frame.global_orient for frame in frames], np.float32).reshape(-1, 3, 3)
    valid = np.asarray(np.isfinite(keypoints).all(axis=(1, 2)) & np.isfinite(R_capture_wrist).all(axis=(1, 2)))
    if not valid.any():
        raise ValueError(f"hrdexdb {clip}: no frame tracks the {side} hand")
    T_world_capture = np.linalg.inv(np.load(calibration)).astype(np.float32)  # the official viewer's base frame
    R_world_capture, t_world_capture = T_world_capture[:3, :3], T_world_capture[:3, 3]
    keypoints = keypoints @ R_world_capture.T + t_world_capture
    q_wxyz_world_wrist = matrix_to_quaternion(R_world_capture @ R_capture_wrist)
    if object_files is not None:
        mesh, motion = object_files
        missing = np.full((4, 4), np.nan, dtype=np.float32)
        with np.load(motion) as data:
            T_capture_object = np.stack([data.get(f"frame_{frame_ids[0] + i}", missing) for i in range(len(valid))])
        tracks.append((trimesh.load_mesh(mesh, process=False), T_world_capture @ T_capture_object))
    return keypoints, q_wxyz_world_wrist, valid, [(m, tf_mat_to_pose7(T).astype(np.float32)) for m, T in tracks]


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "hrdexdb", clip, device, objects, side)
