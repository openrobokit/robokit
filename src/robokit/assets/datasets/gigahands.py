"""GigaHands bimanual activities (CC BY-NC 4.0): canonical clips, and the release's hands and objects."""

import json
import shutil
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

import msgspec
import numpy as np
import trimesh

from robokit.assets import fetch
from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, mano_spec, no_articulation, no_segments, no_table
from robokit.assets.retargeting import source, source_index
from robokit.xform.numpy import (
    axis_angle_to_matrix,
    quaternion_invert,
    quaternion_slerp,
    quaternion_to_matrix,
    rot_tl_to_tf_mat,
)


UP = (0.0, 1.0, 0.0)  # its world's up: its 49 cameras' image-up (`optim_params.txt`), its objects' resting side
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole
# where an object's folder holds several meshes, the one its scene's table (`object_meta/scene_wise_round1`) names
TRACKED = {
    "keyboard_scan": "keyboard.obj",
    "ukelele_scan": "ukelele-simplified.obj",
    "veggie_bag_gen": "veggie_packet.obj",
}
NO_HANDS = {"p015-monopoly/037", *(f"p031-sewing/{i:03d}" for i in range(10, 16))}  # annotated, not in `hand_poses`


def data_root() -> Path:
    """Fetch the GigaHands hand-object clips and return their directory.

    >>> data_root().name  # doctest: +SKIP
    'gigahands'
    """
    return fetch(["datasets/gigahands/**"]) / "datasets/gigahands"


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """The annotated clips with hand poses, `<session>/<sequence>` (12,744; `objects`: the 3,223 with `object_files`).

    >>> clip_names()[0]  # doctest: +SKIP
    'p001-folder/000'
    """
    path = source("gigahands", ["annotations_v2.jsonl"]) / "annotations_v2.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    names = {f"{row['scene']}/{row['sequence']}" for row in rows} - NO_HANDS
    if objects:  # `object_poses/<scene>/<object>/<session>_<seq:04d>/...`, as `object_files` reads them
        takes = {path.split("/")[3] for path in source_index("gigahands") if path.startswith("object_poses/")}
        names &= {f"{take.rsplit('_', 1)[0]}/{int(take.rsplit('_', 1)[1]):03d}" for take in takes}
    return sorted(names)


def session_dir(session: str) -> Path:
    """One session's `hand_poses` archive (MANO `params/<sequence>.json` and keypoints), fetched and unpacked once.

    >>> (session_dir("p039-noodle-1") / "params").is_dir()  # doctest: +SKIP
    True
    """
    folder = source("gigahands", []) / "hand_poses" / session  # unpacked, its archive deleted
    if not folder.is_dir():
        path = f"hand_poses/{session}.tar.gz"
        archive = source("gigahands", [path]) / path
        part = folder.with_name(f"{session}.part")  # a whole folder or none
        with tarfile.open(archive) as tar:
            tar.extractall(part, filter="data")  # its one top folder is `<session>/`
        (part / session).rename(folder)
        shutil.rmtree(part)
        archive.unlink()
    return folder


def video_path(clip: str) -> Path:
    """One clip's RGB video from one rig camera (20 clips have one), its frame list `.txt` beside it, fetched once.

    >>> video_path("p003-instrument/000").name  # doctest: +SKIP
    'brics-odroid-006_cam0.mp4'
    """
    folder = source("gigahands", [f"videos/{clip}/"]) / "videos" / clip
    return next(iter(sorted(folder.glob("*.mp4"))))


def object_files(clip: str) -> List[Tuple[Path, Path]]:
    """One clip's validated objects (3,240 clips, 3,225 of `clip_names`): each mesh in metres and keyframe poses, once.

    >>> [p.name for p in object_files("p003-instrument/000")[0]]  # doctest: +SKIP
    ['flute.obj', 'optimized_pose.json']
    """
    files = list(source_index("gigahands"))
    meshes = {}  # `<scene>/<object>` (`-` as `_`, as the pose folders spell it) -> its mesh
    for path in files:
        if path.startswith("object_meta/") and path.endswith(".obj"):
            folder, name = path[len("object_meta/") :].rsplit("/", 1)
            if TRACKED.get(folder.split("/")[-1], name) == name:
                meshes[folder.replace("-", "_").lower()] = path
    index: Dict[str, List[List[str]]] = {}
    for path in files:
        if path.startswith("object_poses/"):  # `object_poses/<scene>/<object>/<session>_<seq:04d>/pose/...`
            _, scene, name, take = path.split("/")[:4]
            session, sequence = take.rsplit("_", 1)
            mesh = meshes[f"{scene}/{name}".replace("-", "_").lower()]
            index.setdefault(f"{session}/{int(sequence):03d}", []).append([mesh, path])
    pairs = index.get(clip, [])
    folder = source("gigahands", [path for pair in pairs for path in pair])
    return [(folder / mesh, folder / poses) for mesh, poses in pairs]


class _Hand(msgspec.Struct):  # the fields `load_clip` reads of each release's JSON: msgspec skips the rest
    poses: List[List[float]]
    shapes: List[List[float]]
    Rh: List[List[float]]
    Th: List[List[float]]


class _Params(msgspec.Struct):
    right: _Hand


class _LeftParams(msgspec.Struct):  # apart: a clip's left hand may hold NaN where its right is whole
    left: _Hand


class _Keyframe(msgspec.Struct):
    mesh_translation: List[List[float]]
    mesh_rotation: List[float]


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """EasyMocap: the model about its own origin, rotated by `Rh`, moved by `Th`."""
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    spec = mano_spec(side, device)
    hands_mean = np.asarray(spec.spec.metadata["hands_mean"], np.float32).reshape(15, 3)
    session, sequence = clip.split("/")
    raw = (session_dir(session) / "params" / f"{sequence}.json").read_bytes()
    raw = raw.replace(b"NaN", b"null")  # `p017-fastfood/049`'s left hand: not JSON, and not read
    try:
        params = getattr(msgspec.json.decode(raw, type=_Params if side == "right" else _LeftParams), side)
    except msgspec.ValidationError as error:  # that clip's left hand
        raise ValueError(f"gigahands {clip}: no frame tracks the {side} hand") from error
    pose = np.asarray(params.poses, np.float32).reshape(-1, 16, 3)
    pose[:, 1:] += hands_mean  # EasyMocap's `use_flat_mean=False`
    R_world_model = axis_angle_to_matrix(np.asarray(params.Rh, np.float32))
    t_world_model = np.asarray(params.Th, np.float32)
    transl, betas, valid = np.zeros((len(pose), 3)), np.asarray(params.shapes[0]), np.ones(len(pose), bool)
    if objects:  # keyframes at video frames, interpolated onto the hand rows' frames: both hands' tracked union
        chosen = session_dir(session) / "keypoints_3d" / sequence
        sides = [(chosen / f"chosen_frames_{side}.json").read_bytes() for side in ("left", "right")]
        union = [set(msgspec.json.decode(side, type=List[int])) for side in sides]
        video_frames = np.array(sorted(union[0] | union[1]))
        for mesh, path in object_files(clip):
            keyframes = msgspec.json.decode(path.read_bytes(), type=Dict[str, _Keyframe])
            keys = sorted(keyframes, key=int)
            at = np.array([int(key) for key in keys])
            t = np.array([keyframes[key].mesh_translation for key in keys]).reshape(-1, 3)
            # PyTorch3D's row vectors, `v @ R`: the rotation is its quaternion's inverse
            q = quaternion_invert(np.array([keyframes[key].mesh_rotation for key in keys]))
            i = np.clip(np.searchsorted(at, video_frames, side="right") - 1, 0, max(len(at) - 2, 0))
            j = np.minimum(i + 1, len(at) - 1)
            s = np.clip((video_frames - at[i]) / np.maximum(at[j] - at[i], 1), 0, 1)
            R_world_object = quaternion_to_matrix(quaternion_slerp(q[i], q[j], s))
            T_world_object = rot_tl_to_tf_mat(R_world_object, t[i] + s[:, None] * (t[j] - t[i]))
            T_world_object[(video_frames < at[0]) | (video_frames > at[-1])] = np.nan  # outside its keyframes
            tracks.append((trimesh.load_mesh(mesh), T_world_object))
    return mano_hand("gigahands", clip, side, device, pose, betas, transl, valid, tracks, spec, R_world_model,
                     t_world_model)  # fmt: skip


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "gigahands", clip, device, objects, side)
