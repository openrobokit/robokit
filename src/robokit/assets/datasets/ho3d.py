"""HO-3D v3: a hand grasping 10 YCB objects (academic use, no redistribution): its OneDrive zip's train annotations."""

import os
import pickle
import re
import struct
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from robokit.assets import ROBOKIT_HOME
from robokit.assets.datasets import (
    Hand,
    RangeFile,
    Side,
    hand_clip,
    mano_hand,
    no_articulation,
    no_segments,
    no_table,
    onedrive_item,
)
from robokit.xform.numpy import axis_angle_to_matrix, rot_tl_to_tf_mat


UP = (0.0, 1.0, 0.0)  # its camera frame's (OpenGL) up: about the world's, the camera tilted
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole
DIR = ROBOKIT_HOME / "datasets" / "ho3d"
SHARE = "https://1drv.ms/f/s!AsG9HA3ULXQRlFy5tCZXahAe3bEV?e=BevrKO"  # HO-3D's README links it
# A third party's HF copy of the same `HO3D_v3.zip` (its 333,238 members' CRCs match), tried first; not ours.
MIRROR = (
    "https://huggingface.co/datasets/jhoonjwa/ho3d_full/resolve/0683905e32971fb6470a50860986a09dcbdb952c/HO3D_v3.zip"
)
MIRROR_SIZE = 34_255_013_515


def data_dir() -> Path:
    """`HO3D_DIR` as is, else the 55 train sequences' annotation pickles (1.3 GB of its 34 GB zip, `MIRROR` first).

    >>> sorted(p.name for p in (data_dir() / "train").iterdir())[:2]  # doctest: +SKIP
    ['ABF10', 'ABF11']
    """
    if os.environ.get("HO3D_DIR"):
        return Path(os.environ["HO3D_DIR"])
    if not (DIR / "train").is_dir():
        try:
            urllib.request.urlopen(urllib.request.Request(MIRROR, method="HEAD"), timeout=60).close()
            url, size = MIRROR, MIRROR_SIZE
        except OSError:  # the mirror gone: HO-3D's own OneDrive, whose URL lasts 1 h
            item = next(c for c in onedrive_item(SHARE, "/children")["value"] if c["name"] == "HO3D_v3.zip")
            url, size = item["@content.downloadUrl"], item["size"]
        part = DIR / "train.part"  # a whole folder or none
        with zipfile.ZipFile(RangeFile(url, size)) as archive:  # its central directory only
            sequences: dict = {}  # each sequence's pickles lie together in the zip: one ranged request each
            for info in archive.infolist():
                if re.fullmatch(r"train/[^/]+/meta/\d+\.pkl", info.filename):
                    sequences.setdefault(info.filename.split("/")[1], []).append(info)

        def fetch(members: List[zipfile.ZipInfo]) -> None:
            members = sorted(members, key=lambda m: m.header_offset)
            start, end = members[0].header_offset, members[-1].header_offset + members[-1].compress_size + (1 << 16)
            ranged = f"bytes={start}-{min(end, size) - 1}"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": ranged}), timeout=600) as r:
                span = r.read()
            for m in members:  # each local header: 30 bytes, then the name and extra field, then the deflated pickle
                name_length, extra_length = struct.unpack("<HH", span[m.header_offset - start + 26 :][:4])
                offset = m.header_offset - start + 30 + name_length + extra_length
                target = part / m.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zlib.decompress(span[offset : offset + m.compress_size], -15))

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(fetch, sequences.values()))
        (part / "train").rename(DIR / "train")
        part.rmdir()
    return DIR


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its 55 train sequences, each a right hand with a YCB object.

    >>> clip_names()[0]  # doctest: +SKIP
    'ABF10'
    """
    return sorted(p.name for p in (data_dir() / "train").iterdir())


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """manopth: 48 axis-angles (flat hand mean) about the model origin, camera frame; 30 fps (unstated); right only."""
    from robokit.assets.datasets import dexycb

    if side == "left":
        raise ValueError(f"ho3d {clip}: the left hand is not read yet")
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    files = sorted((data_dir() / "train" / clip / "meta").glob("*.pkl"))  # failed frames hold `None`
    frames = [pickle.loads(f.read_bytes(), encoding="latin1") for f in files]  # Python 2 pickles
    valid = np.array([f is not None and f["handPose"] is not None for f in frames])
    pose = np.stack([f["handPose"] if ok else np.zeros(48) for f, ok in zip(frames, valid)]).reshape(-1, 16, 3)
    transl = np.stack([f["handTrans"] if ok else np.zeros(3) for f, ok in zip(frames, valid)])
    if not valid.any():
        raise ValueError(f"ho3d {clip}: no frame tracks the {side} hand")
    betas = frames[int(np.argmax(valid))]["handBeta"]
    if objects:  # a YCB-Video model (DexYCB ships them), posed in the same camera frame
        no_pose = np.full((4, 4), np.nan)
        T_camera_object = [
            rot_tl_to_tf_mat(axis_angle_to_matrix(np.ravel(f["objRot"])), np.ravel(f["objTrans"]))
            if f and f["objRot"] is not None
            else no_pose
            for f in frames
        ]
        name = next(f["objName"] for f in frames if f)
        mesh = trimesh.load_mesh(dexycb.DIR / "models" / name / "textured_simple.obj")
        tracks.append((mesh, np.stack(T_camera_object)))
    return mano_hand("ho3d", clip, side, device, pose, betas, transl, valid, tracks)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "ho3d", clip, device, objects, side)
