"""H2O: two hands manipulating 8 objects, seen from the head (CC BY-NC 4.0): its pose release, from our source repo."""

import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, no_articulation, no_table
from robokit.assets.retargeting import source


UP = (0.0, -1.0, 0.0)  # about: its world's up tilts scene by scene, between -y and -z (near (0, -0.7, -0.7))
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
LABELS = "https://raw.githubusercontent.com/taeinkwon/h2odataset/main/action_labels/action_{}.txt"  # its actions
OBJECTS = ("book", "espresso", "lotion", "spray", "milk", "cocoa", "chips", "cappuccino")  # its classes 1 to 8


def data_dir() -> Path:
    """`H2O_DIR` as is, else the 4 subjects' camera, MANO and object poses and the object meshes (290 MB), once.

    >>> sorted(p.name for p in data_dir().iterdir())  # doctest: +SKIP
    ['object', 'subject1', 'subject2', 'subject3', 'subject4']
    """
    return Path(os.environ["H2O_DIR"]) if os.environ.get("H2O_DIR") else source("h2o")


def segments(clip: str, side: Side = "right") -> Dict[int, Tuple[int, int]]:
    """Its actions, from H2O's own labels (`action_labels/`, every split): 30 fps frame ranges, in order.

    >>> segments("subject1/h1/0")[0]  # doctest: +SKIP
    (0, 62)
    """
    spans = []
    for split in ("train", "val", "test"):
        path = data_dir() / "action_labels" / f"action_{split}.txt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(LABELS.format(split), path)
        header, *lines = path.read_text().splitlines()  # test's has no `action_label` column
        columns = header.split()
        for line in lines:
            row = dict(zip(columns, line.split()))
            if row["path"] == clip:
                spans.append((int(row["start_act"]), int(row["end_act"]) + 1))
    return dict(enumerate(sorted(spans)))


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its sequences, `<subject>/<scene>/<sequence>`, each with both hands and an object.

    >>> clip_names()[0]  # doctest: +SKIP
    'subject1/h1/0'
    """
    return sorted(str(p.parent.relative_to(data_dir())) for p in data_dir().glob("subject*/*/*/cam4"))


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """manopth: 48 axis-angles (flat hand mean) about the model origin, in the head camera's frame."""
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    folder = data_dir() / clip / "cam4"
    frames = sorted(p.name for p in (folder / "hand_pose_mano").glob("*.txt"))
    rows = np.stack([np.loadtxt(folder / "hand_pose_mano" / f) for f in frames])
    hand = rows[:, 62:] if side == "right" else rows[:, :62]  # left, then right: tracked, transl, pose, betas
    T_world_cam = np.stack([np.loadtxt(folder / "cam_pose" / f).reshape(4, 4) for f in frames])
    valid, pose = hand[:, 0] > 0, hand[:, 4:52].reshape(-1, 16, 3)
    if not valid.any():
        raise ValueError(f"h2o {clip}: no frame tracks the {side} hand")
    betas = hand[valid][0, 52:]
    R_world_model = T_world_cam[:, :3, :3]
    t_world_model = T_world_cam[:, :3, 3] + np.einsum("tij,tj->ti", R_world_model, hand[:, 1:4])
    transl = np.zeros((len(pose), 3))
    if objects:  # each frame: the object's class (0: none), then `T_cam_object` row-major
        rows = np.stack([np.loadtxt(folder / "obj_pose_rt" / f) for f in frames])
        rows[rows[:, 0] == 0, 1:] = np.nan
        name = OBJECTS[int(rows[:, 0].max()) - 1]
        mesh = trimesh.load_mesh(next((data_dir() / "object" / name).glob("*.obj")))
        tracks.append((mesh, T_world_cam @ rows[:, 1:].reshape(-1, 4, 4)))
    return mano_hand("h2o", clip, side, device, pose, betas, transl, valid, tracks, None, R_world_model, t_world_model)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "h2o", clip, device, objects, side)
