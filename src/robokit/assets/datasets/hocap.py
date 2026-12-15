"""HO-Cap: 9 subjects' hands with 64 YCB-like objects (CC BY 4.0): its poses, calibration and models."""

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh
import yaml

from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, mano_spec, no_articulation, no_segments, no_table
from robokit.assets.retargeting import source
from robokit.xform.numpy import quaternion_to_matrix, rot_tl_to_tf_mat


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole


def data_dir() -> Path:
    """`HOCAP_DIR` as is, else each sequence's hand, object and headset poses, `meta.yaml` and the subjects' MANO betas.

    >>> sorted(p.name for p in data_dir().iterdir())[:2]  # doctest: +SKIP
    ['calibration', 'models']
    """
    return Path(os.environ["HOCAP_DIR"]) if os.environ.get("HOCAP_DIR") else source("hocap")


def object_dir() -> Path:
    """`data_dir()`: each sequence's `meta.yaml` (its `object_ids`), `models/<id>/cleaned_mesh_10000.obj` in metres.

    >>> sorted(p.name for p in (object_dir() / "models").iterdir())[0]  # doctest: +SKIP
    'G01_1'
    """
    return data_dir()


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its sequences with a right hand (`poses_m.npy`: right, then left; -1 where absent).

    >>> clip_names()[0]  # doctest: +SKIP
    'subject_1/20231025_165502'
    """
    files = sorted(data_dir().glob("subject_*/*/poses_m.npy"))
    return [str(f.parent.relative_to(data_dir())) for f in files if (np.load(f)[0] != -1).any()]


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """manopth: 45 PCA coefficients about MANO's mean hand, about the model origin, world frame."""
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    spec = mano_spec(side, device)
    hands_mean = np.asarray(spec.spec.metadata["hands_mean"], np.float32).reshape(15, 3)
    hand = np.load(data_dir() / clip / "poses_m.npy")[int(side == "left")]  # right, then left
    components = np.asarray(spec.spec.metadata["hands_components"], np.float32)[:45]
    pose = np.concatenate(
        [hand[:, None, :3], (hand[:, 3:48] @ components).reshape(-1, 15, 3) + hands_mean], axis=1
    )  # each frame: rotation, 45 coefficients, translation; -1 if absent
    transl, valid = hand[:, 48:], (hand != -1).any(-1)
    subject = data_dir() / "calibration" / "mano" / f"{clip.split('/', 1)[0]}.yaml"
    betas = yaml.safe_load(subject.read_text())["betas"]
    if objects:  # `meta.yaml` names `poses_o.npy`'s objects: q_xyzw, t per frame, every frame tracked
        folder = object_dir()
        names = yaml.safe_load((folder / clip / "meta.yaml").read_text())["object_ids"]
        for name, o in zip(names, np.load(folder / clip / "poses_o.npy")):
            T_world_object = rot_tl_to_tf_mat(quaternion_to_matrix(o[:, [3, 0, 1, 2]]), o[:, 4:])
            mesh = trimesh.load_mesh(folder / "models" / name / "cleaned_mesh_10000.obj")
            tracks.append((mesh, T_world_object))
    return mano_hand("hocap", clip, side, device, pose, betas, transl, valid, tracks, spec)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "hocap", clip, device, objects, side)
