"""AIST++ dance motions (annotations CC BY 4.0, Google LLC): SMPL parameters from its v1.0 release."""

import pickle
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from robokit.assets.datasets import FPS, unzip
from robokit.assets.retargeting import source


def release_dir() -> Path:
    """Fetch `motions.zip` (a SMPL pickle per sequence) and `ignore_list.txt` (the broken ones); return their folder.

    >>> (release_dir() / "motions.zip").exists()  # doctest: +SKIP
    True
    """
    return source("aistpp", ["motions.zip", "ignore_list.txt"])


def motions_dir() -> Path:
    """Unzip the release's SMPL pickles (`<sequence>.pkl`, broken ones too) once next to it and return their folder.

    >>> len(list(motions_dir().glob("*.pkl")))  # doctest: +SKIP
    1408
    """
    release = release_dir()
    return unzip(release / "motions.zip", release / "motions", ".pkl")


def clip_names() -> List[str]:
    """Its SMPL sequences but the broken ones (`ignore_list.txt`).

    >>> clip_names()[:1]  # doctest: +SKIP
    ['gBR_sBM_cAll_d04_mBR0_ch01']
    """
    ignore = set((release_dir() / "ignore_list.txt").read_text().split())  # broken fits
    return sorted(path.stem for path in motions_dir().glob("*.pkl") if path.stem not in ignore)


def load_clip(clip: str, names: Sequence[str]) -> Tuple[np.ndarray, Optional[float]]:
    """One clip's `(T, J, 7)` Z-up world transforms of `names` at 30 fps (60 fps SMPL fits, Y-up and scaled), height.

    >>> T_world_human, height = load_clip(clip_names()[0], retargeter.human_joint_names)  # doctest: +SKIP
    """
    from robokit.helpers.humanoid_retargeting.loaders import get_smplx_motion, load_smplx_file

    data = pickle.loads((motions_dir() / f"{clip}.pkl").read_bytes())  # in the SMPL+H mean shape
    raw = {"poses": data["smpl_poses"], "trans": data["smpl_trans"] / data["smpl_scaling"], "mocap_frame_rate": 60}
    motion = load_smplx_file(raw, compute_vertices=False, model="smplh", y_up=True)
    return get_smplx_motion(motion, names, FPS)[0], motion.human_height
