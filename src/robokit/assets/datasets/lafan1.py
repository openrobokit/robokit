"""LAFAN1 human motion (CC BY-NC-ND 4.0), from Ubisoft; `openrobokit/retargeting` holds its zip as is."""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from robokit.assets import ROBOKIT_HOME, fetch
from robokit.assets.datasets import FPS, unzip
from robokit.assets.retargeting import source


DIR = ROBOKIT_HOME / "datasets" / "lafan1"
G1_REPO, G1_REVISION = "lvhaidong/LAFAN1_Retargeting_Dataset", "ce1572906efe6157840e8474d5a0d7aa87481e74"


def bvh_dir() -> Path:
    """Unzip LAFAN1's 77 BVH clips once next to its zip (`openrobokit/retargeting`) and return their folder.

    >>> len(list(bvh_dir().glob("*.bvh")))  # doctest: +SKIP
    77
    """
    folder = source("lafan1", ["lafan1.zip"])
    return unzip(folder / "lafan1.zip", folder / "bvh", ".bvh")


def g1_dir(meshes: Sequence[str] = ()) -> Path:
    """Fetch the 40 clips retargeted to the Unitree G1 (`g1/*.csv`, 30 fps) and the named `meshes` once; their root.

    >>> len(list((g1_dir() / "g1").glob("*.csv")))  # doctest: +SKIP
    40
    """
    patterns = ["g1/*.csv", *(f"robot_description/g1/meshes/{name}" for name in meshes)]
    return fetch(patterns, revision=G1_REVISION, repo_id=G1_REPO, home=DIR.with_name("lafan1_g1"))


if __name__ == "__main__":
    print(bvh_dir())


def clip_names() -> List[str]:
    """Its 77 BVH clips.

    >>> clip_names()[:1]  # doctest: +SKIP
    ['aiming1_subject1']
    """
    return sorted(path.stem for path in bvh_dir().glob("*.bvh"))


def load_clip(clip: str, names: Sequence[str]) -> Tuple[np.ndarray, Optional[float]]:
    """One clip's `(T, J, 7)` Z-up world transforms of `names` at 30 fps, and its human's height (None: assumed).

    >>> T_world_human, height = load_clip("aiming1_subject1", retargeter.human_joint_names)  # doctest: +SKIP
    """
    from robokit.helpers.humanoid_retargeting.loaders import load_bvh_motion

    return load_bvh_motion(bvh_dir() / f"{clip}.bvh", names, FPS)[0], None
