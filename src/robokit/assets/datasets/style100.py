"""100STYLE locomotion in 100 styles (CC BY 4.0, "The 100STYLE Dataset - Ian Mason"): its Zenodo zip, as released."""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from robokit.assets.datasets import FPS, unzip
from robokit.assets.retargeting import source


def release_dir() -> Path:
    """Fetch `100STYLE.zip` (1.5 GB: each style's BVH clips and `Frame_Cuts.csv`) and return its directory.

    >>> (release_dir() / "100STYLE.zip").exists()  # doctest: +SKIP
    True
    """
    return source("100style", ["100STYLE.zip"])


def bvh_dir() -> Path:
    """Unzip the release's 810 BVH clips (`<style>_<kind>.bvh`, 3.4 GB) once next to it and return their folder.

    >>> len(list(bvh_dir().glob("*.bvh")))  # doctest: +SKIP
    810
    """
    release = release_dir()
    return unzip(release / "100STYLE.zip", release / "bvh", ".bvh")


HEIGHT = 1.79  # its actor (m): its rest skeleton's head end site above its toes'


def clip_names() -> List[str]:
    """Its 810 BVH clips, `<style>_<kind>`.

    >>> clip_names()[:1]  # doctest: +SKIP
    ['Aeroplane_BR']
    """
    return sorted(path.stem for path in bvh_dir().glob("*.bvh"))


def load_clip(clip: str, names: Sequence[str]) -> Tuple[np.ndarray, Optional[float]]:
    """One clip's `(T, J, 7)` Z-up world transforms of `names` (as SMPL-X's) at 30 fps, and its actor's height.

    >>> T_world_human, height = load_clip("Aeroplane_BR", retargeter.human_joint_names)  # doctest: +SKIP
    """
    from robokit.helpers.humanoid_retargeting.loaders import STYLE100_TO_SMPLX_MAP, load_bvh_motion

    return load_bvh_motion(bvh_dir() / f"{clip}.bvh", names, FPS, STYLE100_TO_SMPLX_MAP)[0], HEIGHT
