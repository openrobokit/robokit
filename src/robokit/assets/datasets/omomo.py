"""OMOMO human-object interaction: InterMimic-processed clips and object meshes, and its release's motion files."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from robokit.assets.datasets import FPS
from robokit.assets.retargeting import source, source_index


NAMES = (
    "clothesstand",
    "floorlamp",
    "largebox",
    "largetable",
    "monitor",
    "plasticbox",
    "smallbox",
    "smalltable",
    "suitcase",
    "trashcan",
    "tripod",
    "whitechair",
    "woodchair",
)


def intermimic_names() -> List[str]:
    """InterMimic's clips' names, from `openrobokit/retargeting`'s index — no download (the full set is ~1.8 GB)."""
    return sorted(Path(name).stem for name in source_index("omomo") if "/" not in name and name.endswith(".pt"))


def clip_path(name: str) -> Path:
    """Path to one clip `.pt` (e.g. `sub3_largebox_003`); fetches just that clip."""
    return source("omomo", [f"{name}.pt"]) / f"{name}.pt"


def height_dict_path() -> Path:
    """Path to the per-subject height table the clips are scaled against."""
    return source("omomo", ["height_dict.pkl"]) / "height_dict.pkl"


def release_dir() -> Path:
    """Fetch the release's train and test `*_diffusion_manip_seq_joints24.p` (SMPL-X motions); return their folder."""
    return source("omomo", ["release/"]) / "release"


def mesh_path(name: str) -> Path:
    """Path to one prop's `.obj`; fetches just that object."""
    assert name in NAMES, f"unknown OMOMO object {name!r}; expected one of {NAMES}"
    return source("omomo", [f"objects/{name}/"]) / f"objects/{name}/{name}.obj"


_sequences: Dict[str, dict] = {}  # the release's sequences by name, loaded once


def clip_names() -> List[str]:
    """The release's sequences (`release_dir`), loaded once.

    >>> clip_names()[:1]  # doctest: +SKIP
    ['sub10_clothesstand_000']
    """
    if not _sequences:
        import joblib  # pyright: ignore[reportMissingImports]  # the release's own pickles

        for split in ("train", "test"):
            for seq in joblib.load(release_dir() / f"{split}_diffusion_manip_seq_joints24.p").values():
                _sequences[str(seq["seq_name"])] = seq
    return sorted(_sequences)


def load_clip(clip: str, names: Sequence[str]) -> Tuple[np.ndarray, Optional[float]]:
    """One sequence's `(T, J, 7)` Z-up world transforms of `names` at 30 fps (its SMPL-X fits), and the human's height.

    >>> T_world_human, height = load_clip(clip_names()[0], retargeter.human_joint_names)  # doctest: +SKIP
    """
    from robokit.helpers.humanoid_retargeting.loaders import get_smplx_motion, load_smplx_file

    clip_names()
    motion = load_smplx_file({**_sequences[clip], "mocap_frame_rate": 30}, compute_vertices=False)
    return get_smplx_motion(motion, names, FPS)[0], motion.human_height
