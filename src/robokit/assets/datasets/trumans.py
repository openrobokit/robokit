"""TRUMANS: 15 h of people with objects in 100 indoor scenes, SMPL-X, object poses and actions (non-commercial use)."""

from pathlib import Path
from typing import Sequence

from robokit.assets.retargeting import source


def release_dir(prefixes: Sequence[str] = ("Actions/", "Object_all/", "Object_chairs/")) -> Path:
    """Fetch its release's files under `prefixes` once, as its Drive folder held them on 2026-12-05; return its folder.

    Args:
        prefixes: Paths to fetch (folders end in `/`): its top-level arrays (all recordings, 7 GB), `smplx_result/`.

    Example:
        >>> (release_dir(["Object_all/Object_mesh/"]) / "Object_all/Object_mesh").is_dir()  # doctest: +SKIP
        True
    """
    return source("trumans", prefixes)
