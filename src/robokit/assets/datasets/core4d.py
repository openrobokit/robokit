"""CORE4D human-object-human motions (CC BY 4.0): its real (v1, v2) and synthetic releases, as published."""

from pathlib import Path
from typing import Literal, Sequence

from robokit.assets.retargeting import source


SPLITS = {"real": "core4d", "real_v2": "core4d_v2", "synthetic": "core4d_synthetic"}


def release_dir(prefixes: Sequence[str] = ("",), split: Literal["real", "real_v2", "synthetic"] = "real") -> Path:
    """Fetch the `split` release's files under `prefixes` once; return its folder.

    Args:
        prefixes: Paths in the release to fetch (folders end in `/`), all of it by default.
        split: `real` (v1 motions, cameras, objects), `real_v2` (v2 motions) or `synthetic`.

    Example:
        >>> (release_dir(["object_models/"]) / "object_models").is_dir()  # doctest: +SKIP
        True
    """
    return source(SPLITS[split], prefixes)
