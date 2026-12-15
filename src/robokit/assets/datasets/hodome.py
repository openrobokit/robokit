"""NeuralDome / HODome human-object interaction (CC BY-NC 4.0): body fits, object poses and scans, as released."""

from pathlib import Path
from typing import Sequence

from robokit.assets.retargeting import source


def release_dir(prefixes: Sequence[str] = ("",)) -> Path:
    """Fetch the release's files under `prefixes` once; return its folder.

    Args:
        prefixes: Paths in the release to fetch (folders end in `/`), all of it by default.

    Example:
        >>> (release_dir(["object/"]) / "object").is_dir()  # doctest: +SKIP
        True
    """
    return source("hodome", prefixes)
