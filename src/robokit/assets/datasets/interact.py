"""InterAct: NeuralDome, IMHD², CHAIRS and OMOMO body-object motions in one format, with text (CC BY-NC-SA 4.0)."""

from pathlib import Path
from typing import Sequence

from robokit.assets.retargeting import source


def release_dir(prefixes: Sequence[str] = ("InterAct/annotation/",)) -> Path:
    """Fetch its processed release's files under `prefixes` once, as its form's link served it; return its folder.

    Args:
        prefixes: Paths to fetch (folders end in `/`): `InterAct/<subset>/{objects,sequences,sequences_canonical}/`.

    Example:
        >>> (release_dir(["InterAct/imhd/objects/"]) / "InterAct/imhd/objects/baseball").is_dir()  # doctest: +SKIP
        True
    """
    return source("interact", prefixes)
