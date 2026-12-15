"""BONES-SEED: 142,220 motions of 522 people at 120 fps, SOMA BVH and G1 (its license; gated on HF, never re-hosted)."""

import tarfile
from pathlib import Path
from typing import BinaryIO, Iterator, List, Optional, Sequence, Tuple, cast

import numpy as np

from robokit.assets import HF_CACHE_DIR, ROBOKIT_HOME
from robokit.assets.datasets import FPS


REPO, REVISION = "bones-studio/seed", "2f59b2077b9da34dd4e43618e705c7cb962c9a66"  # gated: accept its terms, log in
DIR = ROBOKIT_HOME / "datasets" / "bones_seed"
CLIPS = 100  # `bvh_dir()`: the release's first unmirrored clips (dances, jumps, jogs, riding, gestures)
HEIGHT = 1.77
"""SOMA's uniform body height (m): its T-pose head top, the same in every `soma_uniform` clip."""


def metadata_path() -> Path:
    """Its metadata table (`seed_metadata_v004.parquet`: a row per motion, its category, length and files), once.

    >>> metadata_path().name  # doctest: +SKIP
    'seed_metadata_v004.parquet'
    """
    from huggingface_hub import hf_hub_download

    path = "metadata/seed_metadata_v004.parquet"
    return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, cache_dir=HF_CACHE_DIR))


def stream(archive: str = "soma_uniform") -> Iterator[Tuple[str, bytes]]:
    """Each file of `archive` (`soma_uniform`, `soma_proportional`: 45 GB of BVHs; `g1`) as (path, bytes), streamed.

    >>> name, data = next(stream())  # doctest: +SKIP
    >>> data.startswith(b"HIERARCHY")  # doctest: +SKIP
    True
    """
    from huggingface_hub import HfFileSystem

    path = f"datasets/{REPO}@{REVISION}/{archive}.tar.gz"
    file = cast(BinaryIO, HfFileSystem().open(path, "rb", block_size=64 << 20))  # never saved: stop early to read less
    with file, tarfile.open(fileobj=file, mode="r|gz") as tar:
        for member in tar:
            if member.isfile():
                yield member.name, tar.extractfile(member).read()  # type: ignore[union-attr]


def bvh_dir() -> Path:
    """`soma_uniform`'s first `CLIPS` unmirrored 120 fps BVH clips, streamed once; their folder.

    >>> len(list(bvh_dir().glob("*.bvh")))  # doctest: +SKIP
    100
    """
    folder = DIR / "soma_uniform"
    if not folder.is_dir():
        part = folder.with_name(folder.name + ".part")  # a whole folder or none: an interrupted stream starts over
        part.mkdir(parents=True, exist_ok=True)
        for path, data in stream():
            name = Path(path).name
            if name.endswith(".bvh") and not name.endswith("_M.bvh"):  # `_M`: a clip's left-right mirror
                (part / name).write_bytes(data)
                if len(list(part.iterdir())) == CLIPS:
                    break
        part.rename(folder)
    return folder


def clip_names() -> List[str]:
    """Its first `CLIPS` BVH clips.

    >>> len(clip_names())  # doctest: +SKIP
    100
    """
    return sorted(path.stem for path in bvh_dir().glob("*.bvh"))


def load_clip(clip: str, names: Sequence[str]) -> Tuple[np.ndarray, Optional[float]]:
    """One clip's `(T, J, 7)` Z-up world transforms of `names` (SOMA's own joints, at 120 fps) at 30 fps; `HEIGHT`.

    >>> T_world_human, height = load_clip(clip_names()[0], retargeter.human_joint_names)  # doctest: +SKIP
    """
    from robokit.helpers.humanoid_retargeting.loaders import load_bvh_motion

    return load_bvh_motion(bvh_dir() / f"{clip}.bvh", names, FPS)[0], HEIGHT
