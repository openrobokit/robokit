"""DexCanvas: 111,857 right-hand trajectories with 22 objects, MANO, object poses and contacts (ODbL), its HF repo."""

from pathlib import Path
from typing import Sequence

from robokit.assets import ROBOKIT_HOME


REPO, REVISION = "Dex-GEM/DexCanvas", "0dac88e7d1d11cea34077ed6d4991fa2b3aae6ed"
DIR = ROBOKIT_HOME / "datasets" / "dexcanvas"


def data_dir(shards: Sequence[int] = range(894)) -> Path:
    """Its schema, hand URDFs, object meshes and the trajectory shards `shards`, once; not its 889 GB of images.

    Args:
        shards: Its Parquet shards (0 to 893, 68 GB in all) to fetch, `data/train-<05d>.parquet`: a row a trajectory.

    >>> sorted(p.name for p in (data_dir([0]) / "assets" / "objects").iterdir())[:3]  # doctest: +SKIP
    ['banana', 'bowl', 'cube1']
    """
    files = [f"data/train-{shard:05d}.parquet" for shard in shards]
    if not ((DIR / ".done").exists() and all((DIR / file).exists() for file in files)):
        from huggingface_hub import snapshot_download

        patterns = ["assets/**", "data/manifest.json", "DATA_SCHEMA.md", "LICENSE", *files]
        snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=patterns, local_dir=DIR)
        (DIR / ".done").touch()  # its assets, whole
    return DIR
