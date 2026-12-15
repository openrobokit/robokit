"""HiPHI: 617 h of 132 people at 90 Hz in BVH, 246 h with tracked objects (ModalityNet license; gated on HF)."""

import re
import shutil
import tarfile
from pathlib import Path
from typing import BinaryIO, Sequence, cast

from robokit.assets import ROBOKIT_HOME


REPO, REVISION = "noitomrobotics/HiPHI", "2903fcfb8267715a179d0d3d54178f2fd7c57fa5"  # gated: accept its terms, log in
DIR = ROBOKIT_HOME / "datasets" / "hiphi"


def data_dir(parts: Sequence[int] = range(1, 33)) -> Path:
    """Its metadata, object meshes and the motions in archives `parts`, unpacked once.

    Args:
        parts: Its archives (1 to 32, 27 GB each unpacked, 846 GB in all): `data/motion_to_part.csv` maps motions.

    >>> (data_dir([1]) / "metadata" / "hiphi_metadata.csv").is_file()  # doctest: +SKIP
    True
    """
    import zstandard
    from huggingface_hub import HfFileSystem, snapshot_download

    done = DIR / ".done"
    if not (done / "metadata").exists():
        patterns = ["metadata/*", "object_meshes/*", "docs/*", "data/*.csv", "LICENSE.md"]
        snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=patterns, local_dir=DIR)
        shutil.rmtree(DIR / ".cache", ignore_errors=True)  # huggingface_hub's download records
        (done / "metadata").parent.mkdir(parents=True, exist_ok=True)
        (done / "metadata").touch()
    for part in parts:
        if (done / f"part_{part:04d}").exists():
            continue
        path = f"datasets/{REPO}@{REVISION}/data/HiPHI_data_part_{part:04d}_of_0032.tar.zst"
        with cast(BinaryIO, HfFileSystem().open(path, "rb", block_size=64 << 20)) as file:
            stream = zstandard.ZstdDecompressor().stream_reader(file)  # zstandard: a dependency of viser's
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                for member in tar:
                    member.name = re.sub(r"^HiPHI/", "", member.name)  # its members: `HiPHI/data/...` (Python 3.8)
                    if member.isfile():
                        tar.extract(member, DIR, filter="data")
        (done / f"part_{part:04d}").touch()
    return DIR
