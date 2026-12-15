"""`openrobokit/retargeting` on Hugging Face: the datasets that allow it, as released, unpacked on demand."""

import functools
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import BinaryIO, Dict, List, Sequence, cast

from robokit import assets


SOURCE_REPO = "openrobokit/retargeting"  # datasets that allow it, as released, in `source/<dataset>/` zip shards
SOURCE_REVISION = "a0fb2527ba8ad3c12be19007236d7ddef63a680a"


@functools.lru_cache
def source_index(dataset: str) -> Dict[str, str]:
    """Each file of `SOURCE_REPO`'s `source/<dataset>/` as its path in the release -> its zip shard (fetched once).

    >>> source_index("hocap")["calibration/mano/subject_1.yaml"]  # doctest: +SKIP
    '000.zip'
    """
    from huggingface_hub import hf_hub_download

    path = f"source/{dataset}/index.json"
    file = hf_hub_download(
        SOURCE_REPO, path, repo_type="dataset", revision=SOURCE_REVISION, cache_dir=assets.HF_CACHE_DIR
    )
    index = json.loads(Path(file).read_text())
    return {name: shard for shard, names in index.items() for name in names}


def source(dataset: str, prefixes: Sequence[str] = ("",)) -> Path:
    """Unpack `source/<dataset>/`'s files under `prefixes` into `ROBOKIT_HOME/datasets/<dataset>` once; return it.

    >>> (source("hocap", ["calibration/"]) / "calibration").is_dir()  # doctest: +SKIP
    True
    """
    from huggingface_hub import HfFileSystem, hf_hub_download

    folder = assets.ROBOKIT_HOME / "datasets" / dataset
    key = hashlib.sha1("\n".join(sorted(prefixes)).encode()).hexdigest()
    marker = folder.parent / ".done" / dataset / SOURCE_REVISION / key  # the warm path: no listing, no stat per file
    if marker.exists():
        return folder
    shards: Dict[str, List[str]] = {}
    for name, shard in source_index(dataset).items():
        if name.startswith(tuple(prefixes)) and not (folder / name).exists():
            shards.setdefault(shard, []).append(name)
    for shard, names in sorted(shards.items()):
        path = f"source/{dataset}/{shard}"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".", dir=folder) as tmp:
            if len(names) > 1000:  # the whole shard (<= 2 GB), not 1,000 ranged reads
                local = hf_hub_download(SOURCE_REPO, path, repo_type="dataset", revision=SOURCE_REVISION, local_dir=tmp)
                file = cast(BinaryIO, open(local, "rb"))  # noqa: SIM115
            else:  # by range, in 32 MB reads
                url = f"datasets/{SOURCE_REPO}@{SOURCE_REVISION}/{path}"
                file = cast(BinaryIO, HfFileSystem().open(url, "rb", block_size=1 << 25))
            with file, zipfile.ZipFile(file) as archive:
                for name in names:
                    target = folder / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as member, open(f"{tmp}/part", "wb") as part:  # a whole file or none
                        shutil.copyfileobj(member, part, 1 << 24)
                    os.replace(f"{tmp}/part", target)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return folder
