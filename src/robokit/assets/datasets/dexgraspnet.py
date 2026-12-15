"""DexGraspNet's DGN_2k objects as BODex processed them (CC BY-NC 4.0), from BODex's HF repo rather than ours."""

import shutil
import tarfile
from pathlib import Path

from robokit.assets import ROBOKIT_HOME


REPO, REVISION = "JiayiChenPKU/BODex", "7f25e59b111ef3405aea242199ec3e07f2965c13"
DIR = ROBOKIT_HOME / "datasets" / "dexgraspnet"


def dgn_2k_dir() -> Path:
    """Unpack BODex's DGN_2k (548 MB, 2.4 GB unpacked) once; its `processed_data/`, `scene_cfg/` and `valid_split/`.

    >>> len(list((dgn_2k_dir() / "processed_data").iterdir()))  # doctest: +SKIP
    2397
    """
    folder = DIR / "DGN_2k"
    if not folder.is_dir():
        from huggingface_hub import hf_hub_download

        path = "object_assets/DGN_2k_processed.tar.gz"
        archive = Path(hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, local_dir=DIR))
        part = DIR / "DGN_2k.part"  # a whole folder or none
        shutil.rmtree(part, ignore_errors=True)
        with tarfile.open(archive) as tar:
            tar.extractall(part, filter="data")  # its one top folder is `DGN_2k/`
        (part / "DGN_2k").rename(folder)
        shutil.rmtree(part)
        archive.unlink()
    return folder
