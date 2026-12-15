"""HOGraspNet: 99 people grasping 30 objects in 28 grasp types, MANO and object poses (its terms forbid sharing)."""

import io
import os
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from robokit.assets import ROBOKIT_HOME


DIR = ROBOKIT_HOME / "datasets" / "hograspnet"
FORM = "https://forms.gle/UqH15zN2PiBGQDUs7"  # its README's: it answers with a link to `urls.zip`, Dropbox links
OBJECTS = "HOGraspNet_obj_models.zip"


def data_dir(subjects: Sequence[int] = range(1, 100)) -> Path:
    """`HOGRASPNET_DIR` as is, else `subjects`' annotations (330 MB each) and object scans via `HOGRASPNET_URLS`, once.

    >>> sorted(p.name for p in data_dir([1]).iterdir())  # doctest: +SKIP
    ['labeling_data', 'obj_scanned_models']
    """
    if os.environ.get("HOGRASPNET_DIR"):
        return Path(os.environ["HOGRASPNET_DIR"])
    if not os.environ.get("HOGRASPNET_URLS"):
        raise RuntimeError(f"HOGraspNet: set HOGRASPNET_URLS to the `urls.zip` link its form ({FORM}) gives you")
    folders = {f"GraspNet_S{subject}_2_Labeling_data.zip": f"labeling_data/*_S{subject:02d}_*" for subject in subjects}
    folders[OBJECTS] = "obj_scanned_models/*"  # each archive: what it unpacks to, as its `scripts/unzip_data.py` does
    todo = [name for name in folders if (DIR / name).exists() or not any(DIR.glob(folders[name]))]
    if not todo:
        return DIR
    with urllib.request.urlopen(os.environ["HOGRASPNET_URLS"].replace("dl=0", "dl=1"), timeout=300) as response:
        lists = zipfile.ZipFile(io.BytesIO(response.read()))
    urls = {
        url.split("?")[0].rsplit("/", 1)[-1]: url.replace("dl=0", "dl=1")
        for name in ("urls/annotations.txt", "urls/scanned_obj_3D_models.txt")
        for url in lists.read(name).decode().split()
    }

    def fetch(name: str) -> None:
        archive = DIR / name  # whole: unpacked again if interrupted, then deleted
        if not archive.exists():
            DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(urls[name], DIR / f"{name}.part")
            (DIR / f"{name}.part").rename(archive)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(DIR / folders[name].split("/")[0])
        archive.unlink()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, todo))
    return DIR
