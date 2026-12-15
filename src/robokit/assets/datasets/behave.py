"""BEHAVE: 8 people with 20 objects, SMPL-H and object fits at 30 fps (MPI-INF's license forbids redistribution)."""

import os
import shutil
import urllib.request
from pathlib import Path

from robokit.assets import ROBOKIT_HOME


DIR = ROBOKIT_HOME / "datasets" / "behave"
URL = "https://datasets.d2.mpi-inf.mpg.de/cvpr22behave/{}"  # its license page links them, with no login
ARCHIVES = {"sequences": "behave-30fps-params-v1.tar", "objects": "objects.zip"}  # folder: MPI-INF's archive


def data_dir() -> Path:
    """`BEHAVE_DIR` as is, else MPI-INF's 299 sequences' fits (`sequences/`) and 20 object meshes (355 MB), once.

    >>> sorted(p.name for p in (data_dir() / "sequences" / "Date01_Sub01_backpack_back").iterdir())  # doctest: +SKIP
    ['info.json', 'object_fit_all.npz', 'smpl_fit_all.npz']
    """
    if os.environ.get("BEHAVE_DIR"):
        return Path(os.environ["BEHAVE_DIR"])
    for folder, name in ARCHIVES.items():
        if (DIR / folder).is_dir():
            continue
        DIR.mkdir(parents=True, exist_ok=True)
        archive, _ = urllib.request.urlretrieve(URL.format(name), DIR / name)
        part = DIR / f"{folder}.part"  # a whole folder or none
        shutil.unpack_archive(archive, part)
        (part / folder if (part / folder).is_dir() else part).rename(DIR / folder)  # `objects.zip` holds `objects/`
        shutil.rmtree(part, ignore_errors=True)
        Path(archive).unlink()
    return DIR
