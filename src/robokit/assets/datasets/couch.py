"""COUCH: 6 people sitting on 4 chairs, SMPL-H mocap and chair poses (MPI's license forbids redistribution): MPI-INF."""

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

from robokit.assets import ROBOKIT_HOME


DIR = ROBOKIT_HOME / "datasets" / "couch"
URL = "https://datasets.d2.mpi-inf.mpg.de/eccv22couch/{}.zip"  # its license page links them, with no login
ARCHIVES = {"mocap": "mocap_npz", "objects": "objects", "betas": "betas"}  # folder: MPI-INF's zip
# A clip's `R`, `t` place its chair's scan centred on its bounding box, turned by a further angle COUCH never released


def data_dir() -> Path:
    """`COUCH_DIR` as is, else its 485 clips (`mocap/subject<i>_npz/`), chair meshes and body shapes (338 MB), once.

    >>> sorted(p.name for p in (data_dir() / "objects").iterdir())  # doctest: +SKIP
    ['chair1.ply', 'chair2.ply', 'chair3.ply', 'sofa.ply']
    """
    if os.environ.get("COUCH_DIR"):
        return Path(os.environ["COUCH_DIR"])
    for folder, name in ARCHIVES.items():
        if (DIR / folder).is_dir():
            continue
        DIR.mkdir(parents=True, exist_ok=True)
        archive, _ = urllib.request.urlretrieve(URL.format(name), DIR / f"{name}.zip")
        part = DIR / f"{folder}.part"  # a whole folder or none
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(part)
        (part / folder if (part / folder).is_dir() else part).rename(DIR / folder)  # `betas.zip` holds `betas/`
        shutil.rmtree(part, ignore_errors=True)
        Path(archive).unlink()
    return DIR
