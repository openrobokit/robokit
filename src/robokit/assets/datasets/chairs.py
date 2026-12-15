"""CHAIRS: 46 people sitting on 81 articulated chairs, SMPL-X and part poses (its terms: research use, no sharing)."""

import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

from robokit.assets import ROBOKIT_HOME


DIR = ROBOKIT_HOME / "datasets" / "chairs"
FORM = "https://forms.gle/t4SjmJS4RPx7AFvFA"  # its README's: it answers with Google Drive links


def data_dir() -> Path:
    """`CHAIRS_DIR` as is, else `CHAIRS_URL`'s annotation zip (`AHOI_Data.zip`, 1.8 GB; no images), unpacked once.

    >>> sorted(p.name for p in (data_dir() / "AHOI_Data").iterdir())  # doctest: +SKIP
    ['AHOI_ROOT', 'DATA_FOLDER', 'IMG_FOLDER', 'checkpoint']
    """
    if os.environ.get("CHAIRS_DIR"):
        return Path(os.environ["CHAIRS_DIR"])
    if (DIR / "AHOI_Data").is_dir():
        return DIR
    match = re.search(r"/d/([\w-]+)", os.environ.get("CHAIRS_URL", ""))
    if not match:
        raise RuntimeError(f"CHAIRS: set CHAIRS_URL to the annotation data's Google Drive link its form ({FORM}) gives")
    DIR.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.usercontent.google.com/download?id={match[1]}&export=download&confirm=t"
    archive, _ = urllib.request.urlretrieve(url, DIR / "AHOI_Data.zip")
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(DIR / "part")  # a whole folder or none
    (DIR / "part" / "AHOI_Data").rename(DIR / "AHOI_Data")
    shutil.rmtree(DIR / "part")
    Path(archive).unlink()
    return DIR
