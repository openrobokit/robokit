"""HIMO: 31 people with 1 to 3 of 53 objects, SMPL-X and object poses with text (its terms: no distribution)."""

import html
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

from robokit.assets import ROBOKIT_HOME


DIR = ROBOKIT_HOME / "datasets" / "himo"
FORM = "https://docs.google.com/forms/d/e/1FAIpQLSdl5adeyKxBSBFZpgs0A7-dAouRkMFAGUP5iz3zxGDj_PhB1w/viewform"
FOLDERS = ("smplx", "object_pose", "object_mesh", "text")  # each its `<folder>.zip`'s one top folder; 0.8 GB in all


def data_dir() -> Path:
    """`HIMO_DIR` as is, else `HIMO_URL`'s SMPL-X fits, object poses, meshes and texts, unpacked once; not its joints.

    >>> sorted(p.name for p in data_dir().iterdir())  # doctest: +SKIP
    ['object_mesh', 'object_pose', 'smplx', 'text']
    """
    if os.environ.get("HIMO_DIR"):
        return Path(os.environ["HIMO_DIR"])
    missing = [folder for folder in FOLDERS if not (DIR / folder).is_dir()]
    if not missing:
        return DIR
    match = re.search(r"/folders/([\w-]+)", os.environ.get("HIMO_URL", ""))
    if not match:
        raise RuntimeError(f"HIMO: set HIMO_URL to the Google Drive folder link its form ({FORM}) emails you")
    with urllib.request.urlopen(f"https://drive.google.com/embeddedfolderview?id={match[1]}", timeout=60) as r:
        page = r.read().decode()
    entries = re.findall(r'drive\.google\.com/file/d/([\w-]+).*?flip-entry-title">([^<]+)<', page, re.S)
    ids = {html.unescape(name): entry for entry, name in entries}
    DIR.mkdir(parents=True, exist_ok=True)
    for folder in missing:
        url = f"https://drive.usercontent.google.com/download?id={ids[folder + '.zip']}&export=download&confirm=t"
        archive, _ = urllib.request.urlretrieve(url, DIR / f"{folder}.zip")
        part = DIR / f"{folder}.part"  # a whole folder or none
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(part)
        (part / folder).rename(DIR / folder)
        shutil.rmtree(part)
        Path(archive).unlink()
    return DIR
