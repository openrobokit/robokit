"""InterCap: 10 people with 10 objects, SMPL-X and object fits (MPI's license forbids redistribution): MPI's fits."""

import http.cookiejar
import os
import shutil
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from robokit.assets import ROBOKIT_HOME
from robokit.assets.datasets import RangeFile


DIR = ROBOKIT_HOME / "datasets" / "intercap"
MPI_URL = "https://download.is.tue.mpg.de/download.php?domain=intercap&resume=1&sfile=Res_Individuals/{:02d}.zip"
OBJECT_URL = (  # the templates its fits pose, in its GitHub repo
    "https://raw.githubusercontent.com/YinghaoHuang91/InterCap/4b3f8b5f4a5b0636461ba222cb06f74a83cf9c9d/obj_track/objs/{:02d}.ply"
)


def data_dir(subjects: Sequence[int] = range(1, 11)) -> Path:
    """`INTERCAP_DIR` as is, else `subjects`' fits (`res_2.pkl`s of MPI's 10 GB zips, by range) and object meshes, once.

    >>> sorted(p.name for p in (data_dir([1]) / "01" / "01" / "Seg_0").iterdir())  # doctest: +SKIP
    ['res_2.pkl']
    """
    if os.environ.get("INTERCAP_DIR"):
        return Path(os.environ["INTERCAP_DIR"])
    login = {key: os.environ.get(f"INTERCAP_{key.upper()}", "") for key in ("username", "password")}
    if not all(login.values()):
        raise RuntimeError("InterCap: set INTERCAP_USERNAME and INTERCAP_PASSWORD (https://intercap.is.tue.mpg.de)")
    if not (DIR / "objects").is_dir():
        (DIR / "objects.part").mkdir(parents=True, exist_ok=True)  # a whole folder or none
        for index in range(1, 11):
            urllib.request.urlretrieve(OBJECT_URL.format(index), DIR / "objects.part" / f"{index:02d}.ply")
        (DIR / "objects.part").rename(DIR / "objects")

    def fetch(subject: int) -> None:
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        request = urllib.request.Request(
            MPI_URL.format(subject), data=urllib.parse.urlencode(login).encode(), headers={"Range": "bytes=0-0"}
        )
        with opener.open(request, timeout=300) as response:  # logs in; MPI redirects to the file
            if "text/html" in response.headers.get("Content-Type", ""):
                raise RuntimeError(f"InterCap subject {subject}: MPI sent a web page, not the file (wrong login?)")
            url, size = response.geturl(), int(response.headers["Content-Range"].split("/")[1])
        part = DIR / f"{subject:02d}.part"  # a whole folder or none
        with zipfile.ZipFile(RangeFile(url, size, block=1 << 20, opener=opener)) as archive:
            for info in archive.infolist():
                if info.filename.endswith("/res_2.pkl"):  # not its meshes, renders or 2 GB object tracks
                    target = part / info.filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(info))
        (part / f"{subject:02d}").rename(DIR / f"{subject:02d}")
        shutil.rmtree(part)

    todo = [subject for subject in subjects if not (DIR / f"{subject:02d}").is_dir()]
    with ThreadPoolExecutor(max(len(todo), 1)) as pool:
        list(pool.map(fetch, todo))
    return DIR
