"""Trossen Robotics' BSD-3-Clause WidowX AI robot files from trossen_arm_description."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from filelock import FileLock

from robokit.assets import ROBOKIT_HOME


REVISION = "092679f1ff8bd8e27eed6dfd6f5aad89b03fe5dc"


def model_dir() -> Path:
    """Return the cached WidowX AI base URDF and meshes from Trossen Robotics."""
    root = ROBOKIT_HOME / "vendor" / f"trossen_arm_description-{REVISION}"
    if root.is_dir():
        return root
    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(root.with_suffix(".lock")):
        if root.is_dir():
            return root
        url = f"https://codeload.github.com/TrossenRobotics/trossen_arm_description/zip/{REVISION}"
        with urlopen(url, timeout=30) as response:
            content = BytesIO(response.read())
        with ZipFile(content) as archive, TemporaryDirectory(dir=root.parent) as temporary:
            keep = ("LICENSE", "urdf/generated/wxai/wxai_base.urdf", "meshes/wxai/", "meshes/trossen_black.png")
            members = [
                name
                for name in archive.namelist()
                if name.startswith(root.name + "/") and name.split("/", 1)[1].startswith(keep)
            ]
            archive.extractall(temporary, members=members)
            (Path(temporary) / root.name).rename(root)
    return root
