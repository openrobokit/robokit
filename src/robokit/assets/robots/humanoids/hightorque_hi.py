"""HighTorque Hi assets, from HighTorque's HT_Robot_URDF on GitHub: it has no license file, so it is not re-hosted."""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from filelock import FileLock

from robokit.assets import ASSETS_DIR


REPO = "HighTorque-Robotics/HT_Robot_URDF"
REVISION = "5675b9aa238d5c0431bd376f9fc708308c617d7b"
_DIR = ASSETS_DIR / "github" / REPO / REVISION
URDF_PATH: Path = _DIR / "hi_25dof/urdf/hi_25dof.urdf"
if not URDF_PATH.is_file():  # once: the repository's `hi_25dof/`
    _DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(_DIR / ".lock"):
        if not URDF_PATH.is_file():
            with urlopen(
                f"https://codeload.github.com/{REPO}/zip/{REVISION}", timeout=60
            ) as response, TemporaryDirectory(dir=_DIR) as temporary:
                zip_path = Path(temporary) / "repo.zip"
                zip_path.write_bytes(response.read())
                with ZipFile(zip_path) as archive:
                    prefix = f"{REPO.split('/')[1]}-{REVISION}/hi_25dof/"
                    archive.extractall(temporary, members=[n for n in archive.namelist() if n.startswith(prefix)])
                (Path(temporary) / prefix).rename(_DIR / "hi_25dof")
