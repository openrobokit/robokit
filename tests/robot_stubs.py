"""Point robot_descriptions and the Hub at mesh-free copies in tests/fixtures, so no test or doctest downloads."""

import contextlib
import fcntl
import hashlib
import os
import sys
import types
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import huggingface_hub
import robot_descriptions
from git import Repo
from huggingface_hub import constants
from robot_descriptions import _cache

from robokit import assets
from robokit.assets.datasets import ycb


_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "robot_descriptions"
_MODELS = {
    "ability_hand_description": "ability_hand_left_large.urdf",
    "allegro_hand_description": "allegro_hand_description_left.urdf",
    "fetch_description": "fetch.urdf",
    "g1_description": "g1_29dof.urdf",
    "panda_description": "panda.urdf",
    "ur10_description": "ur10_robot.urdf",
    "yumi_description": "yumi.urdf",
    "allegro_hand_mj_description": "right_hand.xml",
    "iiwa14_mj_description": "iiwa14.xml",
    "panda_mj_description": "panda.xml",
    "ur5e_mj_description": "ur5e.xml",
}

for _name, _file in _MODELS.items():
    _module = types.ModuleType(f"robot_descriptions.{_name}")
    _module.PACKAGE_PATH = str(_FIXTURES / _name)
    if _file.endswith(".xml"):
        _module.MJCF_PATH = str(_FIXTURES / _name / _file)
    else:
        _module.URDF_PATH = str(_FIXTURES / _name / _file)
    sys.modules[_module.__name__] = _module
    setattr(robot_descriptions, _name, _module)


def _clone_locked(
    repo_url: str, target_dir: str, commit: Optional[str] = None, clone: Callable[..., Repo] = _cache.clone_to_directory
) -> Repo:
    """`clone_to_directory` under a file lock: pytest workers loading unstubbed models from one repo share its clone."""
    os.makedirs(os.path.dirname(target_dir), exist_ok=True)
    with open(f"{target_dir}.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        return clone(repo_url, target_dir, commit)


if _cache.clone_to_directory.__name__ != "_clone_locked":  # once: doctests rerun this file, and a nested lock deadlocks
    _cache.clone_to_directory = _clone_locked

_HUB = Path(__file__).resolve().parent / "fixtures" / "hub"  # mesh-free assets; tests/fixtures/make_hub.py rebuilds it


def _deny_hf(*args, **kwargs):
    raise AssertionError("Tests must use local fixtures; Hugging Face access is forbidden.")


def _hub_root(repo_id: str) -> Path:
    if not (_HUB / repo_id).is_dir():
        _deny_hf()
    return _HUB / repo_id


# Serve the Hub from _HUB before anything imports download-on-import assets; deny the rest.
os.environ["HF_HUB_OFFLINE"] = "1"
constants.HF_HUB_OFFLINE = True
_files = sorted(p for p in _HUB.rglob("*") if p.is_file())
_digest = hashlib.sha1(b"".join(p.relative_to(_HUB).as_posix().encode() + p.read_bytes() for p in _files))
# fetch hardlinks the fixtures into ASSETS_DIR, so it shares their file system; new fixtures get a new folder
assets.ASSETS_DIR = Path(__file__).resolve().parents[1] / ".pytest_cache" / "robokit_assets" / _digest.hexdigest()
if not (assets.ASSETS_DIR / "github").exists():  # assets kept only on GitHub, where their modules look first
    assets.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileExistsError):  # another worker linked it
        (assets.ASSETS_DIR / "github").symlink_to(_HUB / "github")
huggingface_hub.snapshot_download = lambda repo_id, **kwargs: str(_hub_root(repo_id))
huggingface_hub.HfApi.list_repo_files = lambda self, repo_id, **kwargs: sorted(
    p.relative_to(_hub_root(repo_id)).as_posix() for p in _hub_root(repo_id).rglob("*") if p.is_file()
)
huggingface_hub.hf_hub_download = _deny_hf
urllib.request.urlretrieve = _deny_hf  # tasks' other downloads
ycb.model_path = lambda name: _FIXTURES.parent / "ycb_box.obj"  # YCB's S3 scans: one small box for every model
huggingface_hub.HfApi.repo_info = _deny_hf
huggingface_hub.HfApi.list_repo_tree = _deny_hf
