"""Packages import without the optional torch, mujoco and mujoco_warp, and without SciPy."""

import subprocess
import sys


OPTIONAL = ("torch", "mujoco", "mujoco_warp", "scipy")
BUILT_ON_OPTIONAL = (
    "sim",
    "mdp",
    "helpers.rl",
    "helpers.full_body_retargeting",
    "helpers.hand_eye_calibration",
)
IMPORTS = f"""
import importlib, pkgutil, sys
for name in {OPTIONAL}:
    sys.modules[name] = None  # any import of it raises ImportError
import robokit, robokit.helpers
names = [m.name for m in pkgutil.iter_modules(robokit.__path__)]
names += ["helpers." + m.name for m in pkgutil.iter_modules(robokit.helpers.__path__)]
for name in names:
    if name not in {BUILT_ON_OPTIONAL}:
        importlib.import_module("robokit." + name)
from robokit.helpers.hand_retargeting.dexycb_utils import compute_world_hand_geometry
from robokit.helpers.humanoid_retargeting.loaders import SmplxMotion, get_smplx_motion, load_smplx_file
"""


class TestImports:
    def test_imports_without_optional_packages(self) -> None:
        """Packages not built on torch, mujoco or mujoco_warp import without them and SciPy, in a new process."""
        subprocess.run([sys.executable, "-c", IMPORTS], check=True)
