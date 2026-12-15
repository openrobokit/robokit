"""Fourier N1 assets, from FFTAI's Wiki-GRx-MJCF (Apache-2.0)."""

from pathlib import Path

from robokit.assets import fetch


_DIR = fetch(["robots/robot_description/humanoids/fourier_n1/**"])
URDF_PATH: Path = _DIR / "robots/robot_description/humanoids/fourier_n1/urdf/N1_raw.urdf"
