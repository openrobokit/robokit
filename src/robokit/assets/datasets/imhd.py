"""IMHD²: 15 people with 10 objects at 60 fps, SMPL-H and object fits (CC BY-NC-SA 4.0), from its own HF repo."""

import shutil
from pathlib import Path

from robokit.assets import ROBOKIT_HOME


REPO, REVISION = "AfterJourney/IMHD-Dataset", "46637e382bca4c230bd721e855c0bebd9b5ef127"
DIR = ROBOKIT_HOME / "datasets" / "imhd"


def data_dir() -> Path:
    """Its fits (`ground_truth/<date>/<subject_object>/<action>/gt_*.pkl`), object meshes and split (403 MB), once.

    >>> sorted(p.name for p in (data_dir() / "object_templates").iterdir())[:3]  # doctest: +SKIP
    ['baseball', 'broom', 'chair']
    """
    if not DIR.is_dir():
        from huggingface_hub import snapshot_download

        part = DIR.with_name("imhd.part")  # a whole folder or none; not its videos, masks or IMU
        patterns = ["ground_truth/**", "object_templates/**", "train_test.json"]
        snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=patterns, local_dir=part)
        shutil.rmtree(part / ".cache", ignore_errors=True)
        part.rename(DIR)
    return DIR
