"""RoboMoCap: 5,760 sessions of 120 Hz optical whole-body mocap with egocentric video (CC BY 4.0), from its HF repo."""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from robokit.assets import HF_CACHE_DIR
from robokit.assets.datasets import FPS


REPO, REVISION = "BitRobot/robomocap", "9f8bd3fef17c236fd6521e47dd7ba909d76bbe9d"  # never re-hosted


def download(path: str) -> Path:
    """One file of its release (5 TB+, mostly video), fetched once.

    >>> download("actions/dynamic_recovery/DR01/session_001/motions/smplx.npz").name  # doctest: +SKIP
    'smplx.npz'
    """
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, cache_dir=HF_CACHE_DIR))


def clip_names() -> List[str]:
    """Its sessions under `actions/`, `<category>/<primitive>/session_<n>`, each with its own `motions/smplx.npz`.

    >>> clip_names()[0]  # doctest: +SKIP
    'dynamic_recovery/DR01/session_001'
    """
    rows = download("metadata/session_map.csv").read_text().splitlines()[1:]  # release_path,source_session
    return sorted(row.split(",")[0][len("actions/") :] for row in rows)


def load_clip(clip: str, names: Sequence[str]) -> Tuple[np.ndarray, Optional[float]]:
    """One session's `(T, J, 7)` Z-up world transforms of `names` at 30 fps (120 Hz 16-beta SMPL-X fits), the height.

    >>> T_world_human, height = load_clip(clip_names()[0], retargeter.human_joint_names)  # doctest: +SKIP
    """
    from robokit.helpers.humanoid_retargeting.loaders import get_smplx_motion, load_smplx_file

    data = np.load(download(f"actions/{clip}/motions/smplx.npz"))
    edges = np.flatnonzero(np.diff(np.r_[0, data["valid"], 0]))  # each solved run's start, then its end: the longest
    run = int(np.argmax(edges[1::2] - edges[::2]))
    frames = slice(edges[2 * run], edges[2 * run + 1])
    poses = np.concatenate([data["global_orient"], data["body_pose"].reshape(len(data["valid"]), 63)], axis=1)
    raw = {"poses": poses[frames], "trans": data["transl"][frames], "betas": data["betas"], "mocap_frame_rate": 120}
    motion = load_smplx_file({**raw, "gender": str(data["gender"])}, compute_vertices=False, num_betas=16)
    return get_smplx_motion(motion, names, FPS)[0], motion.human_height
