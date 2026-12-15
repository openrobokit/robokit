"""AMASS SMPL+H G motions, which forbid redistribution: a local copy, else the realdream-ai/AMASS mirror, else MPI."""

import http.cookiejar
import os
import tarfile
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from robokit.assets import ROBOKIT_HOME
from robokit.assets.datasets import FPS


DIR = ROBOKIT_HOME / "datasets" / "amass"
# MPI's SMPL+H G archive of each subset, and the folder it unpacks to (the mirror's)
SUBSETS = {
    "ACCAD": "ACCAD",
    "BMLhandball": "BMLhandball",
    "BMLmovi": "BMLmovi",
    "BMLrub": "BioMotionLab_NTroje",
    "CMU": "CMU",
    "DFaust": "DFaust_67",
    "DanceDB": "DanceDB",
    "EKUT": "EKUT",
    "EyesJapanDataset": "Eyes_Japan_Dataset",
    "GRAB": "GRAB",
    "HDM05": "MPI_HDM05",
    "HUMAN4D": "HUMAN4D",
    "HumanEva": "HumanEva",
    "KIT": "KIT",
    "MoSh": "MPI_mosh",
    "PosePrior": "MPI_Limits",
    "SFU": "SFU",
    "SOMA": "SOMA",
    "SSM": "SSM_synced",
    "TCDHands": "TCD_handMocap",
    "TotalCapture": "TotalCapture",
    "Transitions": "Transitions_mocap",
}
MPI_URL = "https://download.is.tue.mpg.de/download.php?domain=amass&resume=1&sfile=amass_per_dataset/smplh/gender_specific/mosh_results/{}.tar.bz2"
MIRROR, MIRROR_REVISION = "realdream-ai/AMASS", "d38490c0e60dcefae81461fc5f4765fe66727831"  # MPI's files, byte for byte


def smplh_dir(subsets: Optional[Sequence[str]] = None) -> Path:
    """SMPL+H G clips of `subsets` (all `SUBSETS`), fetched once: `AMASS_DIR`, else the HF mirror, else MPI's login.

    Args:
        subsets: from `AMASS_DIR` (archives unpacked) as is, else realdream-ai/AMASS, else MPI with `AMASS_USERNAME`.

    >>> (smplh_dir(["SFU"]) / "SFU").is_dir()  # doctest: +SKIP
    True
    """
    if os.environ.get("AMASS_DIR"):
        return Path(os.environ["AMASS_DIR"])
    root, done = DIR / "raw", DIR / ".done"
    todo = [s for s in (subsets or SUBSETS) if not (done / s).exists()]
    if not todo:
        return root
    try:
        os.environ.setdefault("HF_XET_DATA_MAX_CONCURRENT_FILE_DOWNLOADS", "64")  # Xet's 8: ~11 small files a second
        from huggingface_hub import snapshot_download

        snapshot_download(  # (the mirror's `raw/` is `root`)
            MIRROR,
            repo_type="dataset",
            revision=MIRROR_REVISION,
            allow_patterns=[f"raw/{SUBSETS[s]}/**/*_{kind}.npz" for s in todo for kind in ("poses", "stageii")],
            local_dir=DIR,
            max_workers=64,
        )
    except Exception as error:
        login = os.environ.get("AMASS_USERNAME", ""), os.environ.get("AMASS_PASSWORD", "")
        if not all(login):
            raise
        warnings.warn(f"AMASS mirror failed ({error!r}); downloading from MPI", stacklevel=2)
        data = urllib.parse.urlencode({"username": login[0], "password": login[1]}).encode()

        def download(subset: str) -> None:
            opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
            with opener.open(urllib.request.Request(MPI_URL.format(subset), data=data), timeout=300) as response:
                if "text/html" in response.headers.get("Content-Type", ""):
                    raise RuntimeError(f"AMASS {subset}: MPI sent a web page, not the archive (wrong login?)")
                with tarfile.open(fileobj=response, mode="r|bz2") as archive:  # unpacked as it streams in
                    archive.extractall(root, filter="data")

        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(download, todo))
    done.mkdir(parents=True, exist_ok=True)
    for subset in todo:
        (done / subset).touch()
    return root


if __name__ == "__main__":
    print(smplh_dir())


def clip_names() -> List[str]:
    """Its SFU subset's sequences, `<subject>/<sequence>`.

    >>> clip_names()[:1]  # doctest: +SKIP
    ['0005/0005_2FeetJump001']
    """
    root = smplh_dir(["SFU"])
    return sorted(str(path.relative_to(root / "SFU"))[: -len("_poses.npz")] for path in root.glob("SFU/*/*_poses.npz"))


def load_clip(clip: str, names: Sequence[str]) -> Tuple[np.ndarray, Optional[float]]:
    """One SFU sequence's `(T, J, 7)` Z-up world transforms of `names` at 30 fps (its SMPL+H file), the height.

    >>> T_world_human, height = load_clip(clip_names()[0], retargeter.human_joint_names)  # doctest: +SKIP
    """
    from robokit.helpers.humanoid_retargeting.loaders import get_smplx_motion, load_smplx_file

    motion = load_smplx_file(smplh_dir(["SFU"]) / "SFU" / f"{clip}_poses.npz", compute_vertices=False, model="smplh")
    return get_smplx_motion(motion, names, FPS)[0], motion.human_height
