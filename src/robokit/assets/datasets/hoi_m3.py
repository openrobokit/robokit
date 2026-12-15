"""HOI-M³: people with 87 kinds of object in 204 room captures, SMPL-X and object poses (no license): its Drive."""

import hashlib
import html
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from robokit.assets import ROBOKIT_HOME


DIR = ROBOKIT_HOME / "datasets" / "hoi_m3"
FOLDER = "1pXUHX0Y9Q6IVKNxjzz7iuRoFPCGociOF"  # its annotations, from its toolbox's README (videos: JuzeZhang/HOI-M3)
TOP = ("dataset_information.json", "object_index.json", "README_V2.md")


def data_dir(sequences: Optional[Sequence[str]] = None) -> Path:
    """`sequences`' SMPL-X fits and object poses of its V2 release (one world frame), and its meshes, once.

    Args:
        sequences: Its captures (all 204, 17 MB a person), `<seq>_person<i>.npz` and `<seq>_object.npz` each.

    >>> root = data_dir(["bedroom_data01"])  # doctest: +SKIP
    >>> sorted(p.name for p in (root / "object_with_distortion").glob("bedroom*"))  # doctest: +SKIP
    ['bedroom_data01_meta.json', 'bedroom_data01_object.npz']
    """

    def listing(folder: str) -> Dict[str, str]:
        """A shared Drive folder's entries, name -> id: of a name listed twice, the first (Drive lists newest first)."""
        url = f"https://drive.google.com/embeddedfolderview?id={folder}"
        page = urllib.request.urlopen(url, timeout=60).read().decode()
        entries = re.findall(
            r'drive\.google\.com/(?:file/d|drive/folders)/([\w-]+).*?flip-entry-title">([^<]+)<', page, re.S
        )
        found: Dict[str, str] = {}
        for entry, name in entries:
            found.setdefault(html.unescape(name), entry)
        return found

    def download(job: Tuple[str, Path]) -> None:
        entry, path = job
        url = f"https://drive.usercontent.google.com/download?id={entry}&export=download&confirm=t"
        with urllib.request.urlopen(url, timeout=300) as response:
            if "text/html" in response.headers.get("Content-Type", ""):  # Drive's quota page, not the file
                raise RuntimeError(f"HOI-M3: Google Drive refused {path.name} (its download quota?); try again later")
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name(path.name + ".part").write_bytes(data)
        path.with_name(path.name + ".part").rename(path)  # a whole file or none

    key = hashlib.sha1("\n".join(sorted(sequences or ["all"])).encode()).hexdigest()
    if (DIR / ".done" / key).exists():  # the warm path: no listing
        return DIR
    root = listing(FOLDER)
    jobs: List[Tuple[str, Path]] = [(root[name], DIR / name) for name in TOP]
    for folder in ("smplx_with_distortion", "object_with_distortion"):
        for name, entry in listing(root[folder]).items():
            seq = re.sub(r"_(person\d+(_meta)?|object|meta)\.(npz|json)$", "", name)
            if (seq != name and (sequences is None or seq in sequences)) or name in ("README.md", "sequences.txt"):
                jobs.append((entry, DIR / folder / name))
    for name, entry in listing(root["scanned_object"]).items():  # each object's folder: only the mesh its poses move
        mesh = DIR / "scanned_object" / name / f"{name}_simplified_transformed.obj"
        files = {} if mesh.exists() else listing(entry)
        if mesh.name in files:  # not `large_storage_box/`, a raw scan no pose moves
            jobs.append((files[mesh.name], mesh))
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(download, [job for job in jobs if not job[1].exists()]))
    (DIR / ".done").mkdir(exist_ok=True)
    (DIR / ".done" / key).touch()
    return DIR
