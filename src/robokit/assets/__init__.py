"""Fetch robokit's assets from the pinned `openrobokit/robokit` Hugging Face dataset, or check it out for authoring."""

import fnmatch
import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple


logger = logging.getLogger("robokit")

HF_REPO_ID = "openrobokit/robokit"
ROBOKIT_HOME = Path.home() / ".robokit"
ASSETS_DIR = ROBOKIT_HOME / "assets"
HF_CACHE_DIR = ROBOKIT_HOME / "hf_cache"
HF_REPO_DIR = ROBOKIT_HOME / "hf_repo"
RUNS_DIR = ROBOKIT_HOME / "runs"  # every run's outputs, shared by all checkouts and worktrees
REVISION = "268ceee64ba3dfa4764bf737e585eacb45abf4b4"


def fetch(
    patterns: Optional[List[str]] = None,
    revision: Optional[str] = None,
    repo_id: str = HF_REPO_ID,
    home: Optional[Path] = None,
) -> Path:
    """Download `patterns` at the pinned or supplied `revision`, unless complete locally, and return the asset root.

    Args:
        patterns: File patterns in the dataset, all files by default.
        revision: The dataset revision, `REVISION` by default.
        repo_id: Another HF dataset repo, which also passes a pinned `revision` and its own `home`.
        home: Root of the `hf_cache/` blobs and the hardlinked `assets/<revision>` files, `ROBOKIT_HOME` by default.

    Example:
        >>> d = fetch(["robots/collision_spheres/g1/**"])  # doctest: +SKIP
        >>> spheres = d / "robots/collision_spheres/g1/collision_spheres.yaml"  # doctest: +SKIP
    """
    if patterns and any(p == "body_models" or p.startswith("body_models/") for p in patterns):
        raise ValueError(
            "Body models are user-provided, not fetched from HF. Use robokit.smplx.load_mano/load_smplx "
            "with ROBOKIT_BODY_MODELS or ~/.robokit/body_models. "
            "Download from https://mano.is.tue.mpg.de/ or https://smpl-x.is.tue.mpg.de/."
        )
    revision = revision or REVISION
    assets_dir, cache_dir = (home / "assets", home / "hf_cache") if home else (ASSETS_DIR, HF_CACHE_DIR)
    local = assets_dir / revision
    key = hashlib.sha1("\n".join(sorted(patterns) if patterns else ["(all)"]).encode()).hexdigest()
    marker = local / ".done" / key
    if marker.exists():  # the warm path: no Hub imports (~0.2 s a process)
        return local
    from filelock import FileLock
    from huggingface_hub import HfApi, snapshot_download

    lock = assets_dir / ".locks" / revision
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock):
        if marker.exists():
            return local
        logger.debug(f"Fetching {repo_id}@{revision} {patterns if patterns else '(all)'}")
        # List first: an unreachable Hub makes snapshot_download return a partial cached snapshot without error.
        expected = [
            path
            for path in HfApi().list_repo_files(repo_id, repo_type="dataset", revision=revision)
            if not path.startswith("body_models/")
            and (patterns is None or any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns))
        ]
        snapshot = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                allow_patterns=patterns,
                ignore_patterns=["body_models/**"],
                cache_dir=str(cache_dir),
            )
        )
        for relative in expected:
            target = local / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                os.link((snapshot / relative).resolve(strict=True), target)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    return local


def checkout(target: Optional[Path] = None) -> Path:
    """Idempotently expose a writable asset checkout at `target`, cloning Git and materializing LFS on first use.

    Example:
        >>> checkout()  # doctest: +SKIP
    """
    target = target if target is not None else Path.cwd() / "robokit_assets"
    if not HF_REPO_DIR.is_dir():
        import subprocess

        from huggingface_hub import get_token

        token = get_token()
        auth = f"hf:{token}@" if token else ""
        subprocess.run(
            ["git", "clone", f"https://{auth}huggingface.co/datasets/{HF_REPO_ID}", str(HF_REPO_DIR)],
            check=True,
        )
    if target.is_symlink():
        if target.resolve() == HF_REPO_DIR.resolve():
            logger.info(f"Symlink {target} already points to {HF_REPO_DIR}")
            return target
        target.unlink()  # repoint a stale symlink (e.g. the pre-refactor ~/.robokit/assets)
    target.symlink_to(HF_REPO_DIR)
    logger.info(f"Created symlink {target} -> {HF_REPO_DIR}")
    return target


def with_links(urdf_path: Path, links: Dict[str, Tuple[str, Tuple[float, float, float]]]) -> Path:
    """A copy of a URDF beside it (its meshes resolve) with fixed links added: name -> (parent link, xyz in it).

    Example:
        >>> from robokit.assets.robots.humanoids import unitree_h1
        >>> unitree_h1.URDF_HANDS_PATH.name
        'unitree_h1.hands.urdf'
    """
    added = "".join(
        f'  <link name="{name}"/>\n  <joint name="{name}_joint" type="fixed"><parent link="{parent}"/>'
        f'<child link="{name}"/><origin xyz="{" ".join(map(str, xyz))}" rpy="0 0 0"/></joint>\n'
        for name, (parent, xyz) in links.items()
    )
    text = urdf_path.read_text()
    text = text[: text.rindex("</robot>")] + added + "</robot>\n"
    target = urdf_path.with_name(f"{urdf_path.stem}.hands.urdf")
    if not target.exists() or target.read_text() != text:
        target.write_text(text)
    return target
