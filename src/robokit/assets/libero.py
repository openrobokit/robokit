"""LIBERO's tasks for `robokit.tasks.benchmarks.libero`: exports from `openrobokit/benchmark`, assets from GitHub."""

import json
import os
import re
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from robokit.assets import ROBOKIT_HOME
from robokit.assets import fetch as fetch_hub


ROOT = ROBOKIT_HOME / "benchmarks" / "libero"
"""Each task `<suite>-<task>`: `scene.xml`, `task.json`, `resets.npz`; `assets/`, the repos' files the scenes name."""
REPO_ID = "openrobokit/benchmark"
REVISION = "69fe1b7c912f0cbed22813558f3b290544787374"
"""The exports' dataset revision."""
SOURCES = {
    "libero": "https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/"
    "8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/assets",
    "libero_pro": "https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/"
    "eafdb809426b13153aa1e4c42d6601844217dfec/libero/libero/assets",
    "robosuite": "https://raw.githubusercontent.com/ARISE-Initiative/robosuite/"
    "c848ca848020d0c4ccdd10c5056bd06f2a195ba2/robosuite/models/assets",
}
"""Where `assets/<repo>/...` downloads from: LIBERO's, LIBERO-Pro's and robosuite v1.4.1's asset folders, pinned."""


def linear(png: bytes) -> bytes:
    """The PNG without colour-space chunks: MuJoCo 3.3.0, LIBERO's, reads every PNG as linear, later MuJoCo not."""
    kept, at = [], 8
    while at < len(png):  # each chunk: length, kind, data, CRC
        size = int.from_bytes(png[at : at + 4], "big")
        if png[at + 4 : at + 8] not in (b"sRGB", b"iCCP", b"gAMA", b"cHRM"):
            kept.append(png[at : at + 12 + size])
        at += 12 + size
    return png[:8] + b"".join(kept)


def fetch(task: str) -> Path:
    """Task `task` (`<suite>-<task>`) under `ROOT`, downloaded once; a LIBERO-Pro task's MJCF is its base's, edited.

    Example:
        >>> scene = fetch("libero_goal-0") / "scene.xml"  # doctest: +SKIP
    """
    folder = ROOT / task
    if not (folder / "task.json").is_file():  # else a download or a local export (`native.py export`)
        hub = fetch_hub([f"libero/{task}/*"], revision=REVISION, repo_id=REPO_ID, home=ROOT / ".hub")
        folder.mkdir(parents=True, exist_ok=True)
        for file in sorted((hub / "libero" / task).iterdir()):
            shutil.copyfile(file, folder / file.name)
    if not (folder / "scene.xml").is_file():  # LIBERO-Pro: edits of its base's MJCF, by element
        edits = json.loads((folder / "edits.json").read_text())
        pieces = re.split(r"(?<=>)", (fetch(edits["base"]) / "scene.xml").read_text())
        for start, end, text in reversed(edits["edits"]):
            pieces[start:end] = [text]
        temporary = folder / f".scene.xml.{os.getpid()}"
        temporary.write_text("".join(pieces))
        os.replace(temporary, folder / "scene.xml")
    names = sorted(set(re.findall(r'file="\.\./assets/([^"]+)"', (folder / "scene.xml").read_text())))
    missing = [name for name in names if not (ROOT / "assets" / name).is_file()]
    urls = [f"{SOURCES[name.split('/', 1)[0]]}/{name.split('/', 1)[1]}" for name in missing]
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(lambda url: urllib.request.urlopen(url, timeout=60).read(), urls))
    for name, data in zip(missing, files):
        data = linear(data) if name.lower().endswith(".png") else data
        target = ROOT / "assets" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{os.getpid()}")  # tasks downloading at once share assets
        temporary.write_bytes(data)
        os.replace(temporary, target)
    return folder


__all__ = ["REPO_ID", "REVISION", "ROOT", "SOURCES", "fetch", "linear"]
