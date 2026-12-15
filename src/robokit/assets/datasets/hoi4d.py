"""HOI4D: 4,000 egocentric videos of hands with 800 objects (CC BY-NC 4.0): its poses and CAD models."""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import msgspec
import numpy as np
import trimesh

from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, no_articulation, no_table
from robokit.assets.retargeting import source
from robokit.xform.numpy import euler_angles_to_matrix


UP = (0.0, -1.0, 0.0)  # its head camera's (OpenCV) image-up: about the world's, the camera pitched at the table
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
CATEGORIES = (
    "",
    "ToyCar",
    "Mug",
    "Laptop",
    "StorageFurniture",
    "Bottle",
    "Safe",
    "Bowl",
    "Bucket",
    "Scissors",
    "",
    "Pliers",
    "Kettle",
    "Knife",
    "TrashCan",
    "",
    "",
    "Lamp",
    "Stapler",
    "",
    "Chair",
)  # each sequence's `C<i>`: the HOI4D-Instructions README's mapping
PARTS = {
    "Laptopdisplay": "screen_frame",
    "Laptopkeyboard": "base_frame",
    "Dustbinbase": "body",
    "Dustbincover": "lid",
}  # the articulated objects' `objpose` labels: their parts in `result.json`


def data_dir() -> Path:
    """`HOI4D_DIR` as is, else the right hands' per-frame MANO pickles (`HOI4D_Hand_pose.zip`'s, 425 MB), once.

    >>> len(list((data_dir() / "handpose_right_hand").glob("*/*/*/*/*/*/*")))  # doctest: +SKIP
    1858
    """
    return Path(os.environ["HOI4D_DIR"]) if os.environ.get("HOI4D_DIR") else source("hoi4d", ["handpose_right_hand/"])


def objects_dir() -> Path:
    """`HOI4D_DIR` as is, else also the hand sequences' object poses (a sequence's frames in one json) and CAD models.

    >>> sorted(p.name for p in objects_dir().iterdir())  # doctest: +SKIP
    ['HOI4D_CAD_Model_for_release', 'handpose_right_hand', 'objpose']
    """
    return Path(os.environ["HOI4D_DIR"]) if os.environ.get("HOI4D_DIR") else source("hoi4d")


class _Part(msgspec.Struct):
    center: Dict[str, float]
    rotation: Dict[str, float]
    label: str = ""


class _Frame(msgspec.Struct):
    dataList: List[_Part] = []


class _Node(msgspec.Struct):
    name: str
    objs: Optional[List[str]] = None
    children: List["_Node"] = []


def segments(clip: str, side: Side = "right") -> Dict[int, Tuple[int, int]]:
    """Its labeled actions (`action/<clip>.json`) in cycles, each run of them through a `Stop`, as the clip's frames.

    >>> segments("ZY20210800001/H1/C1/N19/S100/s02/T1")[0]  # doctest: +SKIP
    (22, 328)
    """
    root = objects_dir() if os.environ.get("HOI4D_DIR") else source("hoi4d", ["action/"])
    labels = root / "action" / f"{clip}.json"
    stems = [int(f.stem) for f in (data_dir() / "handpose_right_hand" / clip).glob("*.pickle")]
    if not labels.is_file() or not stems:
        return {}
    released = msgspec.json.decode(labels.read_bytes())  # two layouts: `events`, or `markResult`'s `marks`
    info = released.get("info", {})
    scale = 300 / info.get("duration", info.get("Duration", 20))  # its video's frames a second
    spans, cycle = [], None  # a cycle: reach, grasp, move... up to its `Stop` (or a `rest`), not one verb's second
    for event in [*released.get("events", released.get("markResult", {}).get("marks", [])), {"event": "rest"}]:
        name = event["event"].lower()
        if name == "rest":
            spans += [cycle] if cycle else []
            cycle = None
            continue
        start, end = event.get("startTime", event.get("hdTimeStart")), event.get("endTime", event.get("hdTimeEnd"))
        first, last = (2 * (round(t * scale) - min(stems)) for t in (start, end))  # 15 fps, doubled
        first, last = max(first, 0), min(last, 2 * (max(stems) - min(stems) + 1))
        cycle = (first, last) if cycle is None else (cycle[0], max(cycle[1], last))
        if name == "stop":
            spans.append(cycle)
            cycle = None
    return dict(enumerate(span for span in spans if span[1] > span[0]))


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its right-hand sequences' 7-level paths; with `objects`, those with object poses.

    >>> clip_names()[0]  # doctest: +SKIP
    'ZY20210800001/H1/C1/N19/S100/s01/T1'
    """
    names = sorted(
        str(p.relative_to(data_dir() / "handpose_right_hand"))
        for p in (data_dir() / "handpose_right_hand").glob("*/" * 6 + "*")
    )
    return [n for n in names if (objects_dir() / "objpose" / f"{n}.json").is_file()] if objects else names


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """manopth: 48 axis-angles (flat hand mean) about the model origin, camera frame; 15 fps, doubled; right only."""
    if side == "left":
        raise ValueError(f"hoi4d {clip}: the left hand is not read yet")
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    # frames missing from the release, and its one corrupt file, are gaps
    files = {int(f.stem): f for f in (data_dir() / "handpose_right_hand" / clip).glob("*.pickle")}
    frames = []
    for i in range(min(files), max(files) + 1):
        try:
            frames.append(pickle.loads(files[i].read_bytes()))
        except (KeyError, EOFError, pickle.UnpicklingError):  # noqa: PERF203 (a gap, not an error)
            frames.append(None)
    annotations = objects_dir() / "objpose" / f"{clip}.json" if objects else None
    if annotations and annotations.is_file():  # per frame, each part's `center` and intrinsic XYZ Euler angles
        category, instance = clip.split("/")[2:4]  # `C<i>`, `N<j>`: its CAD model's category and number
        models = objects_dir() / "HOI4D_CAD_Model_for_release"
        model = f"{CATEGORIES[int(category[1:])]}/{int(instance[1:]):03d}"
        rigid, articulated = models / "rigid" / f"{model}.obj", models / "articulated" / model
        poses = msgspec.json.decode(annotations.read_bytes(), type=Dict[str, _Frame])
        T_camera_part: Dict[str, np.ndarray] = {}  # by label (a rigid object's one: ""), NaN where unposed
        for i in range(len(frames)):
            for part in poses.get(str(min(files) + i), _Frame()).dataList:
                label = "" if rigid.is_file() else part.label
                T = T_camera_part.setdefault(label, np.full((len(frames), 4, 4), np.nan))
                T[i] = np.eye(4)
                T[i, :3, :3] = euler_angles_to_matrix(np.array([part.rotation[a] for a in "xyz"]), "rxyz")
                T[i, :3, 3] = [part.center[a] for a in "xyz"]
        nodes, leaves = [], {}
        if not rigid.is_file():
            nodes = msgspec.json.decode((articulated / "result.json").read_bytes(), type=List[_Node])
        while nodes:  # an articulated object's part hierarchy: each leaf's mesh
            node = nodes.pop()
            leaves[node.name], nodes = node.objs, nodes + node.children
        for label, T in T_camera_part.items():
            path = articulated / "objs" / f"{leaves[PARTS[label]][0]}-align.obj" if label else rigid
            tracks.append((trimesh.load_mesh(path), T))
    valid = np.array([f is not None and f["poseCoeff"] is not None for f in frames])
    pose = np.stack([f["poseCoeff"] if ok else np.zeros(48) for f, ok in zip(frames, valid)]).reshape(-1, 16, 3)
    transl = np.stack([f["trans"] if ok else np.zeros(3) for f, ok in zip(frames, valid)])
    if not valid.any():
        raise ValueError(f"hoi4d {clip}: no frame tracks the {side} hand")
    betas = frames[int(np.argmax(valid))]["beta"]
    return mano_hand("hoi4d", clip, side, device, pose, betas, transl, valid, tracks, double=True)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "hoi4d", clip, device, objects, side)
