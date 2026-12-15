"""SPIDER's retargeted release (Apache-2.0): 7,876 human hand-object clips on four robot hands, from its own HF repo."""

import hashlib
import json
import random
import re
import tarfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Sequence, cast

import numpy as np

from robokit.assets import ROBOKIT_HOME
from robokit.utils.ee_coord_utils import MANO_RIGHT_HAND_COORD_SPEC, HandCoordinateSpec, ee_coord_conversion
from robokit.xform.numpy import matrix_to_quaternion, quaternion_multiply, quaternion_to_matrix


REPO, REVISION = "retarget/retarget_full", "b6050b02146fc412d3db8cd539634dc71a117474"  # its data; later commits: docs
DIR = ROBOKIT_HOME / "datasets" / "spider"
DATASETS = ("dexycb_lifted", "hot3d_v2", "hrdexdb_24f", "oakink_lifted")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")  # `load_clip`'s tips
PALM_AXES = HandCoordinateSpec("x", "z")
"""Our MANO wrist's axes in its hands' `right_palm` sites, its wrists' frames: `load_clip` turns its wrists to ours."""


def release_dir(keep: str = r"(?!.*\.(mp4|viser)$).+") -> Path:
    """The files of its 10 GB archive whose paths `keep` matches in full (all but videos and Viser recordings), once.

    >>> (release_dir() / "processed" / "hot3d_v2" / "dataset_summary.json").is_file()  # doctest: +SKIP
    True
    """
    marker = DIR / ".done" / hashlib.sha1(keep.encode()).hexdigest()
    if marker.exists():
        return DIR
    from huggingface_hub import HfFileSystem

    pattern = re.compile(keep)
    path = f"datasets/{REPO}@{REVISION}/distribution/retarget_full.tar.gz"  # one request: per-file ones hit rate limits
    file = cast(BinaryIO, HfFileSystem().open(path, "rb", block_size=64 << 20))
    with file, tarfile.open(fileobj=file, mode="r|gz") as tar:
        for member in tar:
            if member.isfile() and pattern.fullmatch(member.name):
                (DIR / member.name).parent.mkdir(parents=True, exist_ok=True)
                (DIR / member.name).write_bytes(tar.extractfile(member).read())  # type: ignore[union-attr]
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return DIR


def load_clip(clip: str, hand: str) -> Dict[str, Any]:
    """A released right-hand clip on the MANO frames its kinematic retarget keeps, found by its object's track.

    Args:
        clip: `<dataset>/<episode>`, its folders, e.g. "oakink_lifted/0".
        hand: Its robot: "allegro", "inspire", "sharpa" or "xhand".

    Returns:
        A dict:
        1. wrist, palm: MANO's wrist pose per kept frame in the scene's world, `(T, 7)`: in our axes; in its palm's.
        2. tips: MANO's fingertips (thumb to pinky) per kept frame, `(T, 5, 3)`.
        3. object: The object's pose per frame, from the kinematic retarget, `(T, 7)`.
        4. meshes, mesh_poses: The object's colliding meshes and each one's 4x4 pose on its body; mesh: them as one.
        5. dt: The frames' period (s); shift, gap: the first kept MANO frame, and the largest object gap left (m).
        6. clip, scene, steps: Its name, scene MJCF and sim steps; qpos, qvel: SPIDER's states and rates `dt` apart.

    >>> found = load_clip("oakink_lifted/0", "xhand")  # doctest: +SKIP
    """
    import mujoco  # pyright: ignore[reportMissingImports]
    import trimesh

    dataset, episode = clip.split("/")
    src = release_dir() / "processed" / dataset / hand / "right" / episode
    data = np.load(src / "0/trajectory_kinematic.npz")
    kin, dt = data["qpos"], json.loads((src / "task_info.json").read_text())["ref_dt"]
    mano = np.load(DIR / "processed" / dataset / "mano/right" / episode / "0/trajectory_keypoints.npz")
    frames, obj = len(kin), kin[:, -7:-4]
    windows = np.lib.stride_tricks.sliding_window_view(mano["qpos_obj_right"][:, :3], frames, 0).transpose(0, 2, 1)
    d = obj - windows
    offsets = d.mean(1)  # (shifts, 3): each shift's offset, and its largest gap left
    gaps = np.linalg.norm(d - offsets[:, None], axis=2).max(1)
    shift = int(np.argmin(gaps))
    wrist = mano["qpos_wrist_right"][shift : shift + frames].copy()
    wrist[:, :3] += offsets[shift]
    tips = mano["qpos_finger_right"][shift : shift + frames, :, :3] + offsets[shift]
    model = mujoco.MjModel.from_xml_path(str(src / "scene.xml"))
    meshes, mesh_poses = [], []
    for g in sorted(set(model.pair_geom1) | set(model.pair_geom2)):
        if model.geom_bodyid[g] == model.body("right_object").id and (i := model.geom_dataid[g]) >= 0:
            v, f = model.mesh_vertadr[i], model.mesh_faceadr[i]
            vertices, faces = (
                model.mesh_vert[v : v + model.mesh_vertnum[i]],
                model.mesh_face[f : f + model.mesh_facenum[i]],
            )
            meshes.append(trimesh.Trimesh(vertices, faces, process=False))
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = quaternion_to_matrix(model.geom_quat[g]), model.geom_pos[g]
            mesh_poses.append(T)
    steps = int(re.search(r"^max_sim_steps: (-?\d+)", (src / "0/config.yaml").read_text(), re.M).group(1))
    q_site_ours = matrix_to_quaternion(ee_coord_conversion(MANO_RIGHT_HAND_COORD_SPEC, PALM_AXES).astype(float))
    return {
        "clip": clip,
        "wrist": np.c_[wrist[:, :3], quaternion_multiply(wrist[:, 3:], q_site_ours)],
        "palm": wrist,
        "tips": tips,
        "object": kin[:, -7:],
        "meshes": meshes,
        "mesh_poses": mesh_poses,
        "mesh": trimesh.util.concatenate([m.copy().apply_transform(T) for m, T in zip(meshes, mesh_poses)]),
        "dt": dt,
        "shift": shift,
        "gap": float(gaps[shift]),
        "scene": src / "scene.xml",
        "qpos": kin,
        "qvel": data["qvel"] / (float(data["frequency"]) * dt),  # per second: its files scale by their 50 Hz
        "steps": steps if steps > 0 else 8 * len(kin),
    }


def clip_names(hand: str, n: int = 0, datasets: Sequence[str] = DATASETS) -> List[str]:
    """A hand's released clips (`<dataset>/<episode>`), from the datasets' summaries; or a fixed draw of `n` a dataset.

    >>> clip_names("xhand", 2)[:2]  # doctest: +SKIP
    ['dexycb_lifted/...', 'dexycb_lifted/...']
    """
    out = []
    for d in datasets:
        runs = json.loads((release_dir() / "processed" / d / "dataset_summary.json").read_text())["runs"]
        names = sorted({r["task"] for r in runs if r["robot_type"] == hand})
        out += [f"{d}/{e}" for e in (sorted(random.Random(0).sample(names, min(n, len(names)))) if n else names)]
    return out
