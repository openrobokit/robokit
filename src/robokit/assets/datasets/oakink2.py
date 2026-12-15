"""OakInk2 bimanual manipulation (CC BY-SA 4.0): robokit's canonical clips, and the release's (our source repo's)."""

import ast
import json
import pickle
import shutil
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import trimesh

from robokit.assets import fetch
from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, no_table
from robokit.assets.retargeting import source
from robokit.xform.numpy import quaternion_to_axis_angle


UP = (0.0, 1.0, 0.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
ARTICULATED = (
    ("O02@0032@00001", "O02@0032@00002"),  # tongs: one arm on the other
    ("O02@0035@00001", "O02@0035@00002"),  # scissors: one blade on the other
    ("O02@0037@00002", "O02@0037@00001"),  # stapler: its lever on its base
    ("O02@0039@00001", "O02@0039@00002"),  # microwave oven: its door on its cavity
    ("O02@0044@00001", "O02@0044@00002"),  # pencil sharpener: its handle on its base
    ("O02@0045@00001", "O02@0045@00002"),  # lamp: its head on its base
    ("O02@0053@00002", "O02@0053@00001"),  # laptop: its lid on its base
)  # fmt: skip
"""Its objects whose parts turn on each other, by `obj_desc.json`'s names: (base, the part turning on it)."""


def data_root() -> Path:
    """Fetch the OakInk2 hand-object clips and return their directory.

    >>> data_root().name  # doctest: +SKIP
    'oakink2'
    """
    return fetch(["datasets/oakink2/**"]) / "datasets/oakink2"


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """The release's 627 sequences, from its `program.tar` (3.6 MB, fetched and unpacked once).

    >>> len(clip_names())  # doctest: +SKIP
    627
    """
    root = source("oakink2", ["program.tar"])
    folder = root / "program"
    if not folder.is_dir():
        with tarfile.open(root / "program.tar") as tar:
            tar.extractall(root / "program.part", filter="data")  # a whole folder or none
        (root / "program.part" / "program").rename(folder)
        shutil.rmtree(root / "program.part")
    return sorted(path.stem for path in (folder / "program_info").glob("*.json"))


def segments(clip: str, side: Side = "right") -> Dict[int, Tuple[int, int]]:
    """Its program's primitives that the side's hands do, by their stage: 30 fps frame ranges (its 120 fps over 4).

    >>> segments("scene_01__A005++seq__529d7c756240d5a9d5b3__2023-04-24-18-30-05")[6]  # doctest: +SKIP
    (1426, 1646)
    """
    clip_names()  # its program, unpacked once
    info = json.loads((source("oakink2", ["program.tar"]) / "program" / "program_info" / f"{clip}.json").read_text())
    hands = {"left": (0,), "right": (1,), "both": (0, 1)}[side]
    spans = {}
    for stage, key in enumerate(info):  # "((first, last) or None, (first, last) or None)": the left hand's, the right's
        ranges = [r for i, r in enumerate(ast.literal_eval(key)) if i in hands and r is not None]
        if ranges:
            spans[stage] = (round(min(r[0] for r in ranges) / 4), round(max(r[1] for r in ranges) / 4))
    return spans


def anno_path(sequence: str) -> Path:
    """One sequence's `anno_preview` pickle (~60 MB: 120 fps MANO, SMPL-X and object poses, torch tensors), once.

    >>> anno_path(clip_names()[0]).suffix  # doctest: +SKIP
    '.pkl'
    """
    path = f"anno_preview/{sequence}.pkl"
    return source("oakink2", [path]) / path


def mesh_path(obj: str) -> Path:
    """One object's (or part's) mesh in metres, from the release's `object_raw.tar` (16 MB, fetched and unpacked once).

    >>> mesh_path("C10001").name  # doctest: +SKIP
    'mug.ply'
    """
    root = source("oakink2", ["object_raw.tar"])
    folder = root / "object_raw" / "align_ds"
    if not folder.is_dir():
        with tarfile.open(root / "object_raw.tar") as tar:
            tar.extractall(root / "object_raw.part", filter="data")  # a whole folder or none
        (root / "object_raw.part" / "object_raw").rename(root / "object_raw")
        shutil.rmtree(root / "object_raw.part")
    return next(path for path in (folder / obj).iterdir() if path.suffix in (".obj", ".ply"))


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """manotorch: 120 fps quaternions (every 4th), flat hand mean, the wrist at `tsl`."""
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    anno = pickle.loads(anno_path(clip).read_bytes())  # its tensors need torch to unpickle
    ids = sorted(anno["raw_mano"])[::4]
    frames = [anno["raw_mano"][f] for f in ids]
    pose = quaternion_to_axis_angle(np.concatenate([f[f"{side[0]}h__pose_coeffs"].numpy() for f in frames]))
    transl = np.concatenate([f[f"{side[0]}h__tsl"].numpy() for f in frames])
    betas, valid = frames[0][f"{side[0]}h__betas"][0].numpy(), np.ones(len(frames), bool)
    names = anno["obj_list"] if objects else []
    for name in names:  # `obj_transf`: each mocap frame's `T_world_object`
        T_world_object = np.stack([anno["obj_transf"][name].get(f, np.full((4, 4), np.nan)) for f in ids])
        tracks.append((trimesh.load_mesh(mesh_path(name), process=False), T_world_object))
    for (
        base,
        part,
    ) in ARTICULATED:  # an articulated object's turning part in its base's frame, where both are first seen
        if base in names and part in names:
            (_, T_base), (mesh, T_part) = tracks[names.index(base)], tracks[names.index(part)]
            seen = np.flatnonzero(np.isfinite(T_base).all((1, 2)) & np.isfinite(T_part).all((1, 2)))
            if len(seen):
                T_part_base = np.linalg.inv(T_part[seen[0]]) @ T_base[seen[0]]
                tracks[names.index(part)] = (mesh.apply_transform(np.linalg.inv(T_part_base)), T_part @ T_part_base)
    return mano_hand("oakink2", clip, side, device, pose, betas, transl, valid, tracks, center=True)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "oakink2", clip, device, objects, side)


def articulation(clip: str, tracks: List[Tuple[trimesh.Trimesh, np.ndarray]]) -> List[Dict[str, Any]]:
    """Its parts joined in `tracks` (`fill_tracks`' indices): a joint on the fitted axis, at the first frame's angle 0.

    >>> articulation(clip_names()[0], load_clip(clip_names()[0], objects=True)[1])  # doctest: +SKIP
    []
    """
    from robokit.opt.lstsq import lstsq_numpy
    from robokit.xform.numpy import matrix_to_quaternion, quaternion_to_matrix

    names = pickle.loads(anno_path(clip).read_bytes())["obj_list"]
    kept = [k for k, (_, T) in enumerate(tracks) if np.isfinite(T).all(1).any()]  # as `fill_tracks` keeps them
    joints = []
    for base, part in ARTICULATED:
        if base not in names or part not in names or names.index(base) not in kept or names.index(part) not in kept:
            continue
        (_, Tb), (mesh, Tp) = tracks[names.index(base)], tracks[names.index(part)]
        seen = np.isfinite(Tb).all(1) & np.isfinite(Tp).all(1)
        Rb, Rp = quaternion_to_matrix(Tb[seen, 3:]), quaternion_to_matrix(Tp[seen, 3:])
        R = np.swapaxes(Rb, 1, 2) @ Rp  # the part in its base's frame: a point x on the axis stays, R x + t = x
        t = np.einsum("tji,tj->ti", Rb, Tp[seen, :3] - Tb[seen, :3])
        A, rhs = (R - np.eye(3)).reshape(-1, 3), -t.reshape(-1)
        held = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)).max() < np.radians(5)
        if held:  # never turns: a joint that can't
            points = mesh.centroid + np.array([[0, 0, 0], [0.02, 0, 0]])
        else:
            axis, pivot = np.linalg.svd(A)[2][-1], lstsq_numpy(A, rhs[:, None])[:, 0]
            pivot = pivot + axis * np.dot(mesh.centroid - pivot, axis)  # its point nearest the part's center
            points = pivot + np.array([[-0.02], [0.02]]) * axis
        if np.sqrt(np.mean((A @ points[0] - rhs) ** 2) * 3) < 0.005:  # a fit off by over 5 mm (RMS): none
            joints.append({"base": kept.index(names.index(base)), "part": kept.index(names.index(part)), "points": points,
                           "rest": np.r_[t[0], matrix_to_quaternion(R[0])], "range": (0.0, 0.0) if held else None,
                           "friction": 0.0, "damping": 0.0, "impedance": None, "mass": None})  # fmt: skip
    return joints
