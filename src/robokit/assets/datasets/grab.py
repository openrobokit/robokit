"""GRAB: 10 subjects grasping 51 objects, MANO and SMPL-X fits (MPI's license forbids redistribution): MPI's zips."""

import dataclasses
import os
import shutil
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from robokit.assets import ROBOKIT_HOME
from robokit.assets.datasets import (
    Hand,
    Side,
    hand_clip,
    mano_hand,
    mano_spec,
    mpi_download,
    no_articulation,
    no_segments,
    no_table,
)
from robokit.smplx import BodyModelSpecTensors
from robokit.xform.numpy import axis_angle_to_matrix, rot_tl_to_tf_mat


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
table = no_table  # no table of its own
articulation = no_articulation  # no articulated objects
segments = no_segments  # none of its own: each clip whole
DIR = ROBOKIT_HOME / "datasets" / "grab"
MPI_URL = "https://download.is.tue.mpg.de/download.php?domain=grab&resume=1&sfile={}.zip"
ARCHIVES = {
    **{f"s{i}": f"grab__s{i}" for i in range(1, 11)},
    "subject_meshes": "tools__subject_meshes",
    "object_meshes": "tools__object_meshes",
}  # folder: zip
MIRROR, MIRROR_REVISION = "liujiting/grab", "24486f7b4d09e10387242cf05fda2830d1997745"  # a third party's: MPI's files
MIRRORED = {
    **{f"s{i}": f"grab/s{i}/*.npz" for i in range(1, 11)},
    "subject_meshes": "tools/subject_meshes/*/s*_rhand*",
    "object_meshes": "tools/object_meshes/contact_meshes/*.ply",
}  # folder: the mirror's files, each SHA-256 as in MPI's zips


def data_dir() -> Path:
    """`GRAB_DIR` as is, else the 10 subjects' sequences and hand and object meshes (4.6 GB), once: `MIRROR`, else MPI.

    >>> sorted(p.name for p in data_dir().iterdir())[:3]  # doctest: +SKIP
    ['s1', 's10', 's2']
    """
    if os.environ.get("GRAB_DIR"):
        return Path(os.environ["GRAB_DIR"])

    def fetch(folder: str) -> None:
        archive = mpi_download(MPI_URL.format(ARCHIVES[folder]), "GRAB", DIR / f"{ARCHIVES[folder]}.zip")
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(DIR / f"{folder}.part")  # a whole folder or none
        (DIR / f"{folder}.part" / folder).rename(DIR / folder)
        (DIR / f"{folder}.part").rmdir()
        archive.unlink()

    todo = [folder for folder in ARCHIVES if not (DIR / folder).is_dir()]
    if not todo:
        return DIR
    try:
        from huggingface_hub import snapshot_download

        patterns = [MIRRORED[folder] for folder in todo]
        mirror = Path(
            snapshot_download(
                MIRROR,
                repo_type="dataset",
                revision=MIRROR_REVISION,
                allow_patterns=patterns,
                local_dir=DIR / ".mirror",
            )
        )
        for folder in todo:  # flat, as MPI's zips unpack
            part = DIR / f"{folder}.part"
            part.mkdir(parents=True, exist_ok=True)
            for path in mirror.glob(MIRRORED[folder]):
                path.rename(part / path.name)
            part.rename(DIR / folder)
        shutil.rmtree(mirror)
    except Exception as error:
        if not os.environ.get("GRAB_USERNAME"):
            raise
        warnings.warn(f"GRAB mirror failed ({error!r}); downloading from MPI", stacklevel=2)
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(fetch, todo))
    return DIR


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its sequences, `<subject>/<sequence>`, every one with an object.

    >>> clip_names()[0]  # doctest: +SKIP
    's1/airplane_fly_1'
    """
    return sorted(f"{p.parent.name}/{p.stem}" for p in data_dir().glob("s*/*.npz"))


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """The smplx layer at 120 fps (every 4th frame), flat hand mean, each subject's own template; right hands only."""
    if side == "left":
        raise ValueError(f"grab {clip}: the left hand is not read yet")
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    spec = mano_spec(side, device)
    hand = np.load(data_dir() / f"{clip}.npz", allow_pickle=True)[f"{side[0]}hand"].item()["params"]
    pose = np.concatenate([hand["global_orient"][::4, None], hand["fullpose"][::4].reshape(-1, 15, 3)], axis=1)
    transl, betas, valid = hand["transl"][::4], np.zeros(10), np.ones(len(pose), bool)
    template = f"{clip.split('/', 1)[0]}_{side[0]}hand.ply"
    mesh = trimesh.load(data_dir() / "subject_meshes" / template, process=False)
    v_template = np.asarray(mesh.vertices, np.float32)  # MANO's topology, not a betas shape
    spec = BodyModelSpecTensors(dataclasses.replace(spec.spec, v_template=v_template), device=device)
    if objects:  # GRAB's object model multiplies row vectors by `R`, so its rotation is `R`'s transpose
        sequence = np.load(data_dir() / f"{clip}.npz", allow_pickle=True)
        params = sequence["object"].item()["params"]
        R_world_object = np.swapaxes(axis_angle_to_matrix(params["global_orient"][::4]), -1, -2)
        mesh = trimesh.load_mesh(data_dir() / "object_meshes" / f"{sequence['obj_name']}.ply")
        tracks.append((mesh, rot_tl_to_tf_mat(R_world_object, params["transl"][::4])))
    return mano_hand("grab", clip, side, device, pose, betas, transl, valid, tracks, spec)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "grab", clip, device, objects, side)
