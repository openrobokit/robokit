"""ARCTIC bimanual manipulation of 11 articulated objects (MPI's license forbids redistribution): MPI's release zips."""

import os
import shutil
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from robokit.assets import ROBOKIT_HOME
from robokit.assets.datasets import Hand, Side, hand_clip, mano_hand, mano_spec, mpi_download, no_segments, no_table
from robokit.xform.numpy import axis_angle_to_matrix, rot_tl_to_tf_mat


UP = (0.0, 0.0, 1.0)  # its world's up
TABLE = True  # its objects rest on a table: a floor under them
AXIS = ((0.0, 0.0, 0.0), (0.0, 0.0, -0.1))  # two points on the axis its cover turns about: the base's -z, in its frame
STIFF = (0.9999, 0.9999, 0.001, 0.5, 2.0)  # a joint's friction impedance where DexRetargetBench holds a cover open
COVERS = {  # its upper limit (rad), the bottom's and top's masses (kg): ArtiGrasp's URDFs (zdchan/artigrasp@92fb307);
    # friction (N m), damping (N m s/rad) and friction impedance: DexRetargetBench v0.4's (none for box and scissors)
    "box": (3.142, 0.964, 0.127, 0.0, 0.0, None),
    "capsulemachine": (3.142, 1.048, 0.021, 0.001, 0.0005, None),
    "espressomachine": (1.5, 1.893, 0.013, 0.001, 0.05, None),
    "ketchup": (2.5, 0.570, 0.006, 0.004, 0.0002, (0.999, 0.999, 0.001, 0.5, 2.0)),
    "laptop": (3.142, 0.905, 0.151, 0.15, 0.01, STIFF),
    "microwave": (3.142, 2.341, 0.076, 0.002, 0.005, None),
    "mixer": (3.142, 0.590, 0.183, 0.03, 0.005, None),
    "notebook": (3.142, 0.767, 0.100, 0.005, 0.002, None),
    "phone": (3.142, 0.057, 0.040, 0.1, 0.002, STIFF),
    "waffleiron": (3.142, 1.068, 0.145, 0.03, 0.01, None),
}
segments = no_segments  # none of its own: each clip whole
TABLES = {  # DexRetargetBench v0.4's table under each of its tasks: its top's center (x, y, z) and size (x, y), m
    "s01/box_use_01": (-0.03, -0.14, 0.9527, 0.2, 0.2),
    "s01/espressomachine_use_02": (0.14, -0.09, 0.9500, 0.22, 0.22),
    "s01/ketchup_use_02": (0.01, -0.07, 0.9528, 0.2, 0.2),
    "s01/mixer_use_01": (-0.02, -0.09, 0.9512, 0.2, 0.2),
    "s04/microwave_use_02": (0.05, -0.14, 0.9557, 0.14, 0.18),
    "s04/waffleiron_use_02": (0.0075, -0.11, 0.9554, 0.12, 0.12),
    "s06/laptop_use_01_retake": (0.03, 0.0, 1.0615, 0.14, 0.18),
    "s07/capsulemachine_use_02": (0.045, -0.125, 0.9596, 0.16, 0.2),
    "s07/notebook_use_01": (0.05, -0.13, 0.9584, 0.12, 0.14),
    "s10/phone_use_01_retake": (0.05, -0.015, 0.9767, 0.17, 0.1),
}
DIR = ROBOKIT_HOME / "datasets" / "arctic"
MPI_URL = (
    "https://download.is.tue.mpg.de/download.php?domain=arctic&resume=1&sfile=arctic_release/"
    "c7216c3b205186106a1f8326ed7b948f838e4907e69b21c8b3c87bb69d87206e/v1_0/data/{}.zip"
)
# A third party's gated HF copy of MPI's zips (SHA-256 as in ARCTIC's checksum.json), tried first; not ours.
MIRROR, MIRROR_REVISION = "play0718/egoCDT", "769050bcd16d384528ad29f024932b310ef83cc8"


def data_dir() -> Path:
    """`ARCTIC_DIR` as is, else the `raw_seqs` and `meta` zips (320 MB), once: `MIRROR` if you have access, else MPI.

    >>> sorted(p.name for p in data_dir().iterdir())  # doctest: +SKIP
    ['meta', 'raw_seqs']
    """
    if os.environ.get("ARCTIC_DIR"):
        return Path(os.environ["ARCTIC_DIR"])
    todo = [name for name in ("raw_seqs", "meta") if not (DIR / name).is_dir()]
    if not todo:
        return DIR
    try:
        from huggingface_hub import snapshot_download

        patterns = [f"data/{name}.zip" for name in todo]
        mirror = snapshot_download(
            MIRROR, repo_type="dataset", revision=MIRROR_REVISION, allow_patterns=patterns, local_dir=DIR / ".mirror"
        )
        archives = {name: Path(mirror) / "data" / f"{name}.zip" for name in todo}
    except Exception as error:  # no access (it is gated) or gone: MPI, with your login
        shutil.rmtree(DIR / ".mirror", ignore_errors=True)
        warnings.warn(
            f"ARCTIC mirror failed ({error!r}; ask for access at hf.co/datasets/{MIRROR}); trying MPI", stacklevel=2
        )
        archives = {name: mpi_download(MPI_URL.format(name), "ARCTIC", DIR / f"{name}.zip") for name in todo}
    for name, archive in archives.items():
        part = DIR / f"{name}.part"  # a whole folder or none
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(part)
        inner = part / name if (part / name).is_dir() else part  # the zip's own top folder, if it has one
        inner.rename(DIR / name)
        archive.unlink()
        if part.exists():
            part.rmdir()
    shutil.rmtree(DIR / ".mirror", ignore_errors=True)
    return DIR


def clip_names(side: Side = "right", objects: bool = False) -> List[str]:
    """Its sequences, `<subject>/<sequence>`, each with both hands and its object's two parts.

    >>> clip_names()[0]  # doctest: +SKIP
    's01/box_grab_01'
    """
    root = data_dir() / "raw_seqs"
    return sorted(f"{p.parent.name}/{p.name[: -len('.mano.npy')]}" for p in root.glob("*/*.mano.npy"))


def _hand(clip: str, side: str, device: str, objects: bool) -> Hand:
    """The smplx layer."""
    tracks: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
    spec = mano_spec(side, device)
    hands_mean = np.asarray(spec.spec.metadata["hands_mean"], np.float32).reshape(15, 3)
    hand = np.load(data_dir() / "raw_seqs" / f"{clip}.mano.npy", allow_pickle=True).item()[side]
    pose = np.concatenate([hand["rot"][:, None], hand["pose"].reshape(-1, 15, 3) + hands_mean], axis=1)
    transl, betas, valid = hand["trans"], hand["shape"], np.ones(len(pose), bool)
    if objects:  # per frame: the lid's angle, the base's axis-angle and translation (mm); the lid turns about -z
        state = np.load(data_dir() / "raw_seqs" / f"{clip}.object.npy")
        T_world_base = rot_tl_to_tf_mat(axis_angle_to_matrix(state[:, 1:4]), state[:, 4:] / 1000)
        T_base_lid = rot_tl_to_tf_mat(axis_angle_to_matrix(state[:, :1] * [0, 0, -1]))
        folder = data_dir() / "meta" / "object_vtemplates" / clip.split("/")[1].split("_", 1)[0]
        for part, T_world_part in (("bottom", T_world_base), ("top", T_world_base @ T_base_lid)):
            tracks.append((trimesh.load_mesh(folder / f"{part}.obj").apply_scale(1e-3), T_world_part))
    return mano_hand("arctic", clip, side, device, pose, betas, transl, valid, tracks, spec)


def load_clip(
    clip: str, device: str = "cuda:0", objects: bool = False, side: Side = "right"
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[trimesh.Trimesh, np.ndarray]]]:
    """One clip's hands and objects at 30 fps, as `robokit.assets.datasets.hand_clip` returns them.

    >>> hands, objects = load_clip(clip_names()[0], objects=True)  # doctest: +SKIP
    """
    return hand_clip(_hand, "arctic", clip, device, objects, side)


def table(clip: str) -> Optional[Dict[str, Any]]:
    """Its table as DexRetargetBench sets it: a 2 cm box (`pos`, half `size`), a `floor` 0.75 m under its top; or none.

    >>> table("s06/laptop_use_01_retake")["floor"]
    0.3115
    """
    if clip not in TABLES:
        return no_table(clip)
    x, y, top, sx, sy = TABLES[clip]
    return {"pos": (x, y, top - 0.01), "size": (sx / 2, sy / 2, 0.01), "floor": round(top - 0.75, 4)}


def articulation(clip: str, tracks: List[Tuple[trimesh.Trimesh, np.ndarray]]) -> List[Dict[str, Any]]:
    """Each clip's one articulated object: its cover (part 1) turns on its base (part 0) about `AXIS`, as `COVERS` sets.

    >>> joint = articulation("s01/ketchup_use_02", [])[0]
    >>> joint["range"], joint["mass"], joint["friction"]
    ((0.0, 2.5), (0.57, 0.006), 0.004)
    """
    upper, bottom, top, friction, damping, impedance = COVERS.get(
        clip.split("/")[1].split("_", maxsplit=1)[0], (np.pi, None, None, 0.0, 0.0, None)
    )
    return [{"base": 0, "part": 1, "points": np.array(AXIS), "rest": np.array([0.0, 0, 0, 1, 0, 0, 0]),
             "range": (0.0, upper), "friction": friction, "damping": damping, "impedance": impedance,
             "mass": None if bottom is None else (bottom, top)}]  # fmt: skip
