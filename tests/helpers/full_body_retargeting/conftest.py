"""Full-body retargeting fixtures: a synthetic ParaHome capture of the stand-in SMPL-X body and a clip from it."""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import trimesh

from robokit.assets.datasets import parahome
from robokit.helpers.full_body_retargeting import FullBodyClip, datasets
from robokit.helpers.full_body_retargeting.clip import CONTACT_MANO_INDICES
from robokit.helpers.full_body_retargeting.datasets import NATIVE_MANO21, Interval, load_clip
from robokit.smplx import BodyModelSpecTensors
from tests.helpers.humanoid_retargeting.smplx_stub import build_smplx_spec, stub_layout


def _clear() -> None:
    """Forget cached meshes and sequences: each capture writes its own."""
    datasets.object_mesh.cache_clear()
    datasets._read.cache_clear()


def _capture(root: Path, patch: pytest.MonkeyPatch) -> Dict:
    """Write 90 ParaHome-style frames under `root` and serve their meshes and body model through `patch`."""
    import torch

    def translation(xyz: np.ndarray) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, 3] = xyz
        return matrix

    objects = root / "objects"
    objects.mkdir()
    meshes = {
        "cup": trimesh.creation.icosphere(subdivisions=3, radius=0.04),
        "table": trimesh.creation.box((1.0, 1.0, 0.05)),
        "drawer": trimesh.creation.box((0.2, 0.2, 0.2)),
        "lamp": trimesh.creation.box((0.1, 0.1, 0.1)),
        "vase": trimesh.creation.box((0.1, 0.1, 0.1)),
    }
    for name, mesh in meshes.items():
        mesh.export(objects / f"{name}.obj")
    patch.setattr(parahome, "mesh_dir", lambda: objects)
    patch.setattr(parahome, "data_root", lambda: root)
    _clear()

    # cup center 4 cm below the synthetic body's right index tip, in the unfloored native frame
    rest, landmarks = stub_layout()
    tip = landmarks["right_index"][1]
    cup_center = np.array([tip[0], 0.95 - tip[2], tip[1] - 0.95 - 0.04], np.float32)
    table_center = np.array([0.0, 2.0, 0.0], np.float32)
    table_vertices = np.asarray(meshes["table"].vertices, np.float32) + table_center
    vase_center = table_vertices[0] - np.asarray(meshes["vase"].vertices[0], np.float32)  # touches the left hand
    transforms = {}
    for f in range(90):
        frame = {"cup": translation(cup_center), "table": translation(table_center)}
        frame["drawer"] = translation(np.array([3.0, 0.01 * f, 0.0]))
        if f != 10:
            frame["lamp"] = translation(np.array([-3.0, 0.0, 0.0]))
        if f >= 80:
            frame["vase"] = translation(vase_center)
        if f == 5:
            del frame["cup"]
        transforms[f] = frame
    joints = np.full((90, 73, 3), 5.0, dtype=np.float32)
    slots = {side: np.asarray(NATIVE_MANO21[side])[list(CONTACT_MANO_INDICES)] for side in ("right", "left")}
    joints[:40, slots["right"]] = np.asarray(meshes["cup"].vertices, np.float32)[:10] + cup_center
    joints[50:, slots["left"]] = table_vertices[[0, 1, 2, 3, 4, 5, 6, 7, 0, 1]]

    seq = root / "seq" / "s1"
    seq.mkdir(parents=True)
    annotations = {"0 40": "pick up cup", "40 50": "too short", "50 90": "lean"}
    (seq / "text_annotation.json").write_text(json.dumps(annotations))
    (seq / "joint_positions.pkl").write_bytes(pickle.dumps(joints))
    (seq / "object_transformations.pkl").write_bytes(pickle.dumps(transforms))
    body = root / "smplx_seq" / "s1"
    body.mkdir(parents=True)
    pose = {
        "global_orient": torch.tensor([[np.pi / 2, 0.0, 0.0]] * 90),
        "body_pose": torch.zeros(90, 63),
        "hand_pose": torch.zeros(90, 90),
        "transl": torch.zeros(90, 3),
    }
    (body / "smplx_params.pkl").write_bytes(pickle.dumps({"gender": "male", "beta": torch.zeros(1, 10)}))
    (body / "smplx_pose.pkl").write_bytes(pickle.dumps(pose))

    models: List[Tuple[str, int, str]] = []

    def model_tensors(gender: str, num_betas: int, device: str) -> BodyModelSpecTensors:
        models.append((gender, num_betas, device))
        return BodyModelSpecTensors(spec=build_smplx_spec(gender, num_betas), device=device)

    patch.setattr(datasets, "_model_tensors", model_tensors)
    return {"root": str(root), "cup_center": cup_center, "models": models, "rest": rest}


@pytest.fixture
def capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dict:
    """The right hand holds a cup for 40 frames, then the left rests on a table by a vase seen only at the end."""
    yield _capture(tmp_path, monkeypatch)
    _clear()


@pytest.fixture(scope="session")
def cup_clip(tmp_path_factory: pytest.TempPathFactory) -> FullBodyClip:
    """The capture's 39-frame cup span with its room: the right hand grasps, the left is free."""
    with pytest.MonkeyPatch.context() as patch:
        _capture(tmp_path_factory.mktemp("parahome"), patch)
        clip = load_clip(Interval("parahome", "s1", 0, 40, "", {"right": "cup"}), "cpu", load_scene=True)
    _clear()
    return clip
