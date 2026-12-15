"""Test DexYCB loading, MANO geometry and fingertip contacts on a tiny synthetic capture index."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import trimesh

from robokit.helpers.hand_retargeting import dexycb_utils
from robokit.helpers.hand_retargeting.dexycb_utils import (
    compute_world_hand_geometry,
    load_dexycb_grasp,
)


_MANO_ROOT = Path(__file__).resolve().parents[2] / "fixtures"


def _rot_z(angle: float) -> np.ndarray:
    """The rotation by `angle` about z."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@pytest.fixture(scope="module")
def dexycb_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two right captures and one left, four frames each with frame 1 missing, a box held at the fingertips."""
    root = tmp_path_factory.mktemp("dexycb")
    rng = np.random.default_rng(0)
    R_camera_world = _rot_z(0.5) @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    extrinsics = np.concatenate([R_camera_world, [[0.1], [-0.2], [0.8]]], axis=1)
    (root / "models" / "box").mkdir(parents=True)
    trimesh.creation.box((0.08, 0.06, 0.1)).export(root / "models" / "box" / "textured_simple.ply")
    poses, captures, betas = {}, [], {}
    for name, side in (("cap_r0", "right"), ("cap_r1", "right"), ("cap_l0", "left")):
        betas[side] = rng.normal(0.0, 0.5, 10).tolist()
        pose_m = np.zeros((4, 1, 51), dtype=np.float32)
        pose_m[:, 0, 2] = [0.3, 0.0, -0.4, 0.8]  # wrist turns about the camera's z
        pose_m[:, 0, 3:48] = rng.normal(0.0, 0.5, (4, 45))
        pose_m[:, 0, 48:] = [0.0, 0.05, 0.6]
        pose_m[1] = 0.0
        _, keypoints, _ = compute_world_hand_geometry(
            pose_m[:, 0], np.array(betas[side]), np.eye(4), _MANO_ROOT, side == "right", device="cpu"
        )
        pose_y = np.zeros((4, 2, 7), dtype=np.float32)
        pose_y[:, 1, 2:4] = 2.0 * np.array([np.sin(0.35), np.cos(0.35)])  # 0.7 rad about z, xyzw, not unit
        pose_y[:, 1, 4:] = keypoints[:, [4, 8, 12, 16, 20]].mean(axis=1)
        poses[f"{name}_pose_m"], poses[f"{name}_pose_y"] = pose_m, pose_y
        captures.append(
            {
                "id": name,
                "extrinsics": "ext0",
                "ycb_grasp_ind": 1,
                "grasp_object_mesh": "models/box/textured_simple.ply",
                "mano_sides": [side],
                "mano_calib": [f"subject_{side}"],
                "pose_keys": {"pose_m": f"{name}_pose_m", "pose_y": f"{name}_pose_y"},
            }
        )
    calibration = {
        "extrinsics": {"ext0": {"extrinsics": {"apriltag": extrinsics.ravel().tolist()}}},
        "mano": {f"subject_{side}": {"betas": value} for side, value in betas.items()},
    }
    (root / "index.json").write_text(json.dumps({"captures": captures, "calibration": calibration}))
    np.savez(root / "poses.npz", **poses)
    return root


@pytest.fixture
def dexycb_assets(dexycb_dir: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the DexYCB dataset module (which downloads on import) and the MANO folder at the local fixtures."""
    from robokit.assets import datasets
    from robokit.assets.body_models import mano

    module = types.ModuleType("robokit.assets.datasets.dexycb")
    module.DIR = dexycb_dir
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(datasets, "dexycb", module, raising=False)
    monkeypatch.setattr(mano, "DIR", _MANO_ROOT)


@pytest.mark.usefixtures("dexycb_assets")
class TestDexycbAssetEntryPoints:
    def test_load_grasp_shares_mesh_cache(self):
        """`load_dexycb_grasp` reads the dataset folder and loads each object mesh once per shared cache."""
        cache = {}
        first = load_dexycb_grasp(0, device="cpu", mesh_cache=cache)
        second = load_dexycb_grasp(1, device="cpu", mesh_cache=cache)
        assert second["object_mesh"] is first["object_mesh"]
        assert list(cache) == [first["object_mesh_path"]]
        left = load_dexycb_grasp(0, is_right=False, device="cpu")
        assert left["capture_name"] == "cap_l0"
        np.testing.assert_allclose(left["object_mesh"].extents, [0.08, 0.06, 0.1])

    def test_main_writes_contacts(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
        """The CLI writes one points and mask array per capture to `--out`."""
        out = tmp_path / "contacts.npz"
        monkeypatch.setattr(sys, "argv", ["dexycb_utils", "--out", str(out), "--limit", "1"])
        dexycb_utils.main()
        assert "2 captures" in capsys.readouterr().out
        with np.load(out) as data:
            assert sorted(data) == ["cap_l0_mask", "cap_l0_points", "cap_r0_mask", "cap_r0_points"]
            assert data["cap_l0_mask"].shape == (4, 5)
