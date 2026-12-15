"""Test the SMPL-X loader, the AMASS and DexYCB adapters, and Warp-Torch parity beyond the MANO cases."""

from pathlib import Path

import numpy as np
import pytest

from robokit.smplx import (
    MANOPTH_KEYPOINT_PERMUTATION,
    BodyModelSpecTensors,
    body_lbs_warp,
    from_dexycb_pose,
    load_mano,
)


_MANO_RIGHT = Path(__file__).resolve().parents[1] / "fixtures" / "MANO_RIGHT.npz"


@pytest.mark.torch
class TestManoForwardPcaMm:
    @pytest.mark.parametrize("flat_hand_mean", [False, True])
    def test_matches_dexycb_adapter(self, flat_hand_mean: bool):
        """The manopth-style forward equals `from_dexycb_pose` + Warp LBS, in mm and OpenPose order."""
        import torch

        from robokit.smplx import mano_forward_pca_mm

        spec = load_mano(_MANO_RIGHT, side="right")
        rng = np.random.default_rng(6)
        pose_m = rng.normal(0.0, 0.3, (2, 51)).astype(np.float32)
        betas = rng.normal(0.0, 1.0, (2, 10)).astype(np.float32)
        vertices_mm, joints_mm = mano_forward_pca_mm(
            spec,
            torch.from_numpy(pose_m[:, :48]),
            torch.from_numpy(betas),
            torch.from_numpy(pose_m[:, 48:]),
            flat_hand_mean=flat_hand_mean,
        )
        state = from_dexycb_pose(pose_m, betas, spec, flat_hand_mean=flat_hand_mean)
        out = body_lbs_warp(BodyModelSpecTensors(spec=spec, device="cpu"), state)
        native = np.concatenate([out["T_world_joint"].numpy()[..., :3], out["landmarks"].numpy()], axis=1)
        torch.testing.assert_close(vertices_mm, torch.from_numpy(out["vertices"].numpy() * 1000.0), atol=1e-2, rtol=0)
        expected = torch.from_numpy(native[:, MANOPTH_KEYPOINT_PERMUTATION] * 1000.0)
        torch.testing.assert_close(joints_mm, expected, atol=1e-2, rtol=0)
        assert joints_mm.shape == (2, 21, 3)
