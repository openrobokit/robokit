"""Test the MANO loaders and adapters in `robokit.smplx`, including Warp and Torch parity."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch
import warp as wp

from robokit.smplx import (
    MANO_NUM_JOINTS,
    BodyModelSpecTensors,
    BodyModelState,
    body_lbs_torch,
    body_lbs_warp,
    load_mano,
)


pytestmark = pytest.mark.torch


# Use explicitly supplied original models when requested, otherwise local NPZ fixtures. No downloads.
_MODEL_DIR = (
    Path(os.environ["ROBOKIT_BODY_MODELS"]).expanduser() / "mano"
    if os.environ.get("ROBOKIT_BODY_MODELS")
    else Path(__file__).resolve().parents[1] / "fixtures"
)
_SIDES: List[str] = ["right", "left"]
_DEVICE: str = "cuda:0" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class _Check:
    """Shape coefficients the cases use, and the vertex and landmark tolerances."""

    num_betas: int = 10
    atol_vert: float = 1e-5
    atol_lmk: float = 1e-5


_CHECK = _Check()


def _state_from_arrays(pose: np.ndarray, betas: np.ndarray, transl: np.ndarray, device: str) -> BodyModelState:
    del device  # numpy state is backend-agnostic; Warp consumer picks the device at launch time
    return BodyModelState(betas=betas, full_pose_aa=pose, transl=transl)


class TestManoEngineParity:
    @pytest.fixture(scope="class")
    def cases(self) -> List[Dict[str, np.ndarray]]:
        """Four representative cases: zero / shape-only / pose-only / all-on."""
        rng = np.random.default_rng(20260414)
        B = 3
        zero_pose = np.zeros((B, MANO_NUM_JOINTS, 3), dtype=np.float32)
        zero_betas = np.zeros((B, _CHECK.num_betas), dtype=np.float32)
        zero_transl = np.zeros((B, 3), dtype=np.float32)
        random_pose = rng.normal(0.0, 0.3, size=(B, MANO_NUM_JOINTS, 3)).astype(np.float32)
        random_betas = rng.uniform(-1.5, 1.5, size=(B, _CHECK.num_betas)).astype(np.float32)
        random_transl = rng.normal(0.0, 0.2, size=(B, 3)).astype(np.float32)
        return [
            {"pose": zero_pose, "betas": zero_betas, "transl": zero_transl, "label": "zero"},
            {"pose": zero_pose, "betas": random_betas, "transl": zero_transl, "label": "shape_only"},
            {"pose": random_pose, "betas": zero_betas, "transl": zero_transl, "label": "pose_only"},
            {"pose": random_pose, "betas": random_betas, "transl": random_transl, "label": "all"},
        ]

    @pytest.fixture(scope="class", autouse=True)
    def _init_warp(self):
        wp.init()

    @pytest.mark.parametrize("side", _SIDES)
    def test_warp_vs_torch(self, side: str, cases: List[Dict[str, np.ndarray]]):
        spec = load_mano(_MODEL_DIR / f"MANO_{side.upper()}.npz", side=side)
        spec_tensors = BodyModelSpecTensors(spec=spec, device=_DEVICE)
        for case in cases:
            state_gpu = _state_from_arrays(case["pose"], case["betas"], case["transl"], _DEVICE)
            state_cpu = _state_from_arrays(case["pose"], case["betas"], case["transl"], "cpu")
            warp_out = body_lbs_warp(spec_tensors, state_gpu, return_landmarks=True)
            ref = body_lbs_torch(spec, state_cpu)

            label = f"{side}/{case['label']}"
            v_err = float(np.abs(warp_out["vertices"].numpy() - ref["vertices"].numpy()).max())
            j_err = float(np.abs(warp_out["T_world_joint"].numpy()[..., :3] - ref["joints"].numpy()).max())
            l_err = float(np.abs(warp_out["landmarks"].numpy() - ref["landmarks"].numpy()).max())
            assert v_err < _CHECK.atol_vert, f"[{label}] vertices err {v_err:.3e}"
            assert j_err < _CHECK.atol_vert, f"[{label}] joints err {j_err:.3e}"
            assert l_err < _CHECK.atol_lmk, f"[{label}] landmarks err {l_err:.3e}"
