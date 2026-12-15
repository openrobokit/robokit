"""Humanoid retargeting fixtures: a synthetic SMPL-X body model behind the loaders' body-model directory."""

from pathlib import Path
from typing import List, Tuple

import pytest

from robokit.helpers.humanoid_retargeting.loaders import smplx as smplx_loader
from robokit.smplx import BodyModelSpec
from tests.helpers.humanoid_retargeting.smplx_stub import build_smplx_spec


@pytest.fixture
def stub_body_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Tuple[str, List[Tuple[str, str]]]:
    """Serve `build_smplx_spec` for any model under a fresh root; returns the root and the `(path, gender)` loads."""
    loads: List[Tuple[str, str]] = []

    def load(path: str, gender: str, num_betas: int = 10) -> BodyModelSpec:
        loads.append((path, gender))
        return build_smplx_spec(gender, num_betas)

    monkeypatch.setattr(smplx_loader, "load_smplx", load)
    return str(tmp_path / "body_models"), loads
