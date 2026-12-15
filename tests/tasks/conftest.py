"""Rotate reads its GitHub assets from tests/fixtures/hub/sharpa_rl_unilab, so no task test downloads them."""

from pathlib import Path

import pytest


_SHARPA = Path(__file__).resolve().parents[1] / "fixtures" / "hub" / "sharpa_rl_unilab"


@pytest.fixture(autouse=True)
def sharpa_fixtures(monkeypatch: pytest.MonkeyPatch):
    """Point `Spec.fetch` at the mesh-free scenes and the grasp caches' first rows."""
    rotate = pytest.importorskip("robokit.tasks.dex.rotate")
    monkeypatch.setattr(rotate.Spec, "fetch", lambda self, rel: _SHARPA / rel)
