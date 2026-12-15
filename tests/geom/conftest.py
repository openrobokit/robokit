"""Geom fixtures: a device that holds NanoVDB volumes, and a private SDF disk cache."""

from pathlib import Path

import pytest
import warp as wp

from robokit.geom import sdf_volume


@pytest.fixture(scope="session")
def cpu_volumes() -> bool:
    """Whether this Warp allocates NanoVDB volumes on the CPU (newer releases do; older ones are CUDA-only)."""
    wp.init()
    try:
        wp.Volume.allocate([0, 0, 0], [1, 1, 1], 0.1, device="cpu")
    except RuntimeError:
        return False
    return True


@pytest.fixture(params=["cpu", "cuda:0"])
def volume_device(request: pytest.FixtureRequest, cpu_volumes: bool) -> str:
    """A device for `SdfVolume` tests: the CPU when this Warp supports it, and CUDA when present."""
    if request.param == "cpu" and not cpu_volumes:
        pytest.skip("this Warp allocates NanoVDB volumes on CUDA only")
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA required")
    return request.param


@pytest.fixture
def sdf_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the mesh SDF disk cache at a temporary folder, so no test writes to `~/.robokit`."""
    cache = tmp_path / "sdf_cache"
    monkeypatch.setattr(sdf_volume, "SDF_CACHE_DIR", cache)
    return cache
