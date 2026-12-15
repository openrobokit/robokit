"""G1 platform traversal's depth observation."""

from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from robokit.tasks.locomotion.g1_terrain import terrain_depth  # noqa: E402


class TestG1Terrain:
    @pytest.mark.regression("#647")
    def test_depth_misses_read_zero(self):
        """Pixels that hit nothing (the sky, once the robot tips) read 0, as a RealSense's, not `inf`."""
        camera = SimpleNamespace(render=lambda: None, depth=torch.tensor([[[1.5, torch.inf]]]))
        depth = terrain_depth(SimpleNamespace(cameras={"depth": camera}))  # pyright: ignore[reportArgumentType]
        torch.testing.assert_close(depth, torch.tensor([[[1.5, 0.0]]]))
