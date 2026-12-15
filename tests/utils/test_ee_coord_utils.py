from typing import List, Tuple

import numpy as np
import pytest

from robokit.utils.ee_coord_utils import (
    AXIS,
    GripperCoordinateSpec,
    MountCoordinateSpec,
    ee_coord_conversion,
)


_AXES: List[Tuple[AXIS, AXIS]] = [("x", "z"), ("y", "-z"), ("-x", "-y"), ("-y", "z"), ("z", "-x"), ("y", "z")]


class TestEECoordinates:
    def test_coord_conversion_return_tensors_pt_matches_np(self):
        torch = pytest.importorskip("torch")
        specs = [kind(a, b) for kind in (GripperCoordinateSpec, MountCoordinateSpec) for a, b in _AXES]
        for src in specs:
            for dst in specs:
                np_mat = ee_coord_conversion(src, dst)
                pt_mat = ee_coord_conversion(src, dst, return_tensors="pt")
                torch.testing.assert_close(pt_mat, torch.from_numpy(np_mat))

    def test_mount_points_propagate_without_affecting_rotation(self):
        point = (0.03, -0.02, 0.05)
        mount = MountCoordinateSpec("y", "-x", mount_point_xyz=point)
        gripper = GripperCoordinateSpec("x", "-z", mount_point_xyz=point)
        assert gripper.mount_spec.mount_point_xyz == point
        np.testing.assert_allclose(
            ee_coord_conversion(mount, gripper),
            ee_coord_conversion(MountCoordinateSpec("y", "-x"), GripperCoordinateSpec("x", "-z")),
        )

    @pytest.mark.parametrize("point", [(0.0, float("nan"), 0.0), (0.0, 0.0, float("inf"))])
    def test_mount_points_must_be_finite(self, point: Tuple[float, float, float]):
        for spec in (MountCoordinateSpec, GripperCoordinateSpec):
            with pytest.raises(ValueError, match="three finite coordinates"):
                spec("z", "x", mount_point_xyz=point)

    def test_axes_must_be_orthogonal(self):
        with pytest.raises(ValueError, match="orthogonal"):
            MountCoordinateSpec(outward_axis="x", right_axis="-x")
        with pytest.raises(ValueError, match="orthogonal"):
            GripperCoordinateSpec(outward_axis="z", opening_axis="-z")
