import numpy as np
import pytest

from robokit.robo import Robot


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch


class TestSpecTensors:
    def _test_field(self, robot: Robot, name: str, expected: np.ndarray, torch_dtype: "torch.dtype"):
        """Compare one spec field on Warp and torch against its NumPy source."""
        warp_value = getattr(robot.spec.get_tensors("cpu"), name).numpy().astype(np.float64)
        torch_value = getattr(robot.spec.get_tensors_torch("cpu"), name)
        assert torch_value.dtype == torch_dtype, name
        np.testing.assert_allclose(warp_value.reshape(expected.shape), expected, atol=1e-6, err_msg=name)
        np.testing.assert_allclose(torch_value.numpy().astype(np.float64), expected, atol=1e-6, err_msg=name)

    def test_warp_and_torch_tensors_mirror_the_spec(self, panda_robot: Robot):
        """Every shared field holds the spec's values, as int64 indices, bool masks or float32 on torch."""
        spec = panda_robot.spec
        assert spec.has_mimic_joints  # the gripper's second finger exercises the mimic fields
        fields = {
            "float": [
                "joint_twists",
                "joint_axes",
                "parent_joint_transforms",
                "parent_joint_transforms_matrix",
                "mimic_multipliers",
                "mimic_offsets",
                "joint_velocity_limits",
                "actuated_joint_velocity_limits",
                "joints_to_actuated_mapping",
                "zero_q",
                "midrange_q",
            ],
            "long": [
                "joint_types",
                "actuated_joint_indices",
                "parent_joint_indices",
                "mimic_actuated_joint_indices",
                "link_parent_joint_indices",
                "topological_order_joint_indices",
            ],
            "bool": ["link_ancestor_joints_mask"],
        }
        dtypes = {"float": torch.float32, "long": torch.int64, "bool": torch.bool}
        for kind, names in fields.items():
            for name in names:
                self._test_field(panda_robot, name, np.asarray(getattr(spec, name), dtype=np.float64), dtypes[kind])
        for name in ("joint_limits", "actuated_joint_limits"):
            self._test_field(panda_robot, name, getattr(spec, name), torch.float32)
