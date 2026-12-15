from enum import Enum

import numpy as np
import pytest
import warp as wp

from robokit.costs import FrameCost
from robokit.costs.cost import VarKey
from robokit.lie.se3 import SE3Var, se3_identity
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import wp_vec6, wp_vec7


class Key(Enum):
    EE_POSE = 0
    POSE = 1
    POSE_A = 2
    POSE_B = 3


# --- The `Var` contract of the standalone SE(3) variable --------------------
_TWIST_TRANSLATION_ONLY = np.array([[0.1, 0.4, -0.2, 0.0, 0.0, 0.0]], dtype=np.float32)
_TWIST_WITH_ROTATION = np.array([[0.1, 0.4, -0.2, 0.3, -0.5, 0.2]], dtype=np.float32)


class TestSE3Var:
    """Test the standalone SE(3) Var interface used by HEC, beyond the VarValues wrapper."""

    def test_integrate_out_writes_in_place(self):
        # solvers capture CUDA graphs around integrate(out=...), so it must not reallocate
        var = SE3Var(se3_identity(2))
        out = SE3Var(se3_identity(2))
        out_ptr = out.xyz_wxyz.ptr
        velocity = np.zeros((2, 6), dtype=np.float32)
        velocity[:, 0] = 0.5
        returned = var.integrate(wp.from_numpy(velocity, dtype=wp.float32), out=out)

        assert returned is out
        assert out.xyz_wxyz.ptr == out_ptr
        assert np.allclose(out.xyz_wxyz.numpy()[:, 0], 0.5, atol=1e-4)
        assert np.allclose(var.xyz_wxyz.numpy()[:, 0], 0.0)

    @pytest.mark.parametrize("velocity_np", [_TWIST_TRANSLATION_ONLY, _TWIST_WITH_ROTATION])
    def test_integrate_agrees_across_velocity_dtypes(self, velocity_np: np.ndarray):
        # float32 [N, 6] goes through a conversion kernel, wp_vec6 goes straight to se3_exp
        from_float32 = SE3Var(se3_identity(1)).integrate(wp.from_numpy(velocity_np, dtype=wp.float32))
        from_vec6 = SE3Var(se3_identity(1)).integrate(wp.from_numpy(velocity_np, dtype=wp_vec6))

        assert np.allclose(from_float32.xyz_wxyz.numpy(), from_vec6.xyz_wxyz.numpy(), atol=1e-6)
        # from identity a rotation-free twist integrates to exactly its linear part
        if not velocity_np[0, 3:].any():
            assert np.allclose(from_vec6.xyz_wxyz.numpy()[0, :3], velocity_np[0, :3], atol=1e-4)

    def test_accept_copies_only_masked_rows(self):
        current = SE3Var(wp.from_numpy(_xyz_rows([1.0, 2.0]), dtype=wp_vec7))
        proposed = SE3Var(wp.from_numpy(_xyz_rows([9.0, 8.0]), dtype=wp_vec7))
        returned = current.accept(wp.from_numpy(np.array([0, 1], dtype=np.int32)), proposed)

        assert returned is current
        assert np.allclose(current.xyz_wxyz.numpy()[:, 0], [1.0, 8.0])

    def test_gather_into_preallocated_dest(self):
        var = SE3Var(wp.from_numpy(_xyz_rows([1.0, 2.0, 3.0]), dtype=wp_vec7))
        dest = SE3Var(se3_identity(2))
        dest_ptr = dest.xyz_wxyz.ptr
        gathered = var.gather(wp.from_numpy(np.array([2, 0], dtype=np.int32)), dest)

        assert dest.xyz_wxyz.ptr == dest_ptr
        assert np.allclose(gathered.xyz_wxyz.numpy()[:, 0], [3.0, 1.0])
        assert np.allclose(dest.xyz_wxyz.numpy()[:, 0], [3.0, 1.0])

    def test_integrate_rejects_weight_decay(self):
        with pytest.raises(ValueError, match="does not support weight decay"):
            SE3Var(se3_identity(1)).integrate(wp.zeros((1, 6), dtype=wp.float32), weight_decay=0.1)


def _xyz_rows(x_values) -> np.ndarray:
    """Identity-rotation poses at x = each value, as an [N, 7] float32 array."""
    rows = np.tile(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(x_values), 1))
    rows[:, 0] = x_values
    return rows


# --- Backward compatibility: IK with VarValues wrapper ---------------------
class TestVarValuesOptimization:
    # --- regression: an explicitly named single variable remains unchanged -----
    def test_var_values_cost_equivalence(self, ur10_robot):
        robot = ur10_robot
        target_np = np.array([[[0.5, 0.3, 0.4, 1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        T_world_target = wp.from_numpy(target_np, dtype=wp_vec7)

        frame_index = robot.link_names.index("ee_link")

        frame_term = FrameCost(
            robot=robot,
            frame_index=frame_index,
            T_world_target=T_world_target,
            position_weight=1.0,
            orientation_weight=1.0,
        )

        state = robot.state(q=wp.from_numpy(robot.spec.zero_q, dtype=wp.float32))
        vals = VarValues.from_var(state, VarKey.ROBOT)
        config_wrapped = LMOptimizerConfig(max_iter=50)
        opt_wrapped = LMOptimizer(terms=[frame_term], config=config_wrapped)
        result, _ = opt_wrapped.solve(vals)

        assert result is vals
        assert result.get(VarKey.ROBOT) is state
