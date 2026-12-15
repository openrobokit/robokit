"""Regression tests for the named online hand-retargeting pipeline."""

from pathlib import Path

import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.helpers.hand_retargeting.config import (
    HandRetargeterOnlineConfig,
    HandSpec,
)
from robokit.helpers.hand_retargeting.online import HandRetargeterOnline
from robokit.lie.se3 import se3_identity
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.opt.sampler import RobertsSamplerConfig
from robokit.robo import Robot
from robokit.robo.robot_spec import RobotSpec
from robokit.utils.ee_coord_utils import MANO_RIGHT_HAND_COORD_SPEC


_GOLDEN = Path(__file__).resolve().parents[2] / "fixtures" / "hand_retargeting_golden.npz"
_URDF = _GOLDEN.parent / "shadow_hand_right.urdf"
_SPEC = HandSpec(
    floating_base=True,
    target_names=(
        "middle_tip",
        "root",
        "thumb_tip",
        "index_base",
        "index_tip",
        "little_middle",
        "little_tip",
        "ring_middle",
        "ring_tip",
        "index_middle",
        "index_distal",
    ),
    target_link_names={"root": "palm", "middle_tip": "mftip"},
    target_chains=(
        ("thumb_tip",),
        ("index_base", "index_middle", "index_distal", "index_tip"),
        ("middle_tip",),
        ("ring_middle", "ring_tip"),
        ("little_middle", "little_tip"),
    ),
    root_target_name="root",
    contact_target_names=("thumb_tip", "index_tip"),
    root_link_coord_spec=MANO_RIGHT_HAND_COORD_SPEC,
)
_PINCH = ("thtip", "fftip", "thumb_tip", "index_tip")
_CONFIG = HandRetargeterOnlineConfig(
    pinch_correspondences=(_PINCH,),
    target_ema_alpha=0.6,
    output_ema_alpha=0.5,
    base_init_sample_range=(0.02, 0.02, 0.0),
    pinch_threshold=0.02,
    solver=PopulationSolverConfig(
        stages=[Stage(2, optimizer=LMOptimizerConfig(lm_lambda=0.2))], cuda_graph_mode="none"
    ),
    sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, seed=17, scale=0.04),
)
_CONFIG.term("positions").weight = {"root": 2.0, "middle_tip": 2.0}
_CONFIG.term("vectors").weight = {
    ("palm", "thtip", "root", "thumb_tip"): 1.5,
    ("palm", "fftip", "root", "index_tip"): 1.5,
    _PINCH: 1.5,
}
_CONFIG.term("directions").weight = {
    ("ffproximal", "ffmiddle", "index_base", "index_middle"): 1.0,
    ("ffmiddle", "ffdistal", "index_middle", "index_distal"): 1.0,
}
_CONFIG.term("smoothness").weight = 0.02
_CONFIG.term("rest").weight = 0.01


class TestHandRetargeterOnlineRedesign:
    """Protect streaming behavior without assuming a 21-point topology."""

    def test_irregular_stream_matches_golden(self) -> None:
        """Match streaming EMA, pinch hysteresis, and reset on 11 named points."""
        robot = Robot(RobotSpec.parse(_URDF, load_meshes=False, mesh_dir=None))
        helper = HandRetargeterOnline(_CONFIG, robot, _SPEC, device="cpu")
        helper.warmup(1)
        with np.load(_GOLDEN) as golden:
            points = golden["input_online_targets"]
            expected = np.concatenate([golden["output_online_stream_base"], golden["output_online_stream_q"]], axis=-1)
            expected_reset = np.concatenate(
                [golden["output_online_reset_base"], golden["output_online_reset_q"]], axis=-1
            )

        actual = np.concatenate([helper.solve_numpy(frame) for frame in points])
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        helper.reset()
        np.testing.assert_allclose(helper.solve_numpy(points[0])[0], expected_reset, rtol=2e-5, atol=2e-5)

    def test_batch_and_caller_output(self) -> None:
        """Write two independent streams into a caller-owned Warp buffer."""
        robot = Robot(RobotSpec.parse(_URDF, load_meshes=False, mesh_dir=None))
        config = HandRetargeterOnlineConfig(
            **{
                **_CONFIG.__dict__,
                "output_ema_alpha": 1.0,
                "solver": PopulationSolverConfig(
                    stages=[Stage(0, optimizer=LMOptimizerConfig(lm_lambda=0.2))], cuda_graph_mode="none"
                ),
            }
        )
        helper = HandRetargeterOnline(config, robot, _SPEC, device="cpu")
        with pytest.raises(RuntimeError, match="call warmup"):
            helper.solve(wp.zeros((2, len(_SPEC.target_names), 3), dtype=wp.float32, device="cpu"))
        helper.warmup(2)
        assert all(updater.config.early_stopping_interval == 0 for updater in helper._solver._optimizers)
        with np.load(_GOLDEN) as golden:
            points = np.ascontiguousarray(golden["input_online_batch_targets"])
            expected = np.concatenate([golden["output_online_batch_base"], golden["output_online_batch_q"]], axis=-1)
        points_wp = wp.from_numpy(points, dtype=wp.float32, device="cpu")
        out = wp.empty(expected.shape, dtype=float, device="cpu")
        assert helper.solve(points_wp, out=out) is out
        np.testing.assert_allclose(out.numpy(), expected, rtol=2e-5, atol=2e-5)
        bad_init = robot.state(
            q=wp.zeros((2, robot.spec.num_actuated_joints), dtype=wp.float32, device="cpu"),
            T_world_base=se3_identity((1,), "cpu"),
        )
        with pytest.raises(ValueError, match="init_state must match"):
            helper.solve(points_wp, init_state=bad_init)
        with pytest.raises(ValueError, match="state must match"):
            helper.compute_costs(bad_init)
        helper.warmup(1)
        assert helper.solve(points_wp[:1]).shape[0] == 1
