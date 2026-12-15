import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.floor_cost import FloorCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7
from tests.opt.test_fused import fused_matches_unfused


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def _points(robot: Robot) -> dict:
    """Random points near a few links: the base's, a fixed link's and moving ones'."""
    rng = np.random.default_rng(1)
    names = ("pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link", "right_wrist_yaw_link")
    return {name: rng.uniform(-0.06, 0.06, (8, 3)) for name in names if name in robot.spec.link_names}


def _hold(term: FloorCost, robot: Robot, anchor: np.ndarray) -> FloorCost:
    """The ankles as feet, the right one down, each instance's held at `anchor` `(instances, 2, 3)` (z its share)."""
    feet = [robot.spec.link_names.index(name) for name in FEET]
    first = np.asarray(term.link.numpy())[np.asarray(term.start.numpy(), dtype=np.int64)[:-1]]  # each body's first link
    dev = term.device
    body = [int(np.flatnonzero(first == foot)[0]) for foot in feet]
    of = np.full(term.num_groups, -1, np.int32)
    of[body] = [0, 1]
    term.contact = wp.array([[0, 1]], dtype=wp.int32, device=dev)
    term.contact_of = wp.array(of, dtype=wp.int32, device=dev)
    term.contact_rows = wp.zeros(len(anchor), dtype=wp.int32, device=dev)
    term.foot_link = wp.array(feet, dtype=wp.int32, device=dev)
    term.anchor = wp.array(anchor.astype(np.float32), dtype=wp.vec3, device=dev)
    return term


class TestFloorCost:
    """FloorCost's rows: the analytic Jacobian, and the fused sums against the unfused."""

    @pytest.mark.parametrize("held", [False, pytest.param(True, marks=pytest.mark.regression("#836"))])
    def test_jacobian(self, g1_robot, held: bool):
        robot = g1_robot
        rng = np.random.default_rng(0)
        q = (robot.spec.midrange_q + 0.3 * rng.normal(size=robot.spec.num_actuated_joints)).astype(np.float32)
        wxyz = np.array([0.96, 0.1, 0.2, 0.15])
        base = wp.array([np.r_[0.0, 0.0, 0.7, wxyz / np.linalg.norm(wxyz)]], dtype=wp_vec7)
        term = FloorCost(robot, _points(robot), weight=50.0, height=0.5, hold_weight=20.0, device=base.device)
        feet = robot.forward_kinematics_numpy(q, base.numpy()[0])[[robot.spec.link_names.index(n) for n in FEET], :2]
        anchor = np.c_[feet + np.array([[0.03, -0.02], [-0.02, 0.03]]), [1.0, 0.5]]  # near the feet, the right one half
        term = _hold(term, robot, anchor[None]) if held else term

        def values(q: np.ndarray) -> VarValues:
            return VarValues({VarKey.ROBOT: robot.state(q=wp.array(q[None], dtype=wp.float32), T_world_base=base)})

        residual = term.compute_weighted_residual(values(q)).numpy()[0]
        assert (residual > 0).any()  # some bodies under the floor, some above
        assert (residual == 0).any()
        # (its argmin defeats autodiff: central differences, joint by joint)
        steps = 1e-3 * np.eye(len(q), dtype=np.float32)
        numeric = [term.compute_weighted_residual(values(q + d)).numpy()[0] for d in (*steps, *-steps)]
        numeric = (np.stack(numeric[: len(q)], 1) - np.stack(numeric[len(q) :], 1)) / 2e-3
        analytic = term.compute_weighted_jacobian_analytic(values(q)).numpy()[0, :, 6:]
        np.testing.assert_allclose(analytic, numeric, atol=5e-3)

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the fused optimizers run on CUDA")
    @pytest.mark.parametrize("held", [False, True])
    def test_matches_unfused(self, held: bool):
        def terms(robot: Robot, links: list, targets: wp.array) -> list:
            floor = FloorCost(robot, _points(robot), weight=30.0, height=0.4, hold_weight=20.0, device=targets.device)
            anchor = np.zeros((len(targets), 2, 3))
            anchor[:, 0] = np.c_[targets.numpy()[:, 1, :2], np.ones(len(targets))]  # the left ankle at its target
            return [PositionCost(robot, links, targets, weight=10.0), _hold(floor, robot, anchor) if held else floor]

        fused_matches_unfused("g1", terms, lm_lambda=1.0 if held else 1e-2)  # (held: nearly singular at 1e-2)

    @pytest.mark.parametrize("held", [False, True])
    def test_cpu_matches_unfused(self, held: bool):
        with wp.ScopedDevice("cpu"):  # a problem a thread: fused LM's rows as LMOptimizer's
            self.test_matches_unfused(held)
