"""Test the hand retargeters' input checks, named joint defaults, target scales and task registries."""

import numpy as np
import pytest
import warp as wp

from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.helpers.hand_retargeting.config import (
    HandRetargeterOnlineConfig,
    HandSpec,
    HandTrajectoryConfig,
)
from robokit.helpers.hand_retargeting.presets._common import contact_config
from robokit.helpers.hand_retargeting.trajectory import HandTrajectoryRetargeter
from robokit.lie.se3 import se3_identity
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.robo import Robot
from robokit.utils.ee_coord_utils import MANO_RIGHT_HAND_COORD_SPEC


_SPEC = HandSpec(
    floating_base=True,
    target_names=("root", "thumb_tip", "index_middle", "index_tip"),
    target_link_names={"root": "palm", "thumb_tip": "thtip", "index_middle": "ffmiddle", "index_tip": "fftip"},
    target_chains=(("thumb_tip",), ("index_middle", "index_tip")),
    root_target_name="root",
    contact_target_names=("thumb_tip", "index_tip"),
    root_link_coord_spec=MANO_RIGHT_HAND_COORD_SPEC,
)
_LM = LMOptimizerConfig(linear_solver="cg", max_iter=0, lm_lambda=0.5, cuda_graph_mode="none")


class TestTrajectoryRetargeterContracts:
    def test_rejects_bad_shapes_and_order(self, shadow_hand_robot: Robot):
        """Warmup comes first, and every buffer must match the warmed `(batch, frames)` shape."""
        helper = HandTrajectoryRetargeter(HandTrajectoryConfig(solver=_LM), shadow_hand_robot, _SPEC, device="cpu")
        dofs = shadow_hand_robot.spec.num_actuated_joints
        points = wp.zeros((2, 4, 4, 3), dtype=wp.float32, device="cpu")
        quats = wp.from_numpy(np.tile([1.0, 0.0, 0.0, 0.0], (2, 4, 1)), dtype=wp.float32, device="cpu")
        with pytest.raises(RuntimeError, match="call warmup"):
            helper.set_valid_lengths(np.array([3, 4]))
        with pytest.raises(RuntimeError, match="call warmup"):
            helper.set_target_scales(np.array([1.0, 1.0]))
        contacts = wp.zeros((2, 4, 2, 3), dtype=wp.float32, device="cpu")
        with pytest.raises(RuntimeError, match="call warmup"):
            helper.solve(points, quats)
        with pytest.raises(RuntimeError, match="call warmup"):
            helper.solve_with_contact(points, contacts, wp.zeros((2, 4, 2), dtype=wp.bool, device="cpu"))
        with pytest.raises(ValueError, match="batch_size must be positive"):
            helper.warmup(0, 4)
        with pytest.raises(ValueError, match="num_frames must be at least 3"):
            helper.warmup(2, 2)
        helper.warmup(2, 4)
        with pytest.raises(ValueError, match=r"lie in \[3, 4\]"):
            helper.set_valid_lengths(np.array([2, 4]))
        with pytest.raises(ValueError, match=r"shape \(2,\)"):
            helper.set_valid_lengths(np.array([4]))
        with pytest.raises(ValueError, match="target scales must be positive"):
            helper.set_target_scales(np.array([1.0, 0.0]))
        with pytest.raises(ValueError, match="root_quat_wxyz is required"):
            helper.solve(points)  # the default root rotation task reads it
        with pytest.raises(ValueError, match=r"target_points must be float32 on cpu with shape \(2, 4, 4, 3\)"):
            helper.solve(wp.zeros((2, 3, 4, 3), dtype=wp.float32, device="cpu"), quats)
        with pytest.raises(ValueError, match="root_quat_wxyz must be float32"):
            helper.solve(points, wp.zeros((2, 4, 3), dtype=wp.float32, device="cpu"))
        state = shadow_hand_robot.state(
            q=wp.zeros((2, 3, dofs), dtype=wp.float32, device="cpu"), T_world_base=se3_identity((2, 3), "cpu")
        )
        with pytest.raises(ValueError, match="init_state must match"):
            helper.solve(points, quats, init_state=state)
        with pytest.raises(ValueError, match=f"shape \\(2, 4, {7 + dofs}\\)"):
            helper.solve(points, quats, out=wp.zeros((2, 4, dofs), dtype=wp.float32, device="cpu"))
        contact = HandTrajectoryRetargeter(
            contact_config(HandTrajectoryConfig(solver=_LM)), shadow_hand_robot, _SPEC, device="cpu"
        )
        contact.warmup(1, 3)
        points = wp.zeros((1, 3, 4, 3), dtype=wp.float32, device="cpu")
        contacts = wp.zeros((1, 3, 2, 3), dtype=wp.float32, device="cpu")
        mask = wp.zeros((1, 3, 2), dtype=wp.bool, device="cpu")
        with pytest.raises(ValueError, match="contact_points must have shape"):
            contact.solve_with_contact(points, wp.zeros((1, 3, 1, 3), dtype=wp.float32, device="cpu"), mask)
        with pytest.raises(ValueError, match="local_contact_points must have shape"):
            contact.solve_with_contact(points, contacts, mask, local_contact_points=wp.zeros((1, 3, 3), device="cpu"))


class TestConfigTaskRegistry:
    @pytest.mark.parametrize("config_type", [HandRetargeterOnlineConfig, HandTrajectoryConfig])
    def test_add_and_find_named_tasks(self, config_type: type):
        """`add` names and appends a task, refuses a duplicate name; `task` finds it or raises KeyError."""
        config = config_type(terms=[])
        term = ConfigurationCost(weight=0.3)
        assert config.add(term, name="rest") is config
        assert config.term("rest") is term
        with pytest.raises(ValueError, match="Duplicate term name 'rest'"):
            config.add(ConfigurationCost(weight=0.1), name="rest")
        config.add(ConfigurationCost(weight=0.1))  # unnamed tasks never collide
        assert len(config.terms) == 2
        with pytest.raises(KeyError, match="No term named 'missing'"):
            config.term("missing")
