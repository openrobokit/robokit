from typing import Literal

import numpy as np
import pytest
import trimesh
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.scene_distance_cost import SceneDistanceCost
from robokit.geom import WarpScene
from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import wp_vec7
from tests.conftest import plane_mesh_x
from tests.fused_optimizers import FusedGD, FusedLBFGS, FusedLM


class TestWarpSceneDistanceCost:
    def test_residual_jacobian_and_direct_gradient(self, panda_robot):
        device = wp.get_device("cpu")
        robot = panda_robot
        q_np = (robot.spec.midrange_q + 0.1).astype(np.float32)
        state = robot.forward_kinematics(robot.state(q=wp.from_numpy(q_np, dtype=wp.float32, device=device)))
        hand_idx = robot.link_names.index("panda_hand")
        hand_x = float(state.T_world_link.numpy()[0, hand_idx, 0])
        scene = WarpScene(1, device).add("mesh", [plane_mesh_x(hand_x + 0.2)])
        local_points = wp.zeros((1, 1), dtype=wp.vec3, device=device)
        link_indices = wp.from_numpy(np.array([[hand_idx]], dtype=np.int32), dtype=wp.int32, device=device)
        task = SceneDistanceCost(
            robot=robot,
            warp_meshes=scene,
            num_contact_points=1,
            weight=2.0,
            local_contact_points=local_points,
            contact_points_link_indices=link_indices,
        )
        values = VarValues({VarKey.ROBOT: state})
        residual = task.compute_weighted_residual(values).numpy()
        jacobian = task.compute_weighted_jacobian_analytic(values).numpy()
        cost = wp.zeros(1, dtype=wp.float32, device=device)
        gradient = wp.zeros((1, state.tangent_dim), dtype=wp.float32, device=device)
        task.compute_weighted_cost_and_gradient(values, out_cost=cost, out_gradient=gradient)

        np.testing.assert_allclose(residual, [[0.4]], atol=1e-5)
        np.testing.assert_allclose(cost.numpy(), 0.5 * (residual**2).sum(axis=1), atol=1e-6)
        np.testing.assert_allclose(gradient.numpy(), np.einsum("brd,br->bd", jacobian, residual), atol=1e-6)


class TestFusedSceneDistanceCost:
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    @pytest.mark.parametrize(
        ("name", "links", "mode"),
        [
            ("ur10", ("forearm_link", "wrist_2_link", "ee_link"), "abs"),
            ("g1", ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link"), "sqrt_abs"),
        ],
    )
    def test_matches_unfused(
        self, name: str, links: tuple, mode: Literal["abs", "sqrt_abs"], device: str, request: pytest.FixtureRequest
    ):
        # fused LM and GD take the unfused optimizers' steps: one LM step to float32, ten and GD to the same costs
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        robot, B, C = request.getfixturevalue(f"{name}_robot"), 16, 4
        rng = np.random.default_rng(0)
        q0 = (robot.spec.midrange_q + 0.3 * rng.normal(size=(B, robot.num_actuated_joints))).astype(np.float32)
        base = np.tile(np.array([0, 0, 0.8, 1, 0, 0, 0], np.float32), (B, 1)) if name == "g1" else None
        # two scenes, a box each: the first half of the problems reads the first; each contact on its own link
        boxes = [trimesh.creation.box((0.4, 0.4, 0.4)).apply_translation(t) for t in ((0.5, 0, 0.6), (0, 0.5, 0.6))]
        scene = WarpScene(2, device).add("mesh", boxes, np.array([0, 1, 2]))
        ids = rng.choice([robot.link_names.index(n) for n in links], size=(B, C))
        link_indices = wp.from_numpy(ids.astype(np.int32), dtype=wp.int32, device=device)
        points = wp.from_numpy((0.05 * rng.normal(size=(B, C, 3))).astype(np.float32), dtype=wp.vec3, device=device)
        for base_cls, cls, cfg in (
            (LMOptimizer, FusedLM, LMOptimizerConfig(max_iter=1, lm_lambda=1e-2, early_stopping_interval=0)),
            (LMOptimizer, FusedLM, LMOptimizerConfig(max_iter=10, lm_lambda=1e-2, early_stopping_interval=0)),
            (GDOptimizer, FusedGD, GDOptimizerConfig(max_iter=20, learning_rate=1e-2, early_stopping_interval=0)),
            (None, FusedLBFGS, LBFGSOptimizerConfig(max_iter=3, early_stopping_interval=0)),
        ):
            if device == "cpu" and cls is FusedLBFGS:  # (its line-search trials: CUDA's)
                continue
            out = []
            for c in (base_cls, cls) if base_cls is not None else (cls,):
                T_world_base = None if base is None else wp.from_numpy(base, dtype=wp_vec7, device=device)
                st = robot.state(q=wp.from_numpy(q0, dtype=wp.float32, device=device), T_world_base=T_world_base)
                distance = SceneDistanceCost(robot, scene, C, [1.0, 2.0, 1.0, 0.5], mode)
                distance.local_contact_points, distance.contact_points_link_indices = points, link_indices
                terms: list = [distance, ConfigurationCost(robot, rest_q="midrange", weight=0.1)]
                opt = c(terms, cfg, device=device)
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append((opt, st.q.numpy(), costs.numpy()))
            fu = out[-1][0]
            assert fu.fused
            if len(out) == 2:
                (_, q_base, c_base), (_, q_fu, c_fu) = out
                np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)
                np.testing.assert_allclose(q_fu, q_base, atol=1e-3 if cfg.max_iter == 1 else 2e-2)
