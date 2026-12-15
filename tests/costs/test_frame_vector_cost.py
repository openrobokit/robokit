import numpy as np
import pytest
import warp as wp

from robokit.assets.robots.assembly import xarm7_xhand
from robokit.assets.robots.end_effectors import allegro_hand
from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7
from tests.fused_optimizers import FusedGD, FusedLBFGS, FusedLM


"""Finite-difference validation of every FrameVectorCost residual mode."""


_DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
_ORIGINS = [1, 3, 5]
_TASKS = [4, 6, 7]
_BATCH = 3


class TestFrameVectorCostJacobian:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"huber_delta": 0.02},
            {"huber_delta": 0.02, "huber_on_norm": True},
            {"direction_only": True},
            {"origin_link_indices": [-1, -1, -1]},
            {"soft_gate_start_distance": 0.12, "soft_gate_full_distance": 0.02},
        ],
    )
    def test_jacobian_matches_finite_difference(self, panda_robot, kwargs):
        rng = np.random.default_rng(7)
        targets = rng.normal(scale=0.1, size=(_BATCH, 3, 3)).astype(np.float32)
        task = FrameVectorCost(
            robot=panda_robot,
            task_link_indices=_TASKS,
            targets=targets,
            weight=np.array([1.0, 2.0, 0.5], dtype=np.float32),
            scale=1.3,
            **{"origin_link_indices": _ORIGINS, **kwargs},
        )
        rng = np.random.default_rng(11)
        limits = panda_robot.spec.actuated_joint_limits
        q0 = rng.uniform(limits[:, 0], limits[:, 1], (_BATCH, panda_robot.spec.num_actuated_joints)).astype(np.float32)
        state = panda_robot.state(q=wp.from_numpy(q0, dtype=wp.float32, device=_DEVICE))
        task.init_buffers(_DEVICE)
        panda_robot.forward_kinematics(state)
        panda_robot.compute_motion_subspace(state)
        var_values = VarValues({VarKey.ROBOT: state})
        task.compute_weighted_residual(var_values)
        analytic = task.compute_weighted_jacobian_analytic(var_values).numpy()
        eps = 1e-3
        fd = np.zeros((_BATCH, task.residual_dim, q0.shape[1]), dtype=np.float64)
        for j in range(q0.shape[1]):
            perturbed = []
            for sign in (1.0, -1.0):
                q = q0.copy()
                q[:, j] += sign * eps
                probe = panda_robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=_DEVICE))
                panda_robot.forward_kinematics(probe)
                perturbed.append(
                    task.compute_weighted_residual(VarValues({VarKey.ROBOT: probe})).numpy().astype(np.float64)
                )
            fd[:, :, j] = (perturbed[0] - perturbed[1]) / (2.0 * eps)
        np.testing.assert_allclose(analytic.astype(np.float64), fd, atol=2e-3, rtol=2e-3)


class TestWarpFrameVectorCost:
    """Unified pair-vector alignment term: inherits FrameVectorDistanceCost cases, adds an L2-mode case."""

    @pytest.fixture
    def state(self, panda_robot):
        state = panda_robot.state(q=wp.from_numpy(panda_robot.spec.zero_q.astype(np.float32), dtype=wp.float32))
        panda_robot.forward_kinematics(state)
        return state

    def _make_robot_vector(self, state, origin_link_index, task_link_index):
        all_link_positions = state.T_world_link.numpy()[0, :, :3]
        origin_position = all_link_positions[origin_link_index]
        task_position = all_link_positions[task_link_index]
        return task_position - origin_position

    def test_soft_gate_validation(self, panda_robot):
        dummy_targets = np.zeros((1, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="must both be set"):
            FrameVectorCost(
                robot=panda_robot,
                origin_link_indices=[0],
                task_link_indices=[0],
                targets=dummy_targets,
                soft_gate_start_distance=0.02,
            )
        with pytest.raises(ValueError, match="must be greater"):
            FrameVectorCost(
                robot=panda_robot,
                origin_link_indices=[0],
                task_link_indices=[0],
                targets=dummy_targets,
                soft_gate_start_distance=0.02,
                soft_gate_full_distance=0.02,
            )
        with pytest.raises(ValueError, match="non-negative"):
            FrameVectorCost(
                robot=panda_robot,
                origin_link_indices=[0],
                task_link_indices=[0],
                targets=dummy_targets,
                soft_gate_start_distance=0.02,
                soft_gate_full_distance=-0.01,
            )

    def test_soft_gate_residual_transitions(self, state, panda_robot):
        origin_link_index = panda_robot.link_names.index("panda_link0")
        task_link_index = panda_robot.link_names.index("panda_hand")
        robot_vector = self._make_robot_vector(state, origin_link_index, task_link_index)
        robot_vector_norm = float(np.linalg.norm(robot_vector))
        robot_direction = robot_vector / robot_vector_norm
        reference_direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(robot_direction, reference_direction))) > 0.95:
            reference_direction = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        orthogonal_direction = np.cross(robot_direction, reference_direction)
        orthogonal_direction = orthogonal_direction / np.linalg.norm(orthogonal_direction)

        perturbation = 0.02
        target_far = robot_vector + perturbation * robot_direction
        target_mid = robot_vector + perturbation * orthogonal_direction
        target_near = robot_vector - perturbation * robot_direction

        soft_gate_start_distance = robot_vector_norm + 0.5 * perturbation
        soft_gate_full_distance = robot_vector_norm - 0.5 * perturbation

        task = FrameVectorCost(
            robot=panda_robot,
            origin_link_indices=[origin_link_index],
            task_link_indices=[task_link_index],
            targets=np.array([target_far], dtype=np.float32),
            huber_delta=0.05,
            huber_on_norm=True,
            soft_gate_start_distance=soft_gate_start_distance,
            soft_gate_full_distance=soft_gate_full_distance,
        )
        task.init_buffers(state.q.device)

        residual_far = float(task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()[0, 0])
        task.set_targets(np.array([target_mid], dtype=np.float32))
        residual_mid = float(task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()[0, 0])
        task.set_targets(np.array([target_near], dtype=np.float32))
        residual_near = float(task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()[0, 0])

        assert residual_far > 0.0
        assert residual_near > residual_mid
        assert residual_mid > residual_far

    def test_soft_gate_disabled_keeps_legacy_behavior(self, state, panda_robot):
        origin_link_index = panda_robot.link_names.index("panda_link0")
        task_link_index = panda_robot.link_names.index("panda_hand")
        robot_vector = self._make_robot_vector(state, origin_link_index, task_link_index)
        robot_direction = robot_vector / np.linalg.norm(robot_vector)
        target_vector = robot_vector + 0.01 * robot_direction
        target_vectors = np.array([target_vector], dtype=np.float32)

        legacy_task = FrameVectorCost(
            robot=panda_robot,
            origin_link_indices=[origin_link_index],
            task_link_indices=[task_link_index],
            targets=target_vectors,
            huber_delta=0.05,
            huber_on_norm=True,
        )
        gated_task = FrameVectorCost(
            robot=panda_robot,
            origin_link_indices=[origin_link_index],
            task_link_indices=[task_link_index],
            targets=target_vectors,
            huber_delta=0.05,
            huber_on_norm=True,
            soft_gate_start_distance=30.0,
            soft_gate_full_distance=29.0,
        )

        legacy_residual = legacy_task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()
        gated_residual = gated_task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()
        legacy_jacobian = legacy_task.compute_weighted_jacobian(VarValues({VarKey.ROBOT: state})).numpy()
        gated_jacobian = gated_task.compute_weighted_jacobian(VarValues({VarKey.ROBOT: state})).numpy()

        assert np.allclose(legacy_residual, gated_residual, atol=1e-6, rtol=1e-6)
        assert np.allclose(legacy_jacobian, gated_jacobian, atol=1e-6, rtol=1e-6)


class TestFusedFrameVectorCost:
    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the fused optimizers fuse on CUDA")
    @pytest.mark.parametrize("name", ["allegro", "xarm7_xhand"])
    def test_huber_on_norm_matches_unfused(self, name: str):
        # retargeting's soft-gated Huber "vectors", a floating hand and an arm-hand: fused LM and GD step as unfused
        if name == "allegro":
            robot, root = Robot.load(str(allegro_hand.URDF_PATH_RIGHT)), "wrist"
            tips = ["link_15.0_tip", "link_3.0_tip", "link_7.0_tip", "link_11.0_tip"]
        else:
            robot, root = Robot.load(str(xarm7_xhand.URDF_PATH)), "link7"
            tips = [f"right_hand_{n}_tip" for n in ("thumb_rota", "index_rota", "mid", "ring", "pinky")]
        ids = [robot.link_names.index(n) for n in tips]
        origins, tasks = [robot.link_names.index(root)] * len(ids) + [ids[0]] * (len(ids) - 1), ids + ids[1:]
        B, lim = 16, robot.spec.actuated_joint_limits
        rng = np.random.default_rng(0)
        q_true = (lim[:, 0] + (lim[:, 1] - lim[:, 0]) * rng.random((B, len(lim)))).astype(np.float32)
        q0 = np.clip(q_true + 0.2 * rng.normal(size=q_true.shape), lim[:, 0], lim[:, 1]).astype(np.float32)
        base = np.tile(np.array([0.1, 0, 0.3, 1, 0, 0, 0], np.float32), (B, 1)) if name == "allegro" else None
        T = robot.forward_kinematics_numpy(q_true, base)[..., :3]
        targets = (np.stack([T[:, t] - T[:, o] for o, t in zip(origins, tasks)], 1) * 1.1).astype(np.float32)
        for base_cls, cls, cfg in (
            (LMOptimizer, FusedLM, LMOptimizerConfig(max_iter=1, lm_lambda=1e-2, early_stopping_interval=0)),
            (LMOptimizer, FusedLM, LMOptimizerConfig(max_iter=10, lm_lambda=1e-2, early_stopping_interval=0)),
            (GDOptimizer, FusedGD, GDOptimizerConfig(max_iter=20, learning_rate=1e-2, early_stopping_interval=0)),
            (None, FusedLBFGS, LBFGSOptimizerConfig(max_iter=3, early_stopping_interval=0)),
        ):
            out = []
            for c in (base_cls, cls) if base_cls is not None else (cls,):
                T_world_base = None if base is None else wp.from_numpy(base, dtype=wp_vec7)
                st = robot.state(q=wp.from_numpy(q0, dtype=wp.float32), T_world_base=T_world_base)
                vectors = FrameVectorCost(
                    robot,
                    origins,
                    tasks,
                    wp.from_numpy(targets, dtype=wp.float32),
                    weight=10.0,
                    weight_mode="cost",
                    huber_on_norm=True,
                    huber_delta=0.02,
                    soft_gate_start_distance=0.2,
                    soft_gate_full_distance=0.05,
                )
                terms: list = [vectors, ConfigurationCost(robot, rest_q="midrange", weight=0.01)]
                opt = c(terms, cfg)
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append((opt, st.q.numpy(), costs.numpy()))
            fu = out[-1][0]
            assert fu.fused
            if len(out) == 2:
                (_, q_base, c_base), (_, q_fu, c_fu) = out
                np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)
                np.testing.assert_allclose(q_fu, q_base, atol=1e-3 if cfg.max_iter == 1 else 2e-2)
