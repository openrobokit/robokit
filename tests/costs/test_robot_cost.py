import pytest

from robokit.costs.composite_cost import CompositeCost
from robokit.costs.cost import VarKey
from robokit.costs.robot_cost import RobotCost
from robokit.opt.var_values import VarValues
from robokit.robo.robot import Robot
from robokit.robo.robot_state import RobotState


class TestRobotCostPrecompute:
    def test_gradient_phase_adds_motion_subspace(self, panda_robot: Robot, monkeypatch: pytest.MonkeyPatch):
        state = panda_robot.state()
        task = RobotCost()
        task.robot = panda_robot
        task.var_key = VarKey.ROBOT
        values = VarValues({VarKey.ROBOT: state})
        fk_calls = 0
        motion_calls = 0
        forward_kinematics = panda_robot.forward_kinematics
        compute_motion_subspace = panda_robot.compute_motion_subspace

        def count_fk(state_arg: RobotState) -> RobotState:
            nonlocal fk_calls
            fk_calls += 1
            return forward_kinematics(state_arg)

        def count_motion(state_arg: RobotState) -> RobotState:
            nonlocal motion_calls
            motion_calls += 1
            return compute_motion_subspace(state_arg)

        monkeypatch.setattr(panda_robot, "forward_kinematics", count_fk)
        monkeypatch.setattr(panda_robot, "compute_motion_subspace", count_motion)

        task.precompute(values)
        task.precompute(values)
        assert state.is_fk_computed
        assert not state.is_motion_subspace_computed

        task.precompute(values, need_gradient=True)
        task.precompute(values, need_gradient=True)
        assert state.is_motion_subspace_computed
        assert fk_calls == 2  # the subspace comes from the parallel FK, rerun once its buffer exists
        assert motion_calls == 1


class TestFusedCompositeCost:
    @pytest.mark.parametrize(
        ("problems", "candidates"), [(2, 4), (3, 1)]
    )  # (3, 1): a block's last slot repeats a problem
    def test_goal_score_matches_unfused(self, problems: int, candidates: int, device: str):
        # the motion planner's goal score by a fused cost kernel (each backend): scores, infinity where a bound breaks
        import numpy as np
        import warp as wp

        from robokit.costs.dense.configuration_cost import ConfigurationCost
        from robokit.costs.dense.frame_cost import FrameCost
        from robokit.costs.dense.position_limit import PositionLimit
        from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
        from robokit.opt.gd.optimizer import GDOptimizerConfig
        from robokit.opt.lm.optimizer import LMOptimizerConfig
        from robokit.opt.optimizer import aggregate_residuals_to_costs
        from robokit.utils.warp_utils import wp_vec7
        from tests.fused_optimizers import FusedGD, FusedLM
        from tests.opt.test_fused import _robot, _scene

        with wp.ScopedDevice(device):
            scene = _scene(False)
        robot, B = _robot("panda"), problems * candidates
        rng, lim = np.random.default_rng(4), robot.spec.actuated_joint_limits
        links = [robot.spec.link_names.index("panda_link8")]
        q_true = (lim[:, 0] + (lim[:, 1] - lim[:, 0]) * rng.uniform(0.2, 0.8, (problems, len(lim)))).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_true)[:, links], dtype=wp_vec7, device=device)
        q = np.repeat(q_true, candidates, 0) + rng.normal(0, 0.002, (B, len(lim))) * rng.integers(0, 3, (B, 1))
        q[::2] += 0.3 * (rng.random((len(q[::2]), 1)) < 0.5)  # some far from the target or past a limit
        values = VarValues(
            {VarKey.ROBOT: robot.state(q=wp.from_numpy(q.astype(np.float32), dtype=wp.float32, device=device))}
        )

        def score() -> CompositeCost:
            frame = FrameCost(
                robot, links, targets, position_weight=1.0, orientation_weight=1.0, residual_mode="distance"
            )
            collision = SceneCollisionCost(robot, scene, weight=1.0, margin=0.0, penalty="plain", movable_only=True)
            rest = ConfigurationCost(robot, rest_q="midrange", weight=1.0)
            tolerance = np.nextafter(np.array([0.005, 0.05], np.float32), np.float32(-np.inf))
            return CompositeCost([frame, PositionLimit(robot, weight=1.0), collision, rest],
                                 thresholds=[tolerance.tolist(), 0.0, 0.0, None], num_candidates=candidates)  # fmt: skip

        unfused = score()
        residual = unfused.compute_weighted_residual(values)
        expected = wp.zeros(B, device=device)
        aggregate_residuals_to_costs(residual, expected, B, device)
        fused = score()
        cuda = wp.get_device(device).is_cuda  # (the CPU's: a GD's, as the population solver's scorers)
        opt = (
            FusedLM([fused], LMOptimizerConfig(fused=True)) if cuda else FusedGD([fused], GDOptimizerConfig(fused=True))
        )
        opt.reset_fused(values)
        assert opt.fused
        scores = wp.zeros(B, device=device)
        fused.precompute(values)
        opt._fused.evaluate(values, scores, None)
        expected, scores = expected.numpy(), scores.numpy()
        assert np.isinf(expected).any()
        assert np.isfinite(expected).any()
        np.testing.assert_array_equal(np.isinf(scores), np.isinf(expected))
        finite = np.isfinite(expected)
        np.testing.assert_allclose(scores[finite], expected[finite], rtol=1e-5)
        np.testing.assert_array_equal(fused.valid_count.numpy()[:problems], unfused.valid_count.numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_row_thresholds_match_unfused(self, device: str):
        # each row's own bound (the unfused row order): a mesh's three rows a vertex, a floor's bodies' then feet's rows
        import numpy as np
        import warp as wp

        from robokit.costs.dense.floor_cost import FloorCost
        from robokit.costs.dense.interaction_mesh_cost import InteractionMeshCost
        from robokit.opt.gd.optimizer import GDOptimizerConfig
        from robokit.opt.lm.optimizer import LMOptimizerConfig
        from tests.costs.test_floor_cost import _hold, _points
        from tests.costs.test_interaction_mesh import _frame
        from tests.fused_optimizers import FusedGD, FusedLM
        from tests.opt.test_fused import _problem

        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        problems, candidates = 16, 2
        B = problems * candidates
        with wp.ScopedDevice(device):  # (every array on it)
            robot, _, _, state = _problem("g1", B)
            values = VarValues({VarKey.ROBOT: state()})

            def children() -> list:
                vertex_links, frame = _frame(robot)
                mesh = InteractionMeshCost(robot, vertex_links, weight=1.5)
                mesh.set_frame(*frame)
                floor = FloorCost(robot, _points(robot), weight=30.0, height=0.4, hold_weight=20.0, device=device)
                anchor = np.zeros((B, 2, 3))
                anchor[:, 0, 2] = 1.0  # the left ankle held at the origin, the right one down
                return [mesh, _hold(floor, robot, anchor)]

            def cut(r: np.ndarray) -> float:  # between two problems' values: about 70% within
                v = np.sort(np.abs(r))
                return float(v[int(0.7 * B) - 1] + v[int(0.7 * B)]) / 2

            mesh_rows, floor_rows = (t.compute_weighted_residual(values).numpy() for t in children())
            G = floor_rows.shape[1] - 6  # (its bodies' rows, then each foot's: down, held x, held y)
            bodies = [cut(floor_rows[:, g]) if g % 2 == 0 else 1e6 for g in range(G)]
            mesh_bound = [cut(np.abs(mesh_rows[:, 0::3]).max(1)), 1e6, cut(np.abs(mesh_rows[:, 2::3]).max(1))]
            bounds = [mesh_bound, [*bodies, 1e6, cut(floor_rows[:, G + 1]), 1e6, cut(floor_rows[:, G + 3]), 1e6, 1e6]]
            unfused = CompositeCost(children(), thresholds=bounds, num_candidates=candidates)
            expected = unfused.compute_weighted_residual(values).numpy()[:, 0]
            fused = CompositeCost(children(), thresholds=bounds, num_candidates=candidates)
            cuda = wp.get_device(device).is_cuda
            opt = (
                FusedLM([fused], LMOptimizerConfig(fused=True))
                if cuda
                else FusedGD([fused], GDOptimizerConfig(fused=True))
            )
            opt.reset_fused(values)
            assert opt.fused
            scores = wp.zeros(B, device=device)
            fused.precompute(values)
            opt._fused.evaluate(values, scores, None)
            assert 0 < np.isfinite(expected).sum() < B
            np.testing.assert_array_equal(np.isinf(scores.numpy()), np.isinf(expected))
            np.testing.assert_array_equal(fused.valid_count.numpy()[:problems], unfused.valid_count.numpy())

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_scores_count_their_own_groups(self, device: str, nested: bool):
        # two scores grouped by two and by four (nested: the second in a plain composite, as IK's): each its own count
        import numpy as np
        import warp as wp

        from robokit.costs.dense.configuration_cost import ConfigurationCost
        from robokit.opt.gd.optimizer import GDOptimizerConfig
        from robokit.opt.lm.optimizer import LMOptimizerConfig
        from tests.fused_optimizers import FusedGD, FusedLM
        from tests.opt.test_fused import _robot

        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        with wp.ScopedDevice(device):  # (every array on it)
            robot = _robot("panda")
            q = np.tile(robot.spec.midrange_q, (4, 1)).astype(np.float32)
            q[0, 0] += 0.5  # the first problem past its bound
            values = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32))})

            def score(candidates: int, bound: float) -> CompositeCost:
                rest = ConfigurationCost(robot, rest_q="midrange")
                return CompositeCost([rest], thresholds=[bound], num_candidates=candidates)

            unfused = [score(2, 0.1), score(4, 1.0)]  # (the first problem breaks the first's bound alone)
            expected = 0.5 * np.sum([t.compute_weighted_residual(values).numpy()[:, 0] ** 2 for t in unfused], 0)
            fused = [score(2, 0.1), score(4, 1.0)]
            terms = [fused[0], CompositeCost([fused[1]])] if nested else fused
            cuda = wp.get_device(device).is_cuda
            opt = (
                FusedLM(terms, LMOptimizerConfig(fused=True)) if cuda else FusedGD(terms, GDOptimizerConfig(fused=True))
            )
            opt.reset_fused(values)
            assert opt.fused
            for t in fused:
                t.precompute(values)
            costs = wp.zeros(4)
            opt._fused.evaluate(values, costs, None)
            assert [t.valid_count.numpy().tolist() for t in unfused] == [[1, 2], [4]]  # each its own rows' validity
            for f, u in zip(fused, unfused):
                np.testing.assert_array_equal(f.valid_count.numpy(), u.valid_count.numpy())
            assert np.isinf(expected[0])  # (one broken score: the cost infinite)
            np.testing.assert_array_equal(costs.numpy(), expected)

    def test_scores_past_an_int_unfused(self):
        # 32 scores' validity bits overflow a problem's int: fusing declines (fused="auto": unfused)
        import numpy as np
        import warp as wp

        from robokit.costs.dense.configuration_cost import ConfigurationCost
        from robokit.opt.fused import FusionError
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
        from tests.opt.test_fused import _robot

        with wp.ScopedDevice("cpu"):
            robot = _robot("panda")
            q = np.tile(robot.spec.midrange_q, (2, 1)).astype(np.float32)
            values = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32))})
            terms = [CompositeCost([ConfigurationCost(robot, rest_q="midrange")], thresholds=[0.1]) for _ in range(32)]
            with pytest.raises(FusionError, match="32 scores"):
                GDOptimizer(terms, GDOptimizerConfig(fused=True)).reset_fused(values)
            opt = GDOptimizer(terms, GDOptimizerConfig(fused="auto"))
            opt.reset_fused(values)
            assert not opt.fused

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_count_after_fused_scorer(self, device: str):
        # four problems scored unfused, one by a fused population scorer, then the four again: each count its scorer's
        import numpy as np
        import warp as wp

        from robokit.costs.dense.configuration_cost import ConfigurationCost
        from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
        from tests.opt.test_fused import _robot

        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        with wp.ScopedDevice(device):  # (every array on it)
            robot = _robot("panda")
            q = np.tile(robot.spec.midrange_q, (4, 1)).astype(np.float32)
            q[0, 0] += 0.5  # the first problem past its bound
            four = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32))})
            score = CompositeCost([ConfigurationCost(robot, rest_q="midrange")], thresholds=[0.1])
            score.compute_weighted_residual(four)
            assert score.valid_count.numpy().tolist() == [0, 1, 1, 1]
            config = PopulationSolverConfig(stages=[Stage(1, 1)], fused=True)
            rest = ConfigurationCost(robot, rest_q="midrange")  # (its problem stays valid)
            solver = PopulationSolver([rest], config, device, score_terms=score)
            solver.solve(VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q[1:2], dtype=wp.float32))}))
            assert solver._score_scorers[0].fused
            assert score.valid_count.numpy().tolist() == [1]  # (its evaluator's row)
            score.compute_weighted_residual(four)
            assert score.valid_count.numpy().tolist() == [0, 1, 1, 1]

    def test_count_after_replay(self):
        # one score in two fused whole-solve graphs: A valid, B invalid, A replayed alone: A's count again
        import numpy as np
        import warp as wp

        from robokit.costs.dense.configuration_cost import ConfigurationCost
        from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
        from tests.opt.test_fused import _robot

        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        with wp.ScopedDevice("cuda:0"):
            robot = _robot("panda")
            q = robot.spec.midrange_q[None].astype(np.float32)
            score = CompositeCost([ConfigurationCost(robot, rest_q="midrange")], thresholds=[0.1])
            config = PopulationSolverConfig(stages=[Stage(0, 1)], fused=True, cuda_graph_mode="full")
            runs = []
            for offset in (0.0, 0.5):  # A's problem valid, B's past its bound
                var = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q + offset, dtype=wp.float32))})
                rest = ConfigurationCost(robot, rest_q="midrange")
                runs.append((PopulationSolver([rest], config, "cuda:0", score_terms=score), var))
            for (solver, var), count in zip([*runs, runs[0]], [1, 0, 1]):
                solver.solve(var)
                assert solver._full_graph is not None
                assert solver._score_scorers[0].fused
                assert score.valid_count.numpy().tolist() == [count]

    def test_trajectory_concatenation_matches_unfused(self, device: str):
        # without thresholds, its children's costs on a trajectory population, as unfused
        import numpy as np
        import warp as wp

        from robokit.assets.robots.arms import ur5e
        from robokit.costs.sparse.trajectory_limit_cost import TrajectoryLimitCost
        from robokit.costs.sparse.trajectory_smoothness_cost import TrajectorySmoothnessCost
        from robokit.opt.gd.optimizer import GDOptimizerConfig
        from tests.fused_optimizers import FusedGD

        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        robot, F, B = Robot.load(str(ur5e.URDF_PATH)), 8, 6
        lim = robot.spec.actuated_joint_limits
        q = (lim.mean(1) + 0.3 * np.random.default_rng(5).normal(size=(B, F, len(lim)))).astype(np.float32)
        values = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=device))})

        def children() -> list:
            ts = [
                TrajectorySmoothnessCost(robot, F, weight=1.0, order=2, dt=0.5),
                TrajectoryLimitCost(robot, F, 1, -0.2, 0.2, weight=2.0, dt=0.5, stencil="forward"),
            ]
            for t in ts:
                t.init_buffers(device)
            return ts

        expected = wp.zeros(B, device=device)
        for t in children():
            t.compute_weighted_cost_and_gradient(values, out_cost=expected)
        opt = FusedGD([CompositeCost(children())], GDOptimizerConfig(fused=True))
        opt.reset_fused(values)
        assert opt.fused
        costs = wp.zeros(B, device=device)
        opt._fused.evaluate(values, costs, None)
        np.testing.assert_allclose(costs.numpy(), expected.numpy(), rtol=1e-5)
        # with thresholds, a selection score (a problem's, once): not on frames, each frame's threads would add it
        ranked = CompositeCost(children(), thresholds=[None, 0.0])
        opt = FusedGD([ranked, *children()], GDOptimizerConfig(fused=True))
        with pytest.raises(ValueError, match="can't fuse"):
            opt.reset_fused(values)
