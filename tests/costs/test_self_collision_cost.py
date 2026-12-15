import copy
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import warp as wp

from robokit.costs.autodiff import autodiff_weighted_jacobian
from robokit.costs.cost import VarKey
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.robo.robot_spec import RobotSpec
from robokit.utils.warp_utils import wp_vec7


class TestWarpSelfCollisionCost:
    def test_jacobian_analytic_vs_autodiff(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        rng = np.random.default_rng(42)
        q_np = rng.standard_normal(robot.num_actuated_joints).astype(np.float32) * 0.1 + robot.spec.midrange_q
        q = wp.from_numpy(q_np, dtype=wp.float32)

        T_world_base_np = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        T_world_base = wp.from_numpy(T_world_base_np, dtype=wp_vec7)

        state = robot.state(q=q, T_world_base=T_world_base)
        state = robot.forward_kinematics(state)
        state = robot.compute_motion_subspace(state)

        task = SelfCollisionCost(robot=robot, weight=1.0, margin=0.5)

        analytic_jac = task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state})).numpy()
        autodiff_jac = autodiff_weighted_jacobian(task, VarValues({VarKey.ROBOT: state})).numpy()

        assert analytic_jac.shape == autodiff_jac.shape
        assert np.allclose(analytic_jac, autodiff_jac, atol=3e-4, rtol=3e-4)

    def test_pair_filtering_reduces_pairs(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        task_filtered = SelfCollisionCost(robot=robot, filter_adjacent_links=True)
        task_all = SelfCollisionCost(robot=robot, filter_adjacent_links=False)

        num_spheres = len(robot.spec.local_collision_sphere_centers)
        assert task_all._num_pairs == num_spheres * (num_spheres - 1) // 2
        assert task_filtered._num_pairs < task_all._num_pairs

    def test_batch_consistency(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        rng = np.random.default_rng(0)
        batch_size = 4
        q_np = (
            rng.standard_normal((batch_size, robot.num_actuated_joints)).astype(np.float32) * 0.1
            + robot.spec.midrange_q
        )

        # batch evaluation
        q_batch = wp.from_numpy(q_np, dtype=wp.float32)
        state_batch = robot.state(q=q_batch)
        task_batch = SelfCollisionCost(robot=robot, weight=1.0, margin=0.5)
        residual_batch = task_batch.compute_weighted_residual(VarValues({VarKey.ROBOT: state_batch})).numpy()

        # individual evaluations
        for i in range(batch_size):
            q_single = wp.from_numpy(q_np[i], dtype=wp.float32)
            state_single = robot.state(q=q_single)
            task_single = SelfCollisionCost(robot=robot, weight=1.0, margin=0.5)
            residual_single = task_single.compute_weighted_residual(VarValues({VarKey.ROBOT: state_single})).numpy()[0]
            # Active-pair selection fills rows in arbitrary order, so compare the sorted active set.
            assert np.allclose(np.sort(residual_batch[i]), np.sort(residual_single), atol=1e-6)

    def test_stub_built_by_set_robot_matches_constructed(self, panda_robot_with_collision):
        # Trajectory optimizers build a config-time stub with deepcopy + set_robot, which must build the pairs.
        robot = panda_robot_with_collision
        q = wp.from_numpy(robot.spec.midrange_q.astype(np.float32), dtype=wp.float32)
        stub = copy.deepcopy(SelfCollisionCost(weight=3.0, margin=0.5))
        stub.set_robot(robot)
        built = SelfCollisionCost(robot=robot, weight=3.0, margin=0.5)
        residual = stub.compute_weighted_residual(VarValues({VarKey.ROBOT: robot.state(q=q)})).numpy()[0]
        expected = built.compute_weighted_residual(VarValues({VarKey.ROBOT: robot.state(q=q)})).numpy()[0]
        assert stub._num_pairs == built._num_pairs > 0
        assert float(np.max(residual)) > 0.0
        assert np.allclose(np.sort(residual), np.sort(expected), atol=1e-6)


class TestWarpCapsuleSelfCollisionCost:
    def test_residual_shape_and_nonneg(self, panda_robot_with_capsules):
        robot = panda_robot_with_capsules
        assert robot.spec.has_link_capsules
        q = wp.from_numpy(robot.spec.midrange_q.astype(np.float32), dtype=wp.float32)
        state = robot.state(q=q)

        task = SelfCollisionCost(robot=robot, representation="capsule", weight=1.0, margin=0.0)
        residual = task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()[0]

        assert residual.shape == (task.residual_dim,)
        assert float(np.min(residual)) >= 0.0

    @pytest.mark.parametrize("residual_mode", ["abs", "sqrt_abs"])
    def test_jacobian_matches_finite_differences(self, panda_robot_with_capsules, residual_mode):
        robot = panda_robot_with_capsules
        task = SelfCollisionCost(
            robot=robot, representation="capsule", weight=1.0, margin=0.5, residual_mode=residual_mode
        )
        n = robot.num_actuated_joints
        T_world_base = wp.from_numpy(np.array([[0, 0, 0, 1, 0, 0, 0]], np.float32), dtype=wp_vec7)

        def state_at(q_np):
            st = robot.state(q=wp.from_numpy(q_np.astype(np.float32), dtype=wp.float32), T_world_base=T_world_base)
            st = robot.forward_kinematics(st)
            st = robot.compute_motion_subspace(st)
            return st

        def sum_residual(q_np):
            return float(task.compute_weighted_residual(VarValues({VarKey.ROBOT: state_at(q_np)})).numpy()[0].sum())

        rng = np.random.default_rng(7)
        q0 = rng.standard_normal(n).astype(np.float32) * 0.15 + robot.spec.midrange_q

        # Sum Jacobian rows before comparing with finite differences; discrete top-K row order can change.
        jac = task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state_at(q0)})).numpy()[0]
        grad_analytic = jac.sum(axis=0)[-n:]  # joint columns

        eps = 1e-4
        grad_fd = np.zeros(n, dtype=np.float64)
        for d in range(n):
            qp, qm = q0.copy(), q0.copy()
            qp[d] += eps
            qm[d] -= eps
            grad_fd[d] = (sum_residual(qp) - sum_residual(qm)) / (2.0 * eps)

        assert np.allclose(grad_analytic, grad_fd, atol=2e-2)

    def test_batch_consistency(self, panda_robot_with_capsules):
        robot = panda_robot_with_capsules
        rng = np.random.default_rng(0)
        batch_size = 4
        q_np = (
            rng.standard_normal((batch_size, robot.num_actuated_joints)).astype(np.float32) * 0.1
            + robot.spec.midrange_q
        )

        q_batch = wp.from_numpy(q_np, dtype=wp.float32)
        task_batch = SelfCollisionCost(robot=robot, representation="capsule", weight=1.0, margin=0.5)
        residual_batch = task_batch.compute_weighted_residual(VarValues({VarKey.ROBOT: robot.state(q=q_batch)})).numpy()

        for i in range(batch_size):
            q_single = wp.from_numpy(q_np[i], dtype=wp.float32)
            task_single = SelfCollisionCost(robot=robot, representation="capsule", weight=1.0, margin=0.5)
            residual_single = task_single.compute_weighted_residual(
                VarValues({VarKey.ROBOT: robot.state(q=q_single)})
            ).numpy()[0]
            # Active-pair selection fills rows in arbitrary order, so compare the sorted active set.
            assert np.allclose(np.sort(residual_batch[i]), np.sort(residual_single), atol=1e-6)


class TestWarpLinkSphereSelfCollisionCost:
    """One-sphere-per-link mode (subsumes the old SelfPenetrationCost)."""

    def test_jacobian_matches_finite_differences(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        task = SelfCollisionCost(robot=robot, representation="link_sphere", weight=1.0, margin=0.4)
        n = robot.num_actuated_joints
        T_world_base = wp.from_numpy(np.array([[0, 0, 0, 1, 0, 0, 0]], np.float32), dtype=wp_vec7)

        def state_at(q_np):
            st = robot.state(q=wp.from_numpy(q_np.astype(np.float32), dtype=wp.float32), T_world_base=T_world_base)
            st = robot.forward_kinematics(st)
            return robot.compute_motion_subspace(st)

        def sum_residual(q_np):
            return float(task.compute_weighted_residual(VarValues({VarKey.ROBOT: state_at(q_np)})).numpy()[0].sum())

        rng = np.random.default_rng(7)
        q0 = rng.standard_normal(n).astype(np.float32) * 0.15 + robot.spec.midrange_q
        # Column sums of J are order-invariant, so they sidestep the discrete top-K row ordering.
        grad_analytic = (
            task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state_at(q0)})).numpy()[0].sum(axis=0)[-n:]
        )
        eps = 1e-4
        grad_fd = np.zeros(n, dtype=np.float64)
        for d in range(n):
            qp, qm = q0.copy(), q0.copy()
            qp[d] += eps
            qm[d] -= eps
            grad_fd[d] = (sum_residual(qp) - sum_residual(qm)) / (2.0 * eps)
        assert np.allclose(grad_analytic, grad_fd, atol=2e-2)

    def test_equivalence_to_point_pair(self, panda_robot_with_collision):
        """radius=0, center=origin reproduces the old point-pair E_spen: max(0, margin - ||o_i - o_j||)."""
        robot = panda_robot_with_collision
        state = robot.forward_kinematics(
            robot.state(q=wp.from_numpy(robot.spec.midrange_q.astype(np.float32), dtype=wp.float32))
        )
        margin = 0.15
        task = SelfCollisionCost(
            robot=robot,
            representation="link_sphere",
            link_sphere_radius=0.0,
            link_sphere_center="origin",
            margin=margin,
        )
        residual = task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()[0]
        origins = state.T_world_link.numpy().reshape(robot.spec.num_links, 7)[:, :3]
        pairs = task._pair_indices_np
        assert pairs is not None
        d = np.linalg.norm(origins[pairs[:, 0]] - origins[pairs[:, 1]], axis=1)
        expected = np.maximum(0.0, margin - d)
        assert int((expected > 0).sum()) <= task.max_active_pairs  # no top-K capping for this margin
        assert np.allclose(np.sort(residual[residual > 0]), np.sort(expected[expected > 0]), atol=1e-5)

    def test_batch_consistency(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        rng = np.random.default_rng(0)
        q_np = rng.standard_normal((4, robot.num_actuated_joints)).astype(np.float32) * 0.1 + robot.spec.midrange_q
        task_b = SelfCollisionCost(robot=robot, representation="link_sphere", weight=1.0, margin=0.4)
        residual_batch = task_b.compute_weighted_residual(
            VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q_np, dtype=wp.float32))})
        ).numpy()
        for i in range(4):
            task_s = SelfCollisionCost(robot=robot, representation="link_sphere", weight=1.0, margin=0.4)
            residual_single = task_s.compute_weighted_residual(
                VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q_np[i], dtype=wp.float32))})
            ).numpy()[0]
            assert np.allclose(np.sort(residual_batch[i]), np.sort(residual_single), atol=1e-6)

    def test_cost_and_gradient_finite_differences(self, panda_robot_with_collision):
        """GD/L-BFGS path: analytic dC/dq vs finite differences of the cost-only call."""
        robot = panda_robot_with_collision
        n = robot.num_actuated_joints
        rng = np.random.default_rng(3)
        q0 = (rng.standard_normal((2, n)).astype(np.float32) * 0.1 + robot.spec.midrange_q).astype(np.float32)
        task = SelfCollisionCost(robot=robot, representation="link_sphere", weight=2.0, margin=0.4)

        def cost_at(q_np):
            st = robot.state(q=wp.from_numpy(q_np, dtype=wp.float32))
            cb = wp.zeros((q_np.shape[0],), dtype=wp.float32)
            task.compute_weighted_cost_and_gradient(VarValues({VarKey.ROBOT: st}), out_cost=cb, out_gradient=None)
            return cb.numpy()

        st0 = robot.state(q=wp.from_numpy(q0, dtype=wp.float32))
        cb = wp.zeros((2,), dtype=wp.float32)
        gb = wp.zeros((2, st0.tangent_dim), dtype=wp.float32)
        task.compute_weighted_cost_and_gradient(VarValues({VarKey.ROBOT: st0}), out_cost=cb, out_gradient=gb)
        analytic = gb.numpy()

        eps = 1e-4
        rng = np.random.default_rng(0)
        max_err = 0.0
        for b in range(2):
            for d in rng.choice(n, size=4, replace=False):
                qp, qm = q0.copy(), q0.copy()
                qp[b, d] += eps
                qm[b, d] -= eps
                fd = (cost_at(qp)[b] - cost_at(qm)[b]) / (2.0 * eps)
                max_err = max(max_err, abs(analytic[b, d] - fd))
        assert max_err < 2e-2, f"max grad err {max_err:.3e}"


_GEOMS = {
    "sphere": 'type="sphere" size="0.03"',
    "capsule": 'type="capsule" size="0.02 0.04"',
    "ellipsoid": 'type="ellipsoid" size="0.03 0.02 0.04"',
    "cylinder": 'type="cylinder" size="0.025 0.03"',
    "box": 'type="box" size="0.03 0.02 0.04"',
    "mesh": 'type="mesh" mesh="hull"',
}


def _mjcf(rng: np.random.Generator) -> str:
    """Six branches off a fixed base, each sliding along x, y, z and turning about x and y, one geom of each type."""
    hull = " ".join(map(str, (rng.normal(size=(20, 3)) * 0.04).ravel()))
    joints = [("x", "slide", "1 0 0"), ("y", "slide", "0 1 0"), ("z", "slide", "0 0 1"), ("a", "hinge", "1 0 0")]
    branches = ""
    for name, geom in _GEOMS.items():
        xml = f'<geom name="{name}" {geom}/>'
        for axis, kind, vector in reversed([*joints, ("b", "hinge", "0 1 0")]):
            limit = "-0.06 0.06" if kind == "slide" else "-3 3"
            body = name if axis == "b" else f"{name}_{axis}"
            joint = f'<joint name="{name}_{axis}" type="{kind}" axis="{vector}" range="{limit}"/>'
            xml = f'<body name="{body}">{joint}{xml}</body>'
        branches += xml
    return (
        f'<mujoco><compiler boundmass="0.01" boundinertia="1e-6"/><asset><mesh name="hull" vertex="{hull}"/></asset>'
        f'<worldbody><body name="base">{branches}</body></worldbody></mujoco>'
    )


def _var(robot: Robot, q: np.ndarray, device: str) -> VarValues:
    return VarValues({VarKey.ROBOT: robot.state(q=wp.array(q.astype(np.float32), dtype=wp.float32, device=device))})


class TestWarpGeomSelfCollisionCost:
    def test_collision_geoms(self) -> None:
        """MJCF and URDF primitives keep their type and size; a mesh keeps its vertices."""
        mujoco = pytest.importorskip("mujoco")
        xml = _mjcf(np.random.default_rng(0))
        geoms = {g.link_name: g for g in RobotSpec.parse(xml, load_meshes=True).collision_geoms}
        assert [geoms[name].type for name in _GEOMS] == list(_GEOMS)
        np.testing.assert_allclose(geoms["capsule"].size, [0.02, 0.04, 0.0])
        np.testing.assert_allclose(geoms["ellipsoid"].size, [0.03, 0.02, 0.04])
        np.testing.assert_allclose(geoms["box"].size, [0.03, 0.02, 0.04])
        mesh = geoms["mesh"]
        model = mujoco.MjModel.from_xml_string(xml)
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mesh")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])  # MuJoCo recenters the mesh; its geom frame undoes that
        vert = model.mesh_vert[model.mesh_vertadr[0] : model.mesh_vertadr[0] + model.mesh_vertnum[0]]
        expected = vert @ R.reshape(3, 3).T + model.geom_pos[g]
        hull = mesh.vertices @ mesh.T_link_geom[:3, :3].T + mesh.T_link_geom[:3, 3]
        dirs = np.random.default_rng(1).normal(size=(1000, 3))
        np.testing.assert_allclose((dirs @ hull.T).max(1), (dirs @ expected.T).max(1), atol=1e-6)  # same support

        urdf = """<robot name="r"><link name="a"><collision><origin xyz="0.1 0 0"/><geometry><box size="0.2 0.4 0.6"/>
        </geometry></collision><collision><geometry><cylinder radius="0.1" length="0.3"/></geometry></collision>
        <collision><geometry><sphere radius="0.05"/></geometry></collision></link></robot>"""
        geoms = RobotSpec.parse(urdf, load_meshes=True).collision_geoms
        assert sorted((g.type, tuple(np.round(g.size, 6))) for g in geoms) == [
            ("box", (0.1, 0.2, 0.3)),
            ("cylinder", (0.1, 0.15, 0.0)),
            ("sphere", (0.05, 0.0, 0.0)),
        ]
        np.testing.assert_allclose(next(g for g in geoms if g.type == "box").T_link_geom[:3, 3], [0.1, 0, 0])

    @pytest.mark.parametrize("seed", range(4))
    def test_distance_matches_mujoco_warp(self, device: str, seed: int) -> None:
        """Each link pair's residual is its MuJoCo Warp `distance` sensor's, for every pair of geom types."""
        mujoco = pytest.importorskip("mujoco")
        mjw = pytest.importorskip("mujoco_warp")
        rng = np.random.default_rng(seed)
        xml = _mjcf(rng)
        robot = Robot(RobotSpec.parse(xml, load_meshes=True))
        # the margin is the distance cutoff; every pair of the six branches is a slot
        task = SelfCollisionCost(robot=robot, representation="geom", margin=1.0, max_active_pairs=15)
        assert task._num_pairs == task._num_link_pairs == 15
        lo, hi = robot.spec.actuated_joint_limits.T
        q = rng.uniform(lo, hi, (128, len(lo)))
        dist = np.sort(1.0 - task.compute_weighted_residual(_var(robot, q, device)).numpy(), axis=1)

        names = [g.link_name for g in task.geoms or ()]
        sensors = "".join(
            f'<distance geom1="{names[i]}" geom2="{names[j]}" cutoff="1"/>' for i, j in task._pair_indices_np
        )
        model = mujoco.MjModel.from_xml_string(xml.replace("</mujoco>", f"<sensor>{sensors}</sensor></mujoco>"))
        qpos = np.zeros((len(q), model.nq), np.float32)
        for name, column in zip(robot.spec.actuated_joint_names, q.T):
            qpos[:, model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = column
        data = mjw.put_data(model, mujoco.MjData(model), nworld=len(q), nconmax=64 * len(q), naconmax=64 * len(q))
        data.qpos.assign(qpos)
        mjw.forward(mjw.put_model(model), data)
        expected = np.sort(data.sensordata.numpy(), axis=1)
        assert (expected < 0).mean() > 0.2
        assert (expected > 0).mean() > 0.2
        assert ((dist < 0) != (expected < 0)).sum() <= 1  # a contact within float32 roundoff of touching
        near = expected > -0.01  # deeper, MuJoCo Warp 4.1's depths exceed the least (3.17's and ours) on ~1%
        assert (np.abs(dist - expected) < 2e-5)[near].mean() > 0.985  # float32 GJK/EPA amplify FK roundoff on ~1%
        assert (dist > expected - 2e-5).mean() > 0.985

    @pytest.mark.parametrize("seed", range(4))
    def test_jacobian_matches_finite_differences(self, device: str, seed: int) -> None:
        """Contact points moved along the normal give the Jacobian, where the distance is smooth."""
        pytest.importorskip("mujoco")  # parses the MJCF
        rng = np.random.default_rng(seed)
        robot = Robot(RobotSpec.parse(_mjcf(rng), load_meshes=True))
        task = SelfCollisionCost(robot=robot, representation="geom", weight=2.0, margin=0.02)
        lo, hi = robot.spec.actuated_joint_limits.T
        q = rng.uniform(lo, hi, (32, len(lo)))

        def by_link_pair(values: np.ndarray) -> np.ndarray:
            """The slots' rows per link pair, as the last residual selected them (their order can change)."""
            selected = task._selected_link_pair_wp.numpy()
            out = np.zeros((len(selected), task._num_link_pairs, *values.shape[2:]))
            b, k = np.nonzero(selected >= 0)
            out[b, selected[b, k]] = values[b, k]
            return out

        var = _var(robot, q, device)
        residual = by_link_pair(task.compute_weighted_residual(var).numpy())
        analytic = by_link_pair(task.compute_weighted_jacobian_analytic(var).numpy())
        assert (residual > 0).mean() > 0.3
        numeric = np.zeros((2, *analytic.shape))
        for e, eps in enumerate((1e-4, 2e-4)):
            for col in range(len(lo)):
                moved = []
                for sign in (1.0, -1.0):
                    dq = q.copy()
                    dq[:, col] += sign * eps
                    moved.append(by_link_pair(task.compute_weighted_residual(_var(robot, dq, device)).numpy()))
                numeric[e, :, :, col] = (moved[0] - moved[1]) / (2 * eps)
        # smooth where both steps agree: not across the margin, a switch of contact features, or EPA's ~1e-5 noise
        smooth = np.abs(numeric[0] - numeric[1]) < 0.01
        assert smooth.mean() > 0.97
        assert (np.abs(analytic - numeric[0])[smooth] < 0.03).mean() > 0.99
        assert (np.abs(analytic - numeric[0])[smooth] < 0.03).mean() > 0.99


class TestFusedSelfCollision:
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_row_bounds_match_unfused(self, device: str):
        # a score's rows are slots (the near pairs, shuffled): one bound fuses as unfused, a bound per row runs unfused
        from robokit.costs.composite_cost import CompositeCost
        from robokit.opt.fused import FusionError
        from robokit.opt.gd.optimizer import GDOptimizerConfig
        from robokit.opt.lm.optimizer import LMOptimizerConfig
        from tests.fused_optimizers import FusedGD, FusedLM
        from tests.opt.test_fused import _robot

        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        problems, candidates = 32, 2
        B = problems * candidates
        robot = _robot("panda")
        lo, hi = robot.spec.actuated_joint_limits.T
        cuda = wp.get_device(device).is_cuda  # (the CPU's: a GD's, as the population solver's scorers)
        with wp.ScopedDevice(device):  # (every array on it)
            values = _var(robot, np.random.default_rng(0).uniform(lo, hi, (B, len(lo))), device)
            for bounds in ([0.0], [1.0e6, 0.0]):  # every slot clear; the odd slots alone

                def score() -> CompositeCost:
                    term = SelfCollisionCost(robot, weight=1.0, margin=0.01)  # (room for every near pair)
                    return CompositeCost([term], thresholds=[bounds], num_candidates=candidates)

                unfused, fused = score(), score()
                expected = unfused.compute_weighted_residual(values).numpy()[:, 0]
                assert 0 < np.isfinite(expected).sum() < B
                config = LMOptimizerConfig(fused=True) if cuda else GDOptimizerConfig(fused=True)
                opt = (FusedLM if cuda else FusedGD)([fused], config)
                if len(bounds) > 1:  # (a near pair's ID is no slot)
                    with pytest.raises(FusionError):
                        opt.reset_fused(values)
                    continue
                opt.reset_fused(values)
                scores = wp.zeros(B, device=device)
                fused.precompute(values)
                opt._fused.evaluate(values, scores, None)
                np.testing.assert_array_equal(np.isinf(scores.numpy()), np.isinf(expected))
                np.testing.assert_array_equal(fused.valid_count.numpy()[:problems], unfused.valid_count.numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    @pytest.mark.parametrize("mode", ["abs", "sqrt_abs"])
    def test_culled_pairs_match_unfused(self, device: str, mode: Literal["abs", "sqrt_abs"], tmp_path: Path):
        # near link bounds, every sphere pair past the margin (none near the other's bound): its row kept, as unfused
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
        from tests.fused_optimizers import FusedGD

        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        path = tmp_path / "spheres.yaml"
        path.write_text(
            "collision_spheres:\n  a: [{center: [0, 0.2, 0], radius: 0.01}, {center: [0, -0.2, 0], radius: 0.01}]\n"
            "  c: [{center: [0, 0, 0], radius: 0.01}]\n"
        )
        xml = '<robot name="r"><link name="w"/><link name="a"/><link name="b"/><link name="c"/>'
        for j, (parent, child, z, axis) in enumerate(
            (("w", "a", 0, "001"), ("a", "b", 2, "100"), ("b", "c", -2, "001"))
        ):
            xml += f'<joint name="j{j}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
            xml += f'<origin xyz="0 0 {z}"/><axis xyz="{" ".join(axis)}"/><limit lower="-3" upper="3"/></joint>'
        robot = Robot(RobotSpec.parse(xml + "</robot>", load_collision_spheres=True, collision_spheres_path=path))
        # c's sphere 2 m below b's joint: at the midpoint of a's two, between them, in the margin, touching each, far
        q = np.zeros((6, 3), np.float32)
        q[:, 1] = [0.0, 0.05, 0.085, 0.1, -0.095, 0.3]
        lr, out = 1e-3, []
        with wp.ScopedDevice(device):
            for cls in (GDOptimizer, FusedGD):
                # (a large eps: the culled rows' cost seen)
                term = SelfCollisionCost(robot, margin=0.02, residual_mode=mode, residual_eps=1e-2)
                st = robot.state(q=wp.array(q, dtype=wp.float32))
                opt = cls([term], GDOptimizerConfig(max_iter=1, learning_rate=lr, early_stopping_interval=0))
                cost = opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy()
                out.append((cost, (q - st.q.numpy()) / lr))
        assert opt.fused
        (cost, grad), (fused_cost, fused_grad) = out
        np.testing.assert_allclose(fused_cost, cost, rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(fused_grad, grad, rtol=1e-2, atol=1e-4)
        assert (cost[:2] > 0).all() == (mode == "sqrt_abs")  # (the culled rows: sqrt(eps)'s cost alone)
        assert np.abs(grad).max() > 0.01  # (the rows within the margin: theirs)
