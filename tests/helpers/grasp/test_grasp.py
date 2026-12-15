import json
from dataclasses import replace

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.geom import WarpScene
from robokit.helpers.grasp import ContactSampler, ContactSamplerConfig, ContactVar, GraspOptimizer, presets
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import Stage
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import wp_vec7


class TestContactVar:
    def _var(self, batch_size: int = 6, switch_probability: float = 0.5) -> ContactVar:
        points = np.random.default_rng(0).normal(size=(9, 3)).astype(np.float32)
        return ContactVar(points, np.arange(9, dtype=np.int32) % 3, batch_size, 4, switch_probability, seed=3)

    def test_sets_are_distinct_and_points_follow_indices(self):
        var = self._var()
        indices = var.indices.numpy()
        assert all(len(np.unique(row)) == row.size for row in indices)
        np.testing.assert_array_equal(var.points.numpy(), var.hand_points.numpy()[indices])
        np.testing.assert_array_equal(var.link_indices.numpy(), indices % 3)

    def test_integrate_redraws_by_switch_probability(self):
        velocity = wp.zeros((6, 0), dtype=wp.float32)
        fixed = self._var(switch_probability=0.0)
        np.testing.assert_array_equal(fixed.integrate(velocity).indices.numpy(), fixed.indices.numpy())
        always = self._var(switch_probability=1.0)
        proposed = always.integrate(velocity)
        assert np.any(proposed.indices.numpy() != always.indices.numpy())
        assert all(len(np.unique(row)) == row.size for row in proposed.indices.numpy())

    def test_holds_while_a_tape_records(self):
        """Autodiff probes must not redraw contacts or change subsequent proposals by consuming RNG."""
        var = self._var(switch_probability=1.0)
        initial = var.clone()
        velocity = wp.zeros((6, 0), dtype=wp.float32, requires_grad=True)
        with wp.Tape():
            probed = var.integrate(velocity)
        np.testing.assert_array_equal(probed.indices.numpy(), var.indices.numpy())
        np.testing.assert_array_equal(var.rand_states.numpy(), initial.rand_states.numpy())
        np.testing.assert_array_equal(probed.rand_states.numpy(), initial.rand_states.numpy())
        velocity = wp.zeros((6, 0), dtype=wp.float32)
        np.testing.assert_array_equal(
            var.integrate(velocity).indices.numpy(), initial.integrate(velocity).indices.numpy()
        )

    def test_accept_restores_the_draws_with_the_indices(self):
        """An optimizer's warmup restores the var by `accept`; the next proposals must replay, not continue."""
        var = self._var(switch_probability=1.0)
        initial = var.clone()
        velocity = wp.zeros((6, 0), dtype=wp.float32)
        first = var.integrate(velocity).indices.numpy().copy()
        var.accept(wp.ones(6, dtype=wp.int32, device="cpu"), initial)
        np.testing.assert_array_equal(var.integrate(velocity).indices.numpy(), first)


class TestContactSamplerConfig:
    def test_config_builds_independent_samplers(self):
        points = np.random.default_rng(0).normal(size=(9, 3)).astype(np.float32)
        contacts = ContactVar(points, np.arange(9, dtype=np.int32) % 3, 4, 3, seed=3, device="cpu")
        values = VarValues({VarKey.CONTACTS: contacts})
        config = ContactSamplerConfig(seed=7)
        first, second = config.build(values, 2), config.build(values, 2)
        assert first is not second
        assert config.num_draws == 2
        expected = ContactSampler(seed=7).sample(values.clone(), None).get(VarKey.CONTACTS).indices.numpy()
        np.testing.assert_array_equal(first.sample(values.clone(), None).get(VarKey.CONTACTS).indices.numpy(), expected)
        np.testing.assert_array_equal(
            second.sample(values.clone(), None).get(VarKey.CONTACTS).indices.numpy(), expected
        )
        assert first.draws is not second.draws


class TestGraspOptimizer:
    def test_lm_lowers_every_grasp_cost_and_repeats_from_its_start(self, panda_robot_with_collision, tmp_path):
        # the templates build against the optimizer's scene, the force closure on its built distance term's query
        robot = panda_robot_with_collision
        fingers = {
            "panda_leftfinger": [[0, 0.01, 0.04], [0, 0.01, 0.05]],
            "panda_rightfinger": [[0, -0.01, 0.04], [0, -0.01, 0.05]],
        }
        (tmp_path / "points.json").write_text(json.dumps(fingers))
        target = WarpScene(1, "cpu").add("box", np.full((1, 3), 0.02))
        q = np.tile(robot.spec.midrange_q.astype(np.float32), (4, 1))
        hand = robot.forward_kinematics(robot.state(q=wp.from_numpy(q[:1], dtype=wp.float32, device="cpu")))
        tip = hand.T_world_link.numpy()[0, robot.link_names.index("panda_leftfinger"), :3]
        T = np.tile(np.r_[-tip, 1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32)  # the fingers at the box
        T[:, :3] += np.random.default_rng(0).normal(scale=0.02, size=(4, 3))
        costs = []
        for stages in ([Stage(0, 1, LMOptimizerConfig())], None):
            config = presets.build_lm_config(num_contacts=2)
            config.solver = replace(config.solver, stages=stages or config.solver.stages)
            optimizer = GraspOptimizer(config, robot, tmp_path / "points.json", target)
            q_wp = wp.from_numpy(q, dtype=wp.float32, device="cpu")
            costs.append(optimizer.solve(q_wp, wp.from_numpy(T, dtype=wp_vec7, device="cpu"))[1].numpy())
        assert (costs[1] < costs[0]).all()
        # a second solve reuses the built problem (its graphs): refilled and reseeded, it repeats the first
        again = optimizer.solve(q_wp, wp.from_numpy(T, dtype=wp_vec7, device="cpu"))[1].numpy()
        np.testing.assert_allclose(again, costs[1], rtol=1e-5)

    def test_wrench_qp_keeps_each_grasps_best_seeds_and_repeats(self):
        # the staged path: pre-grasp and grasp over every seed, the ranked best `keep` touch, the best one returned
        import trimesh

        from robokit.assets.robots.end_effectors import allegro_hand
        from robokit.robo import Robot

        robot = Robot.load(
            str(allegro_hand.URDF_PATH_RIGHT),
            load_meshes=True,
            load_collision_spheres=True,
            collision_spheres_path=allegro_hand.COLLISION_SPHERE_PATH_RIGHT,
        )
        tips = [("link_3.0_tip", 0), ("link_7.0_tip", 0), ("link_11.0_tip", 0), ("link_15.0_tip", 0)]
        config = presets.build_wrench_qp_config(robot, tips, [([0, 1, 2, 3], 1.0)], seeds=3, keep=2)
        box = trimesh.creation.box(extents=(0.06, 0.06, 0.06))
        mesh = wp.Mesh(
            points=wp.array(box.vertices.astype(np.float32), dtype=wp.vec3, device="cpu"),
            indices=wp.array(box.faces.astype(np.int32).ravel(), dtype=int, device="cpu"),
        )
        target = WarpScene(1, "cpu").add("mesh", [mesh])
        optimizer = GraspOptimizer(config, robot, None, target)
        optimizer.set_objects(np.zeros((1, 3)), np.array([0.05]))
        grasps, seeds = 2, 3
        q = np.tile(robot.spec.midrange_q.astype(np.float32), (grasps * seeds, 1))
        T = np.tile([0.0, 0.0, 0.12, 0.0, 1.0, 0.0, 0.0], (grasps * seeds, 1)).astype(np.float32)  # palm down
        T[:, :3] += np.random.default_rng(0).normal(scale=0.01, size=(grasps * seeds, 3))
        q_wp, T_wp = wp.from_numpy(q, dtype=wp.float32, device="cpu"), wp.from_numpy(T, dtype=wp_vec7, device="cpu")
        optimizer.solve(q_wp, T_wp)  # builds; its warm-up leaves the inner QPs warm, so only later solves repeat
        hands, costs = optimizer.solve(q_wp, T_wp)
        assert hands.q.shape == optimizer.pre_grasp[0].shape == optimizer.squeeze_q.shape == (grasps, 16)
        assert not np.allclose(optimizer.squeeze_q.numpy(), hands.q.numpy())  # pressed past the grasp
        np.testing.assert_allclose(optimizer.solve(q_wp, T_wp)[1].numpy(), costs.numpy(), rtol=1e-5)
