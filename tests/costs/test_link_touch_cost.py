from pathlib import Path

import numpy as np
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description

from robokit.costs.cost import VarKey
from robokit.costs.dense.link_touch_cost import LinkTouchCost
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.geom import WarpScene
from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.robo import Robot


_DEVICE = wp.get_device("cpu")


class TestLinkTouchCost:
    def test_each_link_takes_its_closest_sphere_and_its_row(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        links = ["panda_link7", "panda_hand"]
        scene = WarpScene(1, _DEVICE).add("box", np.full((1, 3), 0.35))  # analytic normals, the SDF's gradient
        term = LinkTouchCost(robot, links, scene, weight=[2.0, 0.5])
        rng = np.random.default_rng(3)
        q0 = (robot.spec.midrange_q + rng.normal(scale=0.3, size=(3, robot.num_actuated_joints))).astype(np.float32)

        def residual(q: np.ndarray) -> np.ndarray:
            var = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=_DEVICE))})
            term.precompute(var, need_gradient=True)
            return term.compute_weighted_residual(var).numpy()

        var = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q0, dtype=wp.float32, device=_DEVICE))})
        term.precompute(var, need_gradient=True)
        r = term.compute_weighted_residual(var).numpy()
        analytic = term.compute_weighted_jacobian_analytic(var).numpy()
        for k, (link, weight) in enumerate(zip(links, (2.0, 0.5))):
            spheres = np.flatnonzero(robot.spec.collision_spheres_link_indices == robot.link_names.index(link))
            each = SceneCollisionCost(robot, scene, sphere_indices=spheres, weight=weight, penalty="surface_distance")
            np.testing.assert_allclose(r[:, k], each.compute_weighted_residual(var).numpy().min(1), rtol=1e-5)
        fd = np.zeros_like(analytic)
        for j in range(q0.shape[1]):
            step = np.zeros_like(q0)
            step[:, j] = 1e-4
            fd[:, :, j] = (residual(q0 + step) - residual(q0 - step)) / 2e-4
        np.testing.assert_allclose(analytic, fd, atol=2e-3, rtol=2e-3)

    def test_an_off_sphere_is_never_the_closest(self, tmp_path: Path):
        """A sphere turned off after a solve (radius -1e9) is never its link's closest: as a term built without it."""
        robots = []  # the hand's small sphere and a big one on its center; then the small one alone
        for name, spheres in (("both", "[{center: [0, 0, 0], radius: 0.01}, {center: [0, 0, 0], radius: 0.04}]"),
                              ("one", "[{center: [0, 0, 0], radius: 0.01}]")):  # fmt: skip
            path = tmp_path / f"{name}.yml"
            path.write_text(f"collision_spheres: {{panda_hand: {spheres}}}")
            panda = load_robot_description("panda_description")
            robots.append(Robot.load(panda, load_collision_spheres=True, collision_spheres_path=path))
        both, one = robots
        rng = np.random.default_rng(0)
        q = (both.spec.midrange_q + rng.normal(0, 0.02, (2, both.num_actuated_joints))).astype(np.float32)
        T = both.forward_kinematics(both.state(q=wp.from_numpy(q, dtype=wp.float32, device=_DEVICE))).T_world_link
        pose = np.eye(4, dtype=np.float32)  # a box face 6 cm off the hand: the small sphere 5 cm away, the big 2
        pose[:3, 3] = T.numpy()[0, both.link_names.index("panda_hand"), :3] + [0.16, 0.0, 0.0]
        scene = WarpScene(1, _DEVICE).add("box", [[0.1] * 3], poses=wp.array(pose[None], dtype=wp.mat44))
        cfg = GDOptimizerConfig(max_iter=2, learning_rate=1e-3, gradient_mode="autodiff", early_stopping_interval=0)

        def term(robot: Robot) -> LinkTouchCost:
            return LinkTouchCost(robot, ["panda_hand"], scene, weight=2.0, residual_mode="sqrt_abs")

        def run(robot: Robot, touch: LinkTouchCost, gd: GDOptimizer) -> list:
            """Its residual and Jacobian, then a solve's cost and joints (autodiff, the power grasp's gradient)."""
            var = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=_DEVICE))})
            touch.precompute(var, need_gradient=True)
            out = [touch.compute_weighted_residual(var).numpy(), touch.compute_weighted_jacobian_analytic(var).numpy()]
            var = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=_DEVICE))})
            cost = gd.solve(var)[1].numpy()
            return [*out, cost, var.get(VarKey.ROBOT).q.numpy()]

        touch, gd = term(both), GDOptimizer([term(both)], cfg, device=_DEVICE)
        on = run(both, touch, gd)  # (warm: its buffers built)
        both.spec.set_collision_spheres(both.spec.local_collision_sphere_centers, np.array([0.01, -1e9]))
        off, alone = run(both, touch, gd), run(one, term(one), GDOptimizer([term(one)], cfg, device=_DEVICE))
        np.testing.assert_allclose(alone[0][0, 0], 2.0 * np.sqrt(0.05 + 1e-6), rtol=1e-3)  # (5 cm away)
        assert on[0][0, 0] < alone[0][0, 0]  # (on: the big sphere is the closest)
        for a, b in zip(off, alone):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
