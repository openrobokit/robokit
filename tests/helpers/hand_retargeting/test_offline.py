"""Test frame-stepping offline hand retargeting: windows, padding, scales and smoothing."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from robokit.assets.robots.end_effectors import allegro_hand
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.geom import WarpScene
from robokit.helpers.hand_retargeting import HandRetargeterOffline, presets
from robokit.helpers.hand_retargeting.config import HandContext
from robokit.helpers.hand_retargeting.presets._common import offline_config
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.robo import Robot
from robokit.xform.numpy import quaternion_apply, quaternion_invert


_SOLVER = PopulationSolverConfig(stages=[Stage(3, optimizer=LMOptimizerConfig(lm_lambda=0.01))], cuda_graph_mode="none")


def _clip(robot: Robot, frames: int) -> np.ndarray:
    """Shadow's own link positions as targets, the wrist drifting and the fingertips waving."""
    links = [robot.spec.link_names.index(presets.shadow._LINKS[name]) for name in presets.shadow.spec.target_names]
    identity = np.array([[0, 0, 0, 1, 0, 0, 0]], dtype=np.float32)
    rest = robot.forward_kinematics_numpy(robot.spec.midrange_q[None].astype(np.float32), identity)[0, links, :3]
    t = np.arange(frames, dtype=np.float32)[:, None]
    points = np.repeat(rest[None], frames, 0) + 0.01 * t[:, None] * np.array([1.0, 0.5, 0.0], np.float32)
    points[:, 4::4] += 0.01 * np.sin(0.5 * t)[:, :, None]
    return points.astype(np.float32)


def _solver(robot: Robot, **changes) -> HandRetargeterOffline:
    config = replace(offline_config(presets.shadow.spec, presets.shadow.online), solver=_SOLVER, **changes)
    return HandRetargeterOffline(config, robot, presets.shadow.spec, device="cpu")


def _quats(*shape: int) -> np.ndarray:
    return np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (*shape, 1))


class TestHandRetargeterOffline:
    def test_windows_stitch_independent_solves(self, shadow_hand_robot: Robot) -> None:
        """Without lead-ins or smoothing, each window's frames are that stretch solved alone."""
        points = _clip(shadow_hand_robot, 8)
        whole = _solver(shadow_hand_robot, window=4, context=0, sigma=0.0).solve_numpy(points, _quats(8))
        tail = _solver(shadow_hand_robot, window=4, context=0, sigma=0.0).solve_numpy(points[4:], _quats(4))
        np.testing.assert_allclose(whole[4:], tail, atol=1e-5)
        assert np.all(np.isfinite(whole))

    def test_padding_and_batch_independence(self, shadow_hand_robot: Robot) -> None:
        """A clip in a padded batch matches it alone; padding repeats its last frame."""
        points = _clip(shadow_hand_robot, 6)
        alone = _solver(shadow_hand_robot, window=4, context=2).solve_numpy(points[:4], _quats(4))
        batch = np.stack([points, np.concatenate([points[:4], np.zeros_like(points[:2])])])
        packed = _solver(shadow_hand_robot, window=4, context=2).solve_numpy(batch, _quats(2, 6), np.array([6, 4]))
        np.testing.assert_allclose(packed[1, :4], alone, atol=1e-5)
        np.testing.assert_allclose(packed[1, 4:], packed[1, 3:4].repeat(2, 0))

    def test_smoothing_limits_and_scales(self, shadow_hand_robot: Robot) -> None:
        """Smoothing lowers joint acceleration; joints stay in limits, base rotations unit; scales are per clip."""
        points = _clip(shadow_hand_robot, 12)
        raw = _solver(shadow_hand_robot, sigma=0.0).solve_numpy(points, _quats(12))
        smooth = _solver(shadow_hand_robot, sigma=2.0).solve_numpy(points, _quats(12))
        acceleration = lambda q: np.abs(np.diff(q[:, 7:], 2, axis=0)).mean()
        assert acceleration(smooth) < acceleration(raw)
        limits = shadow_hand_robot.spec.actuated_joint_limits
        assert np.all((smooth[:, 7:] >= limits[:, 0] - 1e-6) & (smooth[:, 7:] <= limits[:, 1] + 1e-6))
        np.testing.assert_allclose(np.linalg.norm(smooth[:, 3:7], axis=1), 1.0, atol=1e-5)

        solver = _solver(shadow_hand_robot, sigma=0.0)
        solver.warmup(2, 12)
        solver.set_target_scales(np.array([1.0, 1.3], np.float32))
        scaled = solver.solve_numpy(np.stack([points, points]), _quats(2, 12))
        assert np.abs(scaled[0] - scaled[1]).max() > 1e-3
        with pytest.raises(ValueError, match="target scales"):
            solver.set_target_scales(np.array([1.0], np.float32))
        with pytest.raises(ValueError, match="valid lengths"):
            solver.set_valid_lengths(np.array([0, 12]))
        with pytest.raises(ValueError, match=r"context in \[0, window\]"):
            _solver(shadow_hand_robot, window=4, context=5)

    @pytest.mark.regression("#697")
    def test_scene_per_clip(self, tmp_path: Path) -> None:
        """Each clip reads its own scene: a sphere on one clip's palm moves it alone; with none, the term sits out."""
        spheres = tmp_path / "spheres.yaml"
        spheres.write_text('collision_spheres:\n  palm:\n    - "center": [0.0, 0.0, 0.0]\n      "radius": 0.008\n')
        urdf = Path(__file__).parents[2] / "fixtures/shadow_hand_right.urdf"
        robot = Robot.load(str(urdf), load_collision_spheres=True, collision_spheres_path=str(spheres))
        points, spec = _clip(robot, 6), presets.shadow.spec
        poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        poses[0, :3, 3], poses[1, :3, 3] = 1.0, points[3, spec.target_names.index(spec.root_target_name)]
        scene = WarpScene(2, "cpu").add("sphere", [0.02, 0.02], np.array([0, 1, 2]), poses)
        ctx = HandContext
        collision = SceneCollisionCost(scene=ctx.SCENE, sphere_indices=ctx.COLLISION_SPHERES,
                                       scene_indices=ctx.SCENE_INDICES, weight=20.0, margin=0.005)  # fmt: skip
        config = offline_config(spec, presets.shadow.online)
        config = replace(config, solver=_SOLVER, sigma=0.0, reference_origin="world", terms=[*config.terms, collision])
        solver = HandRetargeterOffline(config, robot, spec, scene=scene, device="cpu")
        solver.warmup(2, 6)
        both = np.stack([points, points])
        far = solver.solve_numpy(both, _quats(2, 6)).copy()
        solver.set_scene_indices(np.array([0, 1]))
        mixed = solver.solve_numpy(both, _quats(2, 6))
        np.testing.assert_allclose(mixed[0], far[0], atol=1e-5)
        assert np.abs(mixed[1] - far[1]).max() > 1e-3
        with pytest.raises(ValueError, match="scene indices"):
            solver.set_scene_indices(np.array([0, 2]))
        sceneless = HandRetargeterOffline(config, robot, spec, device="cpu").solve_numpy(both, _quats(2, 6))
        without = replace(config, terms=config.terms[:-1])  # with no scene, the collision term sits out
        expected = HandRetargeterOffline(without, robot, spec, device="cpu").solve_numpy(both, _quats(2, 6))
        np.testing.assert_allclose(sceneless, expected, atol=1e-6)

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the steps replay as a CUDA graph only on a GPU")
    def test_recorded_steps_read_new_inputs(self, shadow_hand_robot: Robot) -> None:
        """On a GPU the recorded steps solve new targets as a fresh solver does."""
        spec = presets.shadow.spec
        config = replace(presets.shadow.offline, window=4, context=2)
        points = _clip(shadow_hand_robot, 8)
        moved = points + np.float32([0.02, 0.0, 0.01])
        solver = HandRetargeterOffline(config, shadow_hand_robot, spec, device="cuda:0")
        solver.solve_numpy(points, _quats(8))
        fresh = HandRetargeterOffline(config, shadow_hand_robot, spec, device="cuda:0").solve_numpy(moved, _quats(8))
        np.testing.assert_allclose(solver.solve_numpy(moved, _quats(8)), fresh, atol=1e-5)

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the steps replay as a CUDA graph only on a GPU")
    def test_recorded_steps_follow_moved_spheres(self) -> None:
        """On a GPU, Allegro's thumb-tip sphere moved onto its index tip after a solve solves as a fresh solver does."""
        robot = Robot.load(str(allegro_hand.URDF_PATH_RIGHT), load_meshes=False, load_collision_spheres=True,
                           collision_spheres_path=str(allegro_hand.COLLISION_SPHERE_PATH_RIGHT),
                           self_collision_ignore_path=str(allegro_hand.SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT))  # fmt: skip
        spec, names, link = robot.spec, robot.spec.link_names, robot.spec.collision_spheres_link_indices
        identity = np.array([[0, 0, 0, 1, 0, 0, 0]], dtype=np.float32)
        T = robot.forward_kinematics_numpy(spec.midrange_q[None].astype(np.float32), identity)[0]
        links = presets.allegro._LINKS
        rest = T[[names.index(links.get(name, links["wrist"])) for name in presets.allegro.spec.target_names], :3]
        points = (rest[None] + 0.005 * np.sin(0.7 * np.arange(6))[:, None, None]).astype(np.float32)
        config = replace(presets.allegro.offline, window=4, context=2)
        solver = HandRetargeterOffline(config, robot, presets.allegro.spec, device="cuda:0")
        solver.solve_numpy(points, _quats(6))
        thumb, index = names.index("link_15.0_tip"), names.index("link_3.0_tip")
        at = T[index, :3] + quaternion_apply(T[index, 3:], spec.local_collision_sphere_centers[link == index][0])
        centers = spec.local_collision_sphere_centers.copy()
        centers[link == thumb] = quaternion_apply(quaternion_invert(T[thumb, 3:]), at - T[thumb, :3])
        spec.set_collision_spheres(centers, spec.collision_sphere_radii)
        fresh = HandRetargeterOffline(config, robot, presets.allegro.spec, device="cuda:0")
        np.testing.assert_allclose(
            solver.solve_numpy(points, _quats(6)), fresh.solve_numpy(points, _quats(6)), atol=1e-5
        )

    @pytest.mark.regression("#796")
    def test_metrics_count_a_palm_turning_in_place(self):
        mujoco = pytest.importorskip("mujoco")
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body><joint/><geom size="0.01"/><site name="right_palm"/>
            <body pos="0.1 0 0"><joint/><geom size="0.01"/></body></body>
          <body pos="1 0 0"><freejoint/><geom size="0.02"/></body></worldbody></mujoco>""")
        t = 0.1 * np.arange(10)  # the palm turns at 1 rad/s^2 about its site
        qpos = np.c_[t**2 / 2, np.zeros(10), np.ones(10), np.zeros((10, 2)), np.ones(10), np.zeros((10, 3))]
        metrics = HandRetargeterOffline.compute_metrics(model, qpos, 0.1)
        assert metrics["wrist_acc"] == pytest.approx(0.0, abs=1e-9)  # the palm site stays put
        assert metrics["palm_ang_acc"] == pytest.approx(1.0, abs=1e-6)
        assert metrics["link_acc"] > 0.04  # the finger's body, 0.1 m out, swings
