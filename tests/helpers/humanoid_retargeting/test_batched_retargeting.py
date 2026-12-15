"""Public offline retargeting handles batched clips and variable lengths."""

from dataclasses import replace
from pathlib import Path
from typing import Sequence, cast

import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.helpers.humanoid_retargeting import (
    CorrespondenceEdge,
    HumanoidContext,
    HumanoidRetargeterOffline,
    HumanoidRetargeterOfflineConfig,
    HumanoidRetargeterOnline,
    HumanoidRetargeterOnlineConfig,
    HumanoidTrajectoryConfig,
    HumanoidTrajectoryRetargeter,
    LinkMapping,
)
from robokit.lie.se3 import se3_identity
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.robo import Robot
from robokit.utils.padding_utils import pad_clips
from robokit.utils.warp_utils import wp_vec7


pytestmark = pytest.mark.slow


def _retargeter(robot: Robot, link_names: Sequence[str], device: str) -> HumanoidRetargeterOffline:
    zero = np.zeros(3, dtype=np.float32)
    identity = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    mapping = {name: LinkMapping(name, zero.copy(), identity.copy()) for name in link_names}
    config = HumanoidRetargeterOfflineConfig(
        human_root_name=link_names[0],
        scale_table=dict.fromkeys(link_names, 1.0),
        link_mapping=mapping,
        foot_links=[],
        solver=LMOptimizerConfig(
            linear_solver="cg",
            lm_lambda=0.5,
            max_iter=20,
            cuda_graph_mode="full" if device.startswith("cuda") else "none",
            lambda_min=1e-6,
            lambda_max=1e6,
            rho_min=1e-4,
        ),
    )
    config.term("positions").weight = dict.fromkeys(link_names, 10.0)
    config.term("orientations").weight = dict.fromkeys(link_names, 5.0)
    return HumanoidRetargeterOffline(config, robot=robot, device=device)


def _motion(robot: Robot, link_names: Sequence[str], num_frames: int, seed: int, device: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dofs = robot.spec.num_actuated_joints
    limits = robot.spec.actuated_joint_limits
    amplitude = 0.15 * (limits[:, 1] - limits[:, 0])
    phase = rng.uniform(0, 2 * np.pi, dofs)
    frequency = rng.uniform(0.5, 1.5, dofs)
    time = np.linspace(0.0, 1.0, num_frames)[:, None]
    q = robot.spec.midrange_q[None] + amplitude[None] * np.sin(2 * np.pi * frequency[None] * time + phase[None])
    q = np.clip(q, limits[:, 0], limits[:, 1]).astype(np.float32)
    state = robot.forward_kinematics(
        robot.state(
            q=wp.from_numpy(q, dtype=wp.float32, device=device),
            T_world_base=se3_identity(shape=(num_frames,), device=device),
        )
    )
    link_indices = [robot.spec.link_names.index(name) for name in link_names]
    return np.ascontiguousarray(state.T_world_link.numpy()[:, link_indices])


class TestBatchedOfflineRetargeting:
    def test_yaml_roundtrip_with_correspondence_edges(self, tmp_path: Path):
        config = HumanoidRetargeterOnlineConfig(
            correspondence_edges=[CorrespondenceEdge("left", "right", "left_wrist", "right_wrist")],
        )
        config.term("correspondence").weight = 100.0
        path = tmp_path / "correspondences.yaml"
        config.to_yaml(path)
        restored = HumanoidRetargeterOnlineConfig.from_yaml(path)
        assert restored.correspondence_edges == config.correspondence_edges
        assert restored.term("correspondence").weight == 100.0

    def test_targets_match_online(self, g1_robot: Robot, device: str):
        names = [
            g1_robot.spec.link_names[0],
            g1_robot.spec.link_names[len(g1_robot.spec.link_names) // 3],
            g1_robot.spec.link_names[2 * len(g1_robot.spec.link_names) // 3],
        ]
        offline = _retargeter(g1_robot, names, device)
        motion = _motion(g1_robot, names, 4, 4, device)
        offline.warmup(1, len(motion))
        offline._compute_targets(
            wp.from_numpy(motion[None], dtype=wp_vec7, device=device),
            wp.from_numpy(np.array([1.6], dtype=np.float32), dtype=wp.float32, device=device),
        )

        config = HumanoidRetargeterOnlineConfig(
            human_root_name=offline.config.human_root_name,
            scale_table=offline.config.scale_table,
            link_mapping=offline.config.link_mapping,
            solver=PopulationSolverConfig(stages=[Stage(0)], cuda_graph_mode="none"),
        )
        online = HumanoidRetargeterOnline(config, robot=g1_robot, device=device)
        online.warmup(len(motion))
        online.solve_numpy(motion, np.full(len(motion), 1.6, dtype=np.float32))

        np.testing.assert_array_equal(
            offline._T_world_target_wp.numpy(),
            online._targets_wp.numpy(),
        )
        np.testing.assert_array_equal(
            offline._T_world_base_target_wp.numpy(),
            online._base_target_wp.numpy(),
        )

    @pytest.mark.parametrize(  # the foot has the target, or is fixed to the link that has it
        ("target", "foot"),
        [("left_ankle_roll_link", "left_ankle_roll_link"), ("left_rubber_hand", "left_wrist_yaw_link")],
    )
    def test_foot_stays_put(self, g1_robot: Robot, device: str, target: str, foot: str):
        names = [g1_robot.spec.link_names[0], target, "right_wrist_yaw_link"]
        retargeter = _retargeter(g1_robot, names, device)
        retargeter.config.foot_links = [foot]
        retargeter.config.term("floor").points = {foot: np.zeros((1, 3))}  # (the floor term holds it)
        motion = _motion(g1_robot, names, 160, 2, device)
        motion[:, 1, :3] = [*motion[0, 1, :2], motion[:, :, 2].min()]  # the target stays put, the lowest
        q = retargeter.solve_numpy(motion[None])[0]
        T_world_link = g1_robot.forward_kinematics_numpy(q[:, 7:], q[:, :7], device="cpu")
        held = T_world_link[:, g1_robot.spec.link_names.index(foot), :2]  # held at its last moving joint
        np.testing.assert_allclose(held, np.broadcast_to(held[0], held.shape), atol=2e-3)  # where it landed

    @pytest.mark.regression("#880")
    def test_foot_over_the_lowest_target_is_not_held(self, g1_robot: Robot, device: str):
        """A still foot far over the clip's lowest target (a hand's, in a handstand) is not down."""
        names = [g1_robot.spec.link_names[0], "left_ankle_roll_link", "right_wrist_yaw_link"]
        retargeter = _retargeter(g1_robot, names, device)
        retargeter.config.foot_links = ["left_ankle_roll_link"]
        retargeter.config.term("floor").points = {"left_ankle_roll_link": np.zeros((1, 3))}
        motion = _motion(g1_robot, names, 160, 2, device)
        motion[:, 1, :3] = [*motion[0, 1, :2], motion[:, 2, 2].min() + 1.0]  # the foot stays put, 1 m over the hand
        retargeter.solve_numpy(motion[None])
        assert not retargeter._contact_wp.numpy().any()

    @pytest.mark.regression("#781")
    def test_solves_rooted_at_the_root_target(self, g1_robot: Robot, device: str):
        """Each retargeter solves rooted at the root target's link (G1's left ankle), its output at the robot's root."""
        names = ["left_ankle_roll_link", "torso_link", "right_wrist_yaw_link"]
        offline = _retargeter(g1_robot, names, device)
        mapping = {
            "human_root_name": offline.config.human_root_name,
            "scale_table": offline.config.scale_table,
            "link_mapping": offline.config.link_mapping,
        }
        stage = PopulationSolverConfig(stages=[Stage(0)], cuda_graph_mode="none")
        online = HumanoidRetargeterOnline(
            HumanoidRetargeterOnlineConfig(**mapping, solver=stage), g1_robot, device=device
        )
        trajectory = HumanoidTrajectoryRetargeter(HumanoidTrajectoryConfig(**mapping), robot=g1_robot, device=device)
        T_world_link = g1_robot.forward_kinematics_numpy(g1_robot.spec.midrange_q, device="cpu")  # base at the origin
        human = T_world_link[[g1_robot.spec.link_names.index(name) for name in names]].astype(np.float32)
        clip = np.repeat(human[None, None], 2, axis=1)
        online.warmup(1)
        for retargeter, q in (
            (offline, offline.solve_numpy(clip)[0]),
            (trajectory, trajectory.solve_numpy(clip)[0]),
            (online, online.solve_numpy(clip[0, :1])),
        ):
            assert retargeter._robot.spec.base_link_name == names[0]
            T_world_ankle = g1_robot.forward_kinematics_numpy(q[:, 7:], q[:, :7], device="cpu")[
                :, g1_robot.spec.link_names.index(names[0])
            ]
            xy_rotation = [0, 1, 3, 4, 5, 6]  # (lifted to the floor)
            np.testing.assert_allclose(
                T_world_ankle[:, xy_rotation], np.tile(human[0, xy_rotation], (len(q), 1)), atol=2e-2
            )

    @pytest.mark.regression("#723")
    def test_frame_iters_keep_window_starts(self, g1_robot: Robot, device: str):
        """A still clip on one iteration a frame matches the full solve: each window's start keeps `solver.max_iter`."""
        names = [g1_robot.spec.link_names[i * len(g1_robot.spec.link_names) // 3] for i in range(3)]
        full = _retargeter(g1_robot, names, device)
        full.config.solver = replace(full.config.solver, lm_lambda=1e3)  # (one iteration barely moves)
        fast = HumanoidRetargeterOffline(replace(full.config, frame_iters=1), robot=g1_robot, device=device)
        still = np.repeat(_motion(g1_robot, names, 1, 0, device), 2, axis=0)
        np.testing.assert_allclose(fast.solve_numpy(still[None]), full.solve_numpy(still[None]), atol=3e-2)

    def test_batch_matches_per_clip(self, g1_robot: Robot, device: str):
        if not wp.is_cuda_available():
            pytest.skip("offline batch equality is float-sensitive on the Warp CPU backend")
        names = [
            g1_robot.spec.link_names[0],
            g1_robot.spec.link_names[len(g1_robot.spec.link_names) // 3],
            g1_robot.spec.link_names[2 * len(g1_robot.spec.link_names) // 3],
        ]
        retargeter = _retargeter(g1_robot, names, device)
        motion_a = _motion(g1_robot, names, 16, 0, device)
        motion_b = _motion(g1_robot, names, 16, 1, device)

        qpos_a = retargeter.solve_numpy(motion_a[None])[0]
        single_optimizer = retargeter._optimizer
        retargeter.warmup(1, 16)
        assert retargeter._optimizer is single_optimizer
        qpos_b = retargeter.solve_numpy(motion_b[None])[0]
        assert retargeter._optimizer is single_optimizer
        batched_a, batched_b = retargeter.solve_numpy(np.stack([motion_a, motion_b]))
        assert retargeter._optimizer is not single_optimizer

        np.testing.assert_allclose(batched_a, qpos_a, atol=5e-3)
        np.testing.assert_allclose(batched_b, qpos_b, atol=5e-3)

    def test_variable_lengths_are_trimmed(self, g1_robot: Robot, device: str):
        names = [
            g1_robot.spec.link_names[0],
            g1_robot.spec.link_names[len(g1_robot.spec.link_names) // 3],
            g1_robot.spec.link_names[2 * len(g1_robot.spec.link_names) // 3],
        ]
        retargeter = _retargeter(g1_robot, names, device)
        short = _motion(g1_robot, names, 8, 2, device)
        long = _motion(g1_robot, names, 12, 3, device)

        padded, lengths = pad_clips([short, long])
        qpos = retargeter.solve_numpy(padded, valid_lengths=lengths)
        short_qpos, long_qpos = qpos[0, : len(short)], qpos[1]

        # padding gets no windows: each clip solves as if alone, its padded frames repeating its last
        np.testing.assert_allclose(short_qpos, retargeter.solve_numpy(short[None])[0], atol=1e-6)
        np.testing.assert_array_equal(qpos[0, len(short) :], np.repeat(short_qpos[-1:], len(long) - len(short), 0))
        assert short_qpos.shape == (8, 7 + g1_robot.spec.num_actuated_joints)
        assert long_qpos.shape == (12, 7 + g1_robot.spec.num_actuated_joints)
        assert np.isfinite(short_qpos).all()
        assert np.isfinite(long_qpos).all()

    def test_caller_owned_output(self, g1_robot: Robot, device: str):
        names = [g1_robot.spec.link_names[0], g1_robot.spec.link_names[len(g1_robot.spec.link_names) // 2]]
        retargeter = _retargeter(g1_robot, names, device)
        motion = _motion(g1_robot, names, 4, 5, device)
        retargeter.warmup(1, len(motion))
        out = wp.empty((1, len(motion), 7 + g1_robot.spec.num_actuated_joints), dtype=wp.float32, device=device)
        result = retargeter.solve(wp.from_numpy(motion[None], dtype=wp_vec7, device=device), out=out)
        assert result is out
        assert np.isfinite(out.numpy()).all()

    def test_orientations_read_overrides_when_asked(self, g1_robot: Robot, device: str):
        names = [g1_robot.spec.link_names[0], g1_robot.spec.link_names[len(g1_robot.spec.link_names) // 2]]
        retargeter = _retargeter(g1_robot, names, device)
        retargeter.config.term("orientations").T_world_target_arg = HumanoidContext.OVERRIDDEN_TARGETS
        motion = _motion(g1_robot, names, 4, 6, device)
        retargeter.warmup(1, len(motion))
        track = np.tile(np.float32([0.1, 0.2, 0.3, 0.0, 1.0, 0.0, 0.0]), (1, len(motion), 1))
        retargeter.solve(wp.from_numpy(motion[None], dtype=wp_vec7, device=device), target_overrides={names[1]: track})
        built = next(task for task in retargeter._tasks if task.name == "orientations")
        np.testing.assert_allclose(built.T_world_target.numpy()[:, 1], track[0], atol=1e-6)

    def test_trajectory_tracks_padded_clips_like_stepping(self, g1_robot: Robot, device: str):
        """The whole-clip solver tracks both clips of a padded batch, the short one's padding ignored, like stepping."""
        names = [
            g1_robot.spec.link_names[0],
            g1_robot.spec.link_names[len(g1_robot.spec.link_names) // 3],
            g1_robot.spec.link_names[2 * len(g1_robot.spec.link_names) // 3],
        ]
        stepping = _retargeter(g1_robot, names, device)
        config = HumanoidTrajectoryConfig(
            human_root_name=stepping.config.human_root_name,
            scale_table=stepping.config.scale_table,
            link_mapping=stepping.config.link_mapping,
        )
        config.solver = replace(config.solver, cuda_graph_mode="full" if device.startswith("cuda") else "none")
        config.term("positions").weight = dict.fromkeys(names, 10.0)
        cast(TrajectoryCost, config.term("orientations")).dense_term.weight = dict.fromkeys(names, 5.0)
        trajectory = HumanoidTrajectoryRetargeter(config, robot=g1_robot, device=device)
        padded, lengths = pad_clips([_motion(g1_robot, names, 8, 2, device), _motion(g1_robot, names, 12, 3, device)])
        links = [g1_robot.spec.link_names.index(name) for name in names]

        def error(qpos: np.ndarray, motion: np.ndarray) -> float:
            state = g1_robot.state(
                q=wp.from_numpy(qpos[:, 7:], dtype=wp.float32, device=device),
                T_world_base=wp.from_numpy(qpos[:, :7], dtype=wp_vec7, device=device),
            )
            positions = g1_robot.forward_kinematics(state).T_world_link.numpy()[:, links, :3]
            return float(np.linalg.norm(positions - motion[:, :, :3], axis=-1).mean())

        q_trajectory = trajectory.solve_numpy(padded, valid_lengths=lengths)
        q_stepping = stepping.solve_numpy(padded, valid_lengths=lengths)
        for clip, length in enumerate(lengths):
            stepping_error = error(q_stepping[clip, :length], padded[clip, :length])
            assert error(q_trajectory[clip, :length], padded[clip, :length]) < 1.2 * stepping_error + 2e-3


class TestRetargetingConfigSerialization:
    def test_online_yaml_preserves_nested_settings(self, tmp_path):
        from robokit.opt.gd.optimizer import GDOptimizerConfig
        from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
        from robokit.opt.sampler import RobertsSamplerConfig

        path = tmp_path / "online.yaml"
        for optimizer in (
            LMOptimizerConfig(lm_lambda=3.0, lambda_factor=7.0, rho_min=0.03),
            LMOptimizerConfig(linear_solver="cg", cg_tol=0.002, cg_max_iter=9),
            GDOptimizerConfig(optimizer_type="adam", learning_rate=0.003, weight_decay=0.02),
            LBFGSOptimizerConfig(history_len=5, line_search_alphas=(0.01, 0.5)),
        ):
            config = HumanoidRetargeterOnlineConfig(
                solver=PopulationSolverConfig(
                    stages=[Stage(4, 2, optimizer, sample_every=4), Stage(3, 1, optimizer)],
                    cuda_graph_mode="none",
                    use_early_stopping=False,
                    samplers=[RobertsSamplerConfig(var_key=VarKey.ROBOT, scale=(0.1, 0.3), seed=17)],
                ),
            )
            config.to_yaml(path)
            restored = HumanoidRetargeterOnlineConfig.from_yaml(path)
            restored.to_yaml(tmp_path / "restored.yaml")
            assert path.read_text() == (tmp_path / "restored.yaml").read_text()
            assert restored.solver.cuda_graph_mode == "none"
            assert restored.solver.stages == config.solver.stages
            assert type(restored.solver.optimizer[0]) is type(optimizer)
            assert restored.solver.optimizer[0] == optimizer

    def test_legacy_yaml_and_offline_roundtrip(self, tmp_path):
        from dataclasses import asdict

        path = tmp_path / "legacy.yaml"
        path.write_text(
            "cuda_graph_mode: none\nsolver:\n  num_iters: 7\n  num_candidates: [2, 1]\n  select_at: [4]\n  lm_lambda: [7.0, 1.0]\n"
        )
        online = HumanoidRetargeterOnlineConfig.from_yaml(path)
        assert online.solver.cuda_graph_mode == "none"
        assert online.solver.optimizer[0].lm_lambda == 7.0
        path.write_text("base_rest_weight: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\nmax_iter: 13\ncuda_graph_mode: iter\n")
        offline = HumanoidRetargeterOfflineConfig.from_yaml(path)
        assert offline.solver.max_iter == 13
        assert offline.solver.cuda_graph_mode == "full"
        assert (offline.solver.lambda_min, offline.solver.lambda_max, offline.solver.rho_min) == (1e-6, 1e6, 1e-4)
        assert offline.term("base_rest").base_weight == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        offline.to_yaml(path)
        expected_yaml = path.read_text()
        HumanoidRetargeterOfflineConfig.from_yaml(path).to_yaml(path)
        assert path.read_text() == expected_yaml
        assert asdict(HumanoidRetargeterOfflineConfig.from_yaml(path).solver) == asdict(offline.solver)

    def test_callable_schedule_cannot_be_silently_dropped(self, tmp_path):
        from robokit.opt.gd.optimizer import GDOptimizerConfig

        config = HumanoidRetargeterOnlineConfig(
            solver=PopulationSolverConfig(
                stages=[Stage(10, optimizer=GDOptimizerConfig(lr_schedule=lambda step, rate: rate / (step + 1)))]
            )
        )
        path = tmp_path / "online.yaml"
        path.write_text("existing config")
        with pytest.raises(ValueError, match="Callable"):
            config.to_yaml(path)
        assert path.read_text() == "existing config"
