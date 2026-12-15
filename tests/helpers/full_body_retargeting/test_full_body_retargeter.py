"""Full-body retargeting of a synthetic ParaHome clip on the fixture Hub's G1 + Inspire: hands, body, room, grasps."""

from dataclasses import replace
from typing import Dict

import numpy as np
import pytest

from robokit.helpers.full_body_retargeting import (
    FullBodyClip,
    FullBodyRetargeter,
    FullBodyRetargetingConfig,
    HandTrajectory,
    solve_grasp_refine,
)
from robokit.helpers.hand_retargeting.presets import inspire as inspire_preset
from robokit.robo import Robot
from robokit.xform.numpy import inverse_tf_mat, pose7_to_tf_mat


pytestmark = pytest.mark.torch


@pytest.fixture(scope="module")
def retargeter() -> FullBodyRetargeter:
    """The default recipe with 10-iteration body, hand and arm passes, on the CPU."""
    config = FullBodyRetargetingConfig()
    config.body = replace(config.body, solver=replace(config.body.solver, max_iter=10))
    config.hand_pass = replace(config.hand_pass, solver=replace(config.hand_pass.solver, max_iter=10))
    config.grasp_hand_pass = replace(config.grasp_hand_pass, solver=replace(config.grasp_hand_pass.solver, max_iter=10))
    config.contact_refine = replace(config.contact_refine, solver=replace(config.contact_refine.solver, max_iter=10))
    config.arm_snap_trajectory_iters = 10
    return FullBodyRetargeter(config, device="cpu")


def _trajectories(retargeter: FullBodyRetargeter, clip: FullBodyClip, num_frames: int) -> Dict[str, HandTrajectory]:
    """Each hand held at its midrange fingers, its base on the hand's object track."""
    return {
        side: HandTrajectory(
            np.tile(retargeter.hand_robot(side).spec.midrange_q, (num_frames, 1)).astype(np.float32),
            clip.hands[side].T_world_object[:num_frames],
        )
        for side in clip.sides
    }


def _columns(robot: Robot, prefix: str) -> np.ndarray:
    """qpos columns of the body joints whose names start with `prefix`."""
    return 7 + np.array([i for i, n in enumerate(robot.spec.actuated_joint_names) if n.startswith(prefix)])


class TestFullBodyRetargeter:
    def test_hand_models_guard_the_fingertips(self, retargeter: FullBodyRetargeter):
        """Each standalone hand adds a tip-radius sphere at every fingertip, with spheres grouped by link name."""
        tips = [
            inspire_preset.spec.target_link_names[f"{finger}_tip"]
            for finger in ("thumb", "index", "middle", "ring", "pinky")
        ]
        for side in ("right", "left"):
            spec = retargeter.hand_robot(side).spec
            owners = [spec.link_names[i] for i in spec.collision_spheres_link_indices]
            assert owners == sorted(owners)
            for tip in tips:
                rows = [i for i, owner in enumerate(owners) if owner == tip]
                assert any(
                    np.isclose(spec.collision_sphere_radii[i], 0.005)
                    and not spec.local_collision_sphere_centers[i].any()
                    for i in rows
                )

    def test_solve_packs_body_hands_and_object(self, retargeter: FullBodyRetargeter, cup_clip: FullBodyClip):
        """The packed clip holds a unit base rotation, limited joints, palms near the hand pass and the cup track."""
        qpos = retargeter.solve(cup_clip, max_frames=5)
        body = retargeter.body_robot
        dofs = body.spec.num_actuated_joints
        assert qpos.shape == (5, 7 + dofs + 7)
        assert np.isfinite(qpos).all()
        np.testing.assert_allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-5)
        np.testing.assert_array_equal(qpos[:, 7 + dofs :], cup_clip.hands["right"].T_world_object[:5])
        limits = body.spec.actuated_joint_limits.astype(np.float32)
        assert np.all((qpos[:, 7 : 7 + dofs] >= limits[:, 0]) & (qpos[:, 7 : 7 + dofs] <= limits[:, 1]))
        T_world_link = body.forward_kinematics_via_matrix_numpy(qpos[:, 7 : 7 + dofs], pose7_to_tf_mat(qpos[:, :7]))
        for side in ("right", "left"):
            track = cup_clip.hands[side]
            packed = retargeter.solve_hand_pass(side, track, 5)
            T_world_native = pose7_to_tf_mat(track.T_world_object[:5]) @ inverse_tf_mat(
                pose7_to_tf_mat(track.T_native_object[:5])
            )
            palm = (T_world_native @ pose7_to_tf_mat(packed[:, :7]))[:, :3, 3]
            body_palm = T_world_link[:, body.spec.link_names.index(f"{side[0].upper()}_hand_base_link"), :3, 3]
            assert np.linalg.norm(body_palm - palm, axis=1).max() < 0.1

    def test_external_trajectories_set_the_fingers(self, retargeter: FullBodyRetargeter, cup_clip: FullBodyClip):
        """Given hand trajectories become the body's finger joints; a partial set leaves the other hand to its pass."""
        trajectories = _trajectories(retargeter, cup_clip, 4)
        body = retargeter.body_robot
        right, left = _columns(body, "R_"), _columns(body, "L_")
        both = retargeter.solve(cup_clip, max_frames=4, hand_trajectories=trajectories)
        np.testing.assert_allclose(both[:, right], trajectories["right"].q, atol=1e-6)
        np.testing.assert_allclose(both[:, left], trajectories["left"].q, atol=1e-6)
        partial = retargeter.solve(
            cup_clip, 4, hand_trajectories={"right": trajectories["right"]}, scene_clearance=True
        )
        np.testing.assert_allclose(partial[:, right], trajectories["right"].q, atol=1e-6)
        assert not np.allclose(partial[:, left], trajectories["left"].q, atol=1e-3)

    def test_batch_trims_each_clip(self, retargeter: FullBodyRetargeter, cup_clip: FullBodyClip):
        """Batched clips keep their lengths, joint limits, fingers and object; a far room keeps those and the base."""
        trajectories = _trajectories(retargeter, cup_clip, 4)
        first, second = retargeter.solve_batch([cup_clip, cup_clip], [trajectories] * 2, valid_lengths=[4, 3])
        dofs = retargeter.body_robot.spec.num_actuated_joints
        assert (first.shape, second.shape) == ((4, 7 + dofs + 7), (3, 7 + dofs + 7))
        limits = retargeter.body_robot.spec.actuated_joint_limits.astype(np.float32)
        q = np.concatenate([first, second])[:, 7 : 7 + dofs]
        assert np.all((q >= limits[:, 0]) & (q <= limits[:, 1]))
        right = _columns(retargeter.body_robot, "R_")
        np.testing.assert_allclose(second[:, right], trajectories["right"].q[:3], atol=1e-6)
        np.testing.assert_array_equal(second[:, 7 + dofs :], cup_clip.hands["right"].T_world_object[:3])
        plain = retargeter.solve_batch([cup_clip], [trajectories], valid_lengths=[4])[0]
        cleared = retargeter.solve_batch([cup_clip], [trajectories], valid_lengths=[4], scene_clearance=True)[0]
        kept = np.r_[0:7, right, _columns(retargeter.body_robot, "L_"), 7 + dofs : 14 + dofs]
        np.testing.assert_allclose(cleared[:, kept], plain[:, kept], atol=1e-5)

    def test_grasp_refine_holds_the_cup(self, retargeter: FullBodyRetargeter, cup_clip: FullBodyClip):
        """A 12-frame cup run is held still by the thumb and fingers once blended in; the free hand never holds."""
        result = solve_grasp_refine(cup_clip, retargeter, max_frames=12)
        dofs = retargeter.body_robot.spec.num_actuated_joints
        assert result.qpos.shape == (12, 7 + dofs + 7)
        np.testing.assert_array_equal(result.qpos[:, 7 + dofs :], cup_clip.hands["right"].T_world_object[:12])
        assert sorted(result.contact_masks) == ["left", "right"]
        assert not result.contact_masks["left"].any()
        mask = result.contact_masks["right"]
        held = np.flatnonzero(mask.any(axis=1))
        assert len(held) > 0
        assert held.tolist() == list(range(held[0], 12))  # held from the end of the blend-in to the clip's end
        assert mask[held][:, :2].any(axis=1).all()  # every held frame opposes the thumb
        assert mask[held][:, 2:].any(axis=1).all()
        contacts = result.contacts_world["right"][held]
        np.testing.assert_allclose(contacts, np.broadcast_to(contacts[:1], contacts.shape), atol=1e-5)
        assert result.targets_world["right"].shape == (12, 10, 3)
