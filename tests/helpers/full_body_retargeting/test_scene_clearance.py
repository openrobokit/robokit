"""Scene clearance on a synthetic five-link humanoid: core spheres leave the scene, support and limbs stay put."""

from dataclasses import replace

import numpy as np
import pytest
import trimesh

from robokit.helpers.full_body_retargeting import FullBodyClip, SceneGeometry
from robokit.helpers.full_body_retargeting.scene_clearance import apply_scene_clearance
from robokit.robo import Robot
from robokit.smplx import SMPLX_JOINT_NAMES
from robokit.xform.numpy import pose7_to_tf_mat


pytestmark = pytest.mark.torch


@pytest.fixture(scope="module")
def clearance_robot(tmp_path_factory: pytest.TempPathFactory) -> Robot:
    """A pelvis with a pitching torso (one 0.1 m sphere 0.4 m up), fixed feet and hands, and one finger joint."""
    fixed = {
        "left_ankle_roll_link": "0 0.1 -0.8",
        "right_ankle_roll_link": "0 -0.1 -0.8",
        "L_hand_base_link": "0 0.3 0",
        "R_hand_base_link": "0 -0.3 0",
    }
    links = ["pelvis", "torso_link", "R_index_link", *fixed]
    joints = [
        (
            '<joint name="waist_pitch_joint" type="revolute"><parent link="pelvis"/><child link="torso_link"/>'
            '<axis xyz="0 1 0"/><limit lower="-1.5" upper="1.5" effort="1" velocity="1"/></joint>'
        ),
        (
            '<joint name="R_index_joint" type="revolute"><parent link="R_hand_base_link"/><child link="R_index_link"/>'
            '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
        ),
    ]
    joints += [
        f'<joint name="{link}_mount" type="fixed"><parent link="pelvis"/><child link="{link}"/><origin xyz="{xyz}"/></joint>'
        for link, xyz in fixed.items()
    ]
    urdf = tmp_path_factory.mktemp("clearance") / "robot.urdf"
    link_xml = "".join(f'<link name="{name}"/>' for name in links)
    urdf.write_text(f'<robot name="clearance">{link_xml}{"".join(joints)}</robot>')
    raw = Robot.load(urdf)
    sphere_links = ["torso_link", "left_ankle_roll_link", "R_index_link"]
    return Robot(
        replace(
            raw.spec,
            local_collision_sphere_centers=np.array([[0.0, 0.0, 0.4], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], np.float32),
            collision_sphere_radii=np.full(3, 0.1, np.float32),
            collision_spheres_link_indices=np.array([raw.spec.link_names.index(n) for n in sphere_links], np.int32),
        )
    )


def _clip(box_x: np.ndarray, spine2: np.ndarray) -> FullBodyClip:
    """Frames with a 0.4 m box centered at `(box_x[t], 0, 0.4)` and the human spine2 at `spine2[t]`."""
    num_frames = len(box_x)
    human = np.zeros((num_frames, 55, 7), np.float32)
    human[..., :3] = [-5.0, 0.0, 1.0]
    human[:, SMPLX_JOINT_NAMES.index("spine2"), :3] = spine2
    T_world_part = np.zeros((1, num_frames, 7), np.float32)
    T_world_part[0, :, 0], T_world_part[0, :, 2], T_world_part[0, :, 3] = box_x, 0.4, 1.0
    scene = SceneGeometry(["shelf"], [trimesh.creation.box((0.4, 0.4, 0.4))], T_world_part, np.array([True]))
    return FullBodyClip(T_native_human=human, human_height=1.7, scale=1.0, fps=30, hands={}, scene=scene)


def _penetration(robot: Robot, qpos: np.ndarray, box_x: np.ndarray) -> np.ndarray:
    """Depth of the torso sphere inside each frame's box, 0 when clear."""
    T = robot.forward_kinematics_via_matrix_numpy(qpos[:, 7:], pose7_to_tf_mat(qpos[:, :7]))
    center = T[:, robot.spec.link_names.index("torso_link")] @ np.array([0.0, 0.0, 0.4, 1.0])
    q = np.abs(center[:, :3] - np.stack([box_x, np.zeros_like(box_x), np.full_like(box_x, 0.4)], 1)) - 0.2
    signed = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
    return np.maximum(0.1 - signed, 0.0)


class TestSceneClearance:
    def test_ejects_the_core_per_frame(self, clearance_robot: Robot):
        """The penetrated frame bends the torso out of its box; the clear frame keeps its waist, base and finger."""
        robot = clearance_robot
        box_x = np.array([0.25, 0.8], np.float32)
        qpos = np.zeros((2, 7 + robot.spec.num_actuated_joints), np.float32)
        qpos[:, 3] = 1.0
        finger = 7 + robot.spec.actuated_joint_names.index("R_index_joint")
        qpos[:, finger] = 0.3
        waist = 7 + robot.spec.actuated_joint_names.index("waist_pitch_joint")
        qpos[1, waist] = -0.3  # clear of the box, so its current pose is kept rather than the zero pose
        before = _penetration(robot, qpos, box_x)
        out = apply_scene_clearance(robot, _clip(box_x, np.array([[-5.0, 0.0, 1.0]] * 2)), qpos, "cpu")
        after = _penetration(robot, out, box_x)
        np.testing.assert_allclose(before, [0.05, 0.0], atol=1e-6)
        assert after[0] < 0.01
        assert after[1] == 0.0
        assert out[0, waist] < -0.05
        assert abs(out[1, waist] + 0.3) < 1e-3
        np.testing.assert_allclose(out[:, :7], qpos[:, :7], atol=1e-5)
        np.testing.assert_allclose(out[:, finger], 0.3, atol=1e-6)
        assert (qpos[0, waist], qpos[1, waist]) == (0.0, np.float32(-0.3))  # the input is not modified

    @pytest.mark.regression("#495")
    def test_output_stays_within_joint_limits(self, clearance_robot: Robot):
        """A frame held past a joint limit comes back at the limit, since the clearance IK's limit cost is soft."""
        robot = clearance_robot
        qpos = np.zeros((2, 7 + robot.spec.num_actuated_joints), np.float32)
        qpos[:, 3] = 1.0
        waist = 7 + robot.spec.actuated_joint_names.index("waist_pitch_joint")
        qpos[1, waist] = -1.7  # 0.2 past the lower limit, leaning away from the box
        clip = _clip(np.array([0.25, 0.8], np.float32), np.array([[-5.0, 0.0, 1.0]] * 2))
        out = apply_scene_clearance(robot, clip, qpos, "cpu")
        assert out[1, waist] == np.float32(-1.5)
