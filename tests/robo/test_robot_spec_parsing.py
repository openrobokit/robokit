import json
import logging
from pathlib import Path

import numpy as np
import pytest
from robot_descriptions.loaders.yourdfpy import load_robot_description

from robokit.robo import Robot
from robokit.robo.robot_spec import JointType, RobotSpec, load_link_points
from robokit.xform.numpy import pose7_to_tf_mat


BRANCHED_URDF = """<robot name="arm_hand">
  <link name="base"/><link name="l1"/><link name="palm"/><link name="ff"/><link name="mf"/>
  <joint name="a1" type="revolute"><parent link="base"/><child link="l1"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="palm_fixed" type="fixed"><parent link="l1"/><child link="palm"/><origin xyz="0 0 0.1"/></joint>
  <joint name="f1" type="revolute"><parent link="palm"/><child link="ff"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="f2" type="prismatic"><parent link="palm"/><child link="mf"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="0.1" effort="1" velocity="1"/></joint>
</robot>"""


class TestUrdfDefaults:
    def test_missing_limits_fall_back(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
        """Joints without limits get sampling-safe ranges and a 10 rad/s cap; unsupported types become fixed."""

        def joint(name: str, kind: str, parent: str, child: str, extra: str = "") -> str:
            return (
                f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
                f'<axis xyz="0 0 1"/>{extra}</joint>'
            )

        limit = '<limit lower="-2" upper="2" effort="1" velocity="3"/>'
        urdf = (
            '<robot name="d">'
            + "".join(f'<link name="l{i}"/>' for i in range(6))
            + joint("rev", "revolute", "l0", "l1")
            + joint("cont", "continuous", "l1", "l2")
            + joint("pri", "prismatic", "l2", "l3")
            + joint("novel", "revolute", "l3", "l4", '<limit lower="-2" upper="2" effort="1"/>')
            + joint("plan", "planar", "l4", "l5", limit)
            + "</robot>"
        )
        monkeypatch.setattr(logging.getLogger("robokit"), "handlers", [caplog.handler])  # it does not propagate
        with caplog.at_level(logging.WARNING, logger="robokit"):
            spec = RobotSpec.parse(urdf)
        np.testing.assert_allclose(spec.joint_limits[:4], [[-np.pi, np.pi], [-np.pi, np.pi], [-1, 1], [-2, 2]])
        np.testing.assert_allclose(spec.joint_velocity_limits, [10, 10, 10, 10, 3])
        assert spec.joint_types.tolist() == [JointType.REVOLUTE] * 2 + [JointType.PRISMATIC, JointType.REVOLUTE, 0]
        np.testing.assert_array_equal(spec.joint_twists[4], np.zeros(6))
        np.testing.assert_array_equal(spec.joint_axes[4], np.zeros(3))
        warned = caplog.text
        assert "'rev' (revolute) has no specified limits" in warned
        assert "'pri' (prismatic)" in warned
        assert "'cont'" not in warned  # continuous joints are unbounded by definition
        assert "'novel' (revolute) has no specified velocity limit" in warned
        assert "Unsupported joint type planar for joint 'plan'" in warned


class TestSpecStructure:
    def test_kinematic_tree_and_repr(self):
        """The tree prints each link under its parent with its joint's name and type."""
        robot = Robot.load(BRANCHED_URDF)
        tree = "└── base\n  └── l1 (a1, R)\n    └── palm (palm_fixed, F)\n      ├── ff (f1, R)\n      └── mf (f2, P)\n"
        assert robot.spec.kinematic_tree_str == tree
        header = "RobotSpec(name=arm_hand, num_actuated_joints=3, num_links=5)\n"
        assert str(robot.spec) == repr(robot.spec) == header + tree
        assert repr(robot) == "Robot(name=arm_hand, num_actuated_joints=3, num_links=5)\n" + tree
        assert robot.spec.num_nonfixed_joints == 3
        assert robot.spec.nonfixed_joint_names == ["a1", "f1", "f2"]

    def test_rerooted_keeps_link_poses(self):
        """G1 re-rooted at its left ankle keeps its joints, link indices, and each link's pose in the ankle's frame."""
        robot = Robot.load(load_robot_description("g1_description"))
        rerooted = Robot(robot.spec.rerooted("left_ankle_roll_link"))
        assert rerooted.spec.base_link_name == "left_ankle_roll_link"
        assert rerooted.spec.actuated_joint_names == robot.spec.actuated_joint_names
        assert rerooted.spec.link_names[: robot.spec.num_links] == robot.spec.link_names
        limits = robot.spec.actuated_joint_limits
        q = np.random.default_rng(0).uniform(limits[:, 0], limits[:, 1], (8, len(limits))).astype(np.float32)
        T_world_link = pose7_to_tf_mat(robot.forward_kinematics_numpy(q, device="cpu"))
        T_ankle_link = (
            np.linalg.inv(T_world_link[:, [robot.spec.link_names.index("left_ankle_roll_link")]]) @ T_world_link
        )
        T_rerooted = pose7_to_tf_mat(rerooted.forward_kinematics_numpy(q, device="cpu"))
        np.testing.assert_allclose(T_rerooted[:, : robot.spec.num_links], T_ankle_link, atol=1e-5)

    def test_load_link_points(self, tmp_path: Path):
        """Link points flatten in file order, keep only known (and kept) links, and must not come out empty."""
        path = tmp_path / "points.json"
        path.write_text(json.dumps({"ff": [[0, 0, 0.01]], "ghost": [[9, 9, 9]], "mf": [[0, 0.01, 0], [0, 0.02, 0]]}))
        names = RobotSpec.parse(BRANCHED_URDF).link_names
        points, indices = load_link_points(names, path)
        np.testing.assert_allclose(points, [[0, 0, 0.01], [0, 0.01, 0], [0, 0.02, 0]])
        assert points.dtype == np.float32
        assert indices.tolist() == [3, 4, 4]
        points, indices = load_link_points(names, path, keep_link_names=["mf"])
        assert indices.tolist() == [4, 4]
        with pytest.raises(ValueError, match="No link points found"):
            load_link_points(names, path, keep_link_names=["palm"])
