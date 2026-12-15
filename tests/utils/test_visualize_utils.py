from unittest.mock import MagicMock

import numpy as np
import pytest
import trimesh

from robokit.utils.visualize_utils import ViserBatchUrdf, ViserHandSkeleton, ViserMjcf


MJCF = """
<mujoco model="visualizer_test">
  <worldbody>
    <body name="driver_body">
      <joint name="driver" type="hinge"/>
      <geom type="sphere" size="0.1"/>
    </body>
    <body name="dependent_body">
      <joint name="dependent" type="slide" axis="1 0 0"/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
  <equality>
    <joint joint1="dependent" joint2="driver" polycoef="0.05 0.5 0 0 0"/>
  </equality>
</mujoco>
"""


class TestViserBatchUrdf:
    def test_api_and_scaling(self):
        robot = MagicMock()
        robot.spec.link_names = ["base"]
        robot.spec.link_visual_geometries = {"base": trimesh.Scene(trimesh.creation.box())}
        robot.spec.actuated_joint_names = ["joint"]
        robot.spec.actuated_joint_limits = np.array([[-1.0, 1.0]])

        state = MagicMock()
        state.T_world_link.numpy.return_value = np.array([[[11.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]])
        state.T_world_base.numpy.return_value = np.array([[10.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
        robot.state.return_value = state
        robot.forward_kinematics.return_value = state

        handle = MagicMock(visible=True)
        target = MagicMock()
        target.scene.add_batched_meshes_simple.return_value = handle
        visualizer = ViserBatchUrdf(target, robot, batch_size=1, scale=2.0)

        T_world_base = np.array([[10.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        visualizer.update_cfg(configuration=np.zeros((1, 1)), T_world_base=T_world_base)

        assert target.scene.add_batched_meshes_simple.call_args.kwargs["flat_shading"] is True
        assert visualizer.get_actuated_joint_names() == ("joint",)
        np.testing.assert_allclose(handle.batched_positions, [[12.0, 0.0, 0.0]])
        visualizer.show_visual = False
        assert not visualizer.show_visual


class TestViserBatchUrdfLinks:
    def test_skips_empty_links_colors_and_removes(self):
        """Only links with vertices get a handle, named under the root; limits are floats by joint name."""
        robot = MagicMock()
        robot.spec.link_names = ["base", "bare", "empty_scene", "empty_mesh", "tip"]
        robot.spec.link_visual_geometries = {
            "base": trimesh.Scene(trimesh.creation.box()),
            "empty_scene": trimesh.Scene(),
            "empty_mesh": trimesh.Scene(trimesh.Trimesh()),
            "tip": trimesh.Scene(trimesh.creation.icosphere(radius=0.1)),
        }
        robot.spec.actuated_joint_names = ["a", "b"]
        robot.spec.actuated_joint_limits = np.array([[-1, 2], [0, 3]], dtype=np.int64)
        handles = [MagicMock(), MagicMock()]
        target = MagicMock()
        target.scene.add_batched_meshes_simple.side_effect = handles
        visualizer = ViserBatchUrdf(
            target, robot, batch_size=3, root_node_name="/robot/", mesh_color_override=(1, 0.5, 0)
        )
        calls = target.scene.add_batched_meshes_simple.call_args_list
        assert [call.args[0] for call in calls] == ["/robot/base", "/robot/tip"]
        np.testing.assert_array_equal(calls[0].kwargs["batched_colors"], [255, 127, 0])
        assert calls[1].kwargs["batched_positions"].shape == (3, 3)
        assert visualizer.get_actuated_joint_limits() == {"a": (-1.0, 2.0), "b": (0.0, 3.0)}
        assert visualizer.show_visual
        visualizer.remove()
        assert all(handle.remove.called for handle in handles)
        assert not visualizer.show_visual


class TestViserHandSkeleton:
    def test_bones_follow_keypoints(self):
        """20 bones join the 21 keypoints into a tree rooted at the wrist, each fingertip four bones out."""
        target = MagicMock()
        skeleton = ViserHandSkeleton(target, name="/left", color=(1, 2, 3), position=(0.1, 0.0, 0.0))
        target.scene.add_frame.assert_called_once_with("/left", show_axes=False, position=(0.1, 0.0, 0.0))
        name, keypoints, colors = target.scene.add_point_cloud.call_args.args
        assert (name, keypoints.shape) == ("/left/keypoints", (21, 3))
        np.testing.assert_array_equal(colors, np.full((21, 3), (1, 2, 3)))
        keypoints = np.random.default_rng(0).normal(size=(21, 3))
        skeleton.update(keypoints)
        points, bones = target.scene.add_point_cloud.return_value, target.scene.add_line_segments.return_value
        np.testing.assert_array_equal(points.points, keypoints)
        assert bones.points.shape == (20, 2, 3)
        index = {tuple(point): i for i, point in enumerate(keypoints)}
        children = {}
        for start, end in bones.points:
            children.setdefault(index[tuple(start)], []).append(index[tuple(end)])
        depth, frontier = {0: 0}, [0]
        while frontier:
            node = frontier.pop()
            for child in children.get(node, []):
                depth[child] = depth[node] + 1
                frontier.append(child)
        assert len(depth) == 21
        assert [depth[tip] for tip in (4, 8, 12, 16, 20)] == [4] * 5
        skeleton.visible = False
        assert (points.visible, bones.visible, skeleton.visible) == (False, False, False)


class TestViserMjcf:
    def test_api_limits_and_mimic(self):
        pytest.importorskip("mujoco")
        handles = [MagicMock(), MagicMock()]
        target = MagicMock()
        target.scene.add_mesh_trimesh.side_effect = handles
        visualizer = ViserMjcf(target, MJCF)

        assert visualizer.get_actuated_joint_names() == ("driver",)
        assert visualizer.get_actuated_joint_limits()["driver"] == pytest.approx((-np.pi, np.pi))

        visualizer.update_cfg(np.array([0.6]))
        assert handles[1].position[0] == pytest.approx(0.35)

        with pytest.raises(ValueError, match="Expected configuration shape"):
            visualizer.update_cfg(np.empty(0))

    def test_normalizes_authored_root_transform(self):
        pytest.importorskip("mujoco")
        target = MagicMock()
        target.scene.add_mesh_trimesh.return_value = MagicMock()
        visualizer = ViserMjcf(
            target,
            '<mujoco><worldbody><body pos="1 2 3"><geom type="sphere" size=".1"/></body></worldbody></mujoco>',
            keep_world_link=False,
        )

        np.testing.assert_allclose(visualizer._nodes[0].position, np.zeros(3), atol=1e-7)

    def test_primitives_joints_and_visibility(self):
        """Each primitive becomes a matching mesh, planes are skipped, and collision-only bodies stay visible."""
        pytest.importorskip("mujoco")
        added = []
        target = MagicMock()
        target.scene.add_mesh_trimesh.side_effect = lambda name, mesh: (
            added.append((name, mesh, MagicMock())) or added[-1][2]
        )
        visualizer = ViserMjcf(
            target,
            """<mujoco><compiler angle="radian"/><asset><mesh name="tet" vertex="0 0 0 0.1 0 0 0 0.1 0 0 0 0.1"/></asset><worldbody>
<geom type="plane" size="1 1 0.1"/>
<body name="arm"><joint name="hinge" type="hinge" range="-0.5 1.0" limited="true"/>
  <geom type="box" size="0.1 0.2 0.3" contype="0" conaffinity="0"/><geom type="cylinder" size="0.1 0.2"/></body>
<body name="slider" pos="1 0 0"><joint name="slide" type="slide"/>
  <geom type="capsule" size="0.05 0.1"/><geom type="ellipsoid" size="0.1 0.2 0.3"/></body>
<body name="ball" pos="0 1 0"><joint type="ball"/><geom type="mesh" mesh="tet" contype="0" conaffinity="0"/></body>
</worldbody></mujoco>""",
        )
        assert visualizer.get_actuated_joint_names() == ("hinge", "slide")
        assert visualizer.get_actuated_joint_limits() == {"hinge": (-0.5, 1.0), "slide": (-1.0, 1.0)}
        assert [name for name, _, _ in added] == [f"/geom_{i}" for i in range(1, 6)]
        extents = [added[i][1].extents for i in (0, 1, 3)]
        np.testing.assert_allclose(extents, [[0.2, 0.4, 0.6], [0.2, 0.2, 0.4], [0.2, 0.4, 0.6]], atol=1e-6)
        capsule = added[2][1].vertices  # its tessellation varies by trimesh version: check its surface instead
        axis = np.stack([np.zeros(len(capsule)), np.zeros(len(capsule)), capsule[:, 2].clip(-0.1, 0.1)], axis=1)
        np.testing.assert_allclose(np.linalg.norm(capsule - axis, axis=1), 0.05, atol=1e-6)
        np.testing.assert_allclose(added[2][1].bounds[:, 2], [-0.15, 0.15], atol=1e-6)
        assert (len(added[4][1].vertices), len(added[4][1].faces)) == (4, 4)
        nodes = [node for _, _, node in added]
        assert [node.visible for node in nodes] == [True, False, True, True, True]
        visualizer.show_visual, visualizer.show_collision = False, True
        assert (visualizer.show_visual, visualizer.show_collision) == (False, True)
        assert [node.visible for node in nodes] == [False, True, True, True, False]
        np.testing.assert_allclose(nodes[2].position, [1.0, 0.0, 0.0], atol=1e-7)
        visualizer.update_cfg(np.array([0.0, 0.25]))
        np.testing.assert_allclose(nodes[2].position, [1.0, 0.0, 0.25], atol=1e-7)  # slides along z
        visualizer.remove()
        assert all(node.remove.called for node in nodes)
