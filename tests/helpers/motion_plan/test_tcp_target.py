from pathlib import Path

import numpy as np
import pytest
import warp as wp
from test_attached_objects import _box_clearance  # pytest puts this directory on the path
from test_waypoints import build_planner

from robokit.geom import WarpScene
from robokit.geom.covering_spheres import _compute_covering_spheres
from robokit.helpers.motion_plan import AttachedObject, Segment, SequenceMotionPlanner
from robokit.robo import Robot


pytestmark = pytest.mark.torch


class TestToolCenterPoint:
    def test_plan_brings_a_fixed_tcp_link_to_its_goal_and_carries_its_parents_box(self, tmp_path: Path):
        """A TCP 0.15 m below the tool is the target link; a box the tool holds above it still clears the obstacle."""
        spheres = tmp_path / "spheres.yaml"
        spheres.write_text("collision_spheres:\n  tool:\n    - center: [0, 0, 0]\n      radius: 0.05\n")
        T_world_obstacle = np.eye(4, dtype=np.float32)
        T_world_obstacle[1, 3] = 0.4
        scene = WarpScene(1, "cpu").add(
            "box", np.full((1, 3), 0.2), poses=wp.array([T_world_obstacle], wp.mat44, device="cpu")
        )
        config = build_planner(spheres=spheres, scene=scene, collision=1000.0, attached_spheres=32).config
        T_tool_tcp = np.eye(4)
        T_tool_tcp[1, 3] = -0.15  # below the tool, opposite the box: the box sits 0.3 m up in the TCP's frame
        robot = Robot(build_planner(spheres=spheres).robot.spec.add_fixed_link("tcp", "tool", T_tool_tcp))
        planner = SequenceMotionPlanner(config, robot, "tcp", scene=scene, device="cpu")
        T_world_goal = np.eye(4, dtype=np.float32)
        T_world_goal[:2, 3] = (1.0, -0.15)  # the tool at (1, 0)
        T_tool_box = np.eye(4)
        T_tool_box[1, 3] = 0.15
        box = AttachedObject("tool", "box", (0.05, 0.15, 0.05), T_tool_box)  # reaches 0.3 m up, into the obstacle
        clearance = []
        for carry in (None, box):
            q = planner.solve_numpy(np.array([-1.0, 0.0]), [Segment({"tcp": T_world_goal}, carry=carry)]).q_traj[0]
            T_world_tcp = robot.forward_kinematics_numpy(q[-1:].astype(np.float32))[0, robot.link_names.index("tcp")]
            np.testing.assert_allclose(T_world_tcp[:3], T_world_goal[:3, 3], atol=1e-3)
            box_spheres = _compute_covering_spheres("box", box.size, T_tool_box)
            clearance.append(_box_clearance(q, box_spheres, np.array([0.0, 0.4, 0.0]), np.full(3, 0.2)))
        assert clearance[0] < -0.05 < 0.0 < clearance[1]
