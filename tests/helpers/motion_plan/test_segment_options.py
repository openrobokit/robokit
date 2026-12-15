import dataclasses
from io import StringIO
from typing import List

import numpy as np
import pytest
import warp as wp
import yourdfpy

from robokit.geom import WarpScene
from robokit.helpers.motion_plan import Segment, SequenceMotionPlanner, presets
from robokit.robo import Robot


pytestmark = pytest.mark.torch
TOOLS = ("a_tool", "b_tool")
# two planar xy arms 1 m apart, each with a 0.1 m sphere on its tool; arm a also has a finger that moves no tool
URDF = """<robot name="arms"><link name="base"/><link name="a_x"/><link name="a_tool"/><link name="a_finger"/>
<link name="b_mount"/><link name="b_x"/><link name="b_tool"/>
<joint name="ax" type="prismatic"><parent link="base"/><child link="a_x"/><axis xyz="1 0 0"/>
<limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
<joint name="ay" type="prismatic"><parent link="a_x"/><child link="a_tool"/><axis xyz="0 1 0"/>
<limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
<joint name="af" type="prismatic"><parent link="a_tool"/><child link="a_finger"/><axis xyz="0 0 1"/>
<limit lower="0" upper="0.04" effort="10" velocity="1"/></joint>
<joint name="bm" type="fixed"><parent link="base"/><child link="b_mount"/><origin xyz="1 0 0"/></joint>
<joint name="bx" type="prismatic"><parent link="b_mount"/><child link="b_x"/><axis xyz="1 0 0"/>
<limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
<joint name="by" type="prismatic"><parent link="b_x"/><child link="b_tool"/><axis xyz="0 1 0"/>
<limit lower="-2" upper="2" effort="10" velocity="1"/></joint></robot>"""
SPHERES = """collision_spheres:
  a_tool:
    - center: [0, 0, 0]
      radius: 0.1
  b_tool:
    - center: [0, 0, 0]
      radius: 0.1
"""
BOX_CENTER = (0.0, -0.8, 0.0)  # an obstacle in scene 0 only, away from every test's path


def _T(x: float, y: float) -> np.ndarray:
    """A pose `(7,)` in the arms' plane."""
    return np.array([x, y, 0.0, 1.0, 0.0, 0.0, 0.0], np.float32)


@pytest.fixture(scope="module")
def planner(tmp_path_factory: pytest.TempPathFactory) -> SequenceMotionPlanner:
    """The planner, one retry round, on the two-arm robot over two scenes (box in 0)."""
    spheres = tmp_path_factory.mktemp("arms") / "spheres.yaml"
    spheres.write_text(SPHERES)
    robot = Robot.load(yourdfpy.URDF.load(StringIO(URDF)), load_collision_spheres=True, collision_spheres_path=spheres)
    T_world_box = np.eye(4, dtype=np.float32)
    T_world_box[:3, 3] = BOX_CENTER
    poses = wp.array([T_world_box], wp.mat44, device="cpu")
    scene = WarpScene(2, "cpu").add("box", np.full((1, 3), 0.15), np.array([0, 1, 1]), poses=poses)
    config = presets.build_pose_goal_config(
        num_timesteps=40, dt=0.1, max_iter=30, num_candidates=4, max_retries=1, use_cuda_graph=False
    )
    return SequenceMotionPlanner(config, robot, list(TOOLS), scene=scene, device="cpu")


def _test_plan(planner: SequenceMotionPlanner, segments: List[Segment]) -> tuple:
    """Plan from rest and check it: joints in limits, spheres apart, each goal reached.

    Returns:
        The plan, its joints and each frame's tool positions `(frames, 2, 3)`.
    """
    robot = planner.robot
    result = planner.solve_numpy(np.zeros(robot.num_actuated_joints, np.float32), segments)
    q, frames = result.q_traj[0], result.segment_frames
    assert frames is not None
    lower, upper = robot.spec.actuated_joint_limits.T
    assert np.all((q >= lower - 1e-5) & (q <= upper + 1e-5))
    links = [robot.link_names.index(t) for t in TOOLS]
    tools = robot.forward_kinematics_numpy(q)[:, links, :3]
    assert np.linalg.norm(tools[:, 0] - tools[:, 1], axis=-1).min() > 0.2  # the two spheres never touch
    for s in segments:
        for link, T in s.goal.items():
            assert np.linalg.norm(tools[frames[s.name][1], TOOLS.index(link)] - T[:3]) < 2e-3, s.name
    return result, q, tools


class TestSegmentOptions:
    def test_hold_moves_joints_while_its_links_stay(self, planner: SequenceMotionPlanner):
        """A hold keeps tool a still at its goal while its finger closes to the value by the hold's end."""
        segments = [
            Segment({"a_tool": _T(0.3, 0.4)}, "a out", hold=0.5, joints={"af": 0.03}),
            Segment({"a_tool": _T(0.0, 0.0)}, "a home"),
            Segment({"b_tool": _T(1.0, 0.3)}, "b out"),
        ]
        result, q, tools = _test_plan(planner, segments)
        until = result.segment_frames["a out"][1]
        arrive = max(f for f in result.waypoint_indices if f < until)  # the move's end, where the hold starts
        finger = planner.robot.spec.actuated_joint_names.index("af")
        assert abs(q[until, finger] - 0.03) < 1e-3
        assert abs(q[arrive, finger]) < 1e-3
        assert np.linalg.norm(tools[arrive : until + 1, 0] - _T(0.3, 0.4)[:3], axis=-1).max() < 2e-3

    @pytest.mark.parametrize("line_weight", [0.0, 1.0e4])
    def test_line_path_keeps_its_tool_on_a_straight_line(self, planner: SequenceMotionPlanner, line_weight: float):
        """Tool a's line segment keeps it within 5 mm of the straight line to its goal, held or timed by a stage."""
        if line_weight > 0.0:  # the first stage times the line on the line term, the finetune holds it there
            config = dataclasses.replace(planner.config, line_weight=line_weight)
            planner = SequenceMotionPlanner(config, planner.robot, list(TOOLS), scene=planner._scene, device="cpu")
        segments = [Segment({"a_tool": _T(0.3, 0.0)}, "a line", path="line"), Segment({"b_tool": _T(1.0, 0.3)}, "b")]
        result, _, tools = _test_plan(planner, segments)
        a, z = result.segment_frames["a line"]
        moved, chord = tools[a : z + 1, 0] - tools[a, 0], _T(0.3, 0.0)[:3] - tools[a, 0]
        off = np.linalg.norm(moved - np.outer(moved @ chord, chord) / (chord @ chord), axis=-1)
        assert off.max() < 5e-3
