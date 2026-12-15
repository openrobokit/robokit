"""The YAM wrist camera identifies the selected cube in each world."""

from dataclasses import replace

import pytest


pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env  # noqa: E402
from robokit.tasks.gripper.lift import LIFT_CUBES, LIFT_RGB, Target  # noqa: E402
from robokit.tasks.gripper.tabletop_cube import SO101_CUBE_PICK  # noqa: E402


class TestLiftVision:
    @pytest.mark.regression("#599")
    def test_target_accepts_a_single_cube_scene(self):
        with wp.ScopedDevice("cpu"):
            env = Env(replace(SO101_CUBE_PICK, num_envs=2, physics="mujoco"))
            try:
                env.reset(seed=13)
                target = env.component(Target)
                torch.testing.assert_close(target.cube_position(), env.sim.entity("cube").data.root_link_pos_w)
            finally:
                env.close()

    def test_partial_reset_keeps_other_cube_color(self):
        """Only the reset world's cube changes color."""
        with wp.ScopedDevice("cpu"):
            env = Env(replace(LIFT_RGB, num_envs=2))
            try:
                env.reset(seed=13)
                colors = wp.to_torch(env.sim.model.geom_rgba)[:, env.sim.mjm.geom("cube").id, :3]
                previous = colors.clone()
                env.reset(seed=14, options={"reset_mask": torch.tensor([True, False])})
                assert not torch.equal(previous[0], colors[0])
                torch.testing.assert_close(previous[1], colors[1])
            finally:
                env.close()

    def test_mask_tracks_selected_cube(self):
        """The mask and precision reward follow the selected cube while the depth image stays fixed."""
        with wp.ScopedDevice("cpu"):
            env = Env(replace(LIFT_CUBES, num_envs=2))
            try:
                sim = env.sim
                wrist = sim.mjm.camera("robot/camera_d405").id
                data = sim.data.torch
                origin = data.cam_xpos[:, wrist].clone()
                axes = data.cam_xmat[:, wrist].clone()
                mask = torch.ones(2, dtype=torch.bool)
                orientation = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, 4)
                target = env.component(Target)
                for index, cube in enumerate(target.cubes):
                    position = origin - 0.17 * axes[:, :, 2] + (index - 1) * 0.06 * axes[:, :, 0]
                    cube.write_root_link_pose_to_sim(torch.cat([position, orientation], dim=1), mask)
                sim.forward()
                target.selected.zero_()
                target.target.copy_(target.cubes[0].data.root_link_pos_w)
                first = target.camera_pixels(env, mode="segmentation")
                at_goal = target.lift(env, std=0.05, reach=False)
                target.selected.fill_(2)
                last = target.camera_pixels(env, mode="segmentation")
                far_from_goal = target.lift(env, std=0.05, reach=False)
                assert first[:, 1].sum() > 0
                assert last[:, 1].sum() > 0
                assert (first[:, 1] * last[:, 1]).sum() == 0
                torch.testing.assert_close(first[:, 0], last[:, 0])
                torch.testing.assert_close(at_goal, torch.ones_like(at_goal))
                assert (far_from_goal < 0.1).all()
            finally:
                env.close()
