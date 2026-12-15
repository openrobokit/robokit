"""Calibrator render data, settings, input checks and solve loop on CPU, a pose prior standing in for image terms."""

from typing import Any, Mapping

import numpy as np
import pytest
import warp as wp

from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.lie.se3 import se3_from_matrix
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.robo import Robot


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

hec = pytest.importorskip("robokit.helpers.hand_eye_calibration")

K = torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]])
Q = torch.tensor([[0.3, -0.4], [-0.2, 0.5]])


def _prior(T: torch.Tensor) -> ConfigurationCost:
    """A camera pose prior toward `T`, the term the solve loop minimizes in place of mask alignment."""
    xyz_wxyz = se3_from_matrix(wp.from_torch(T[None].contiguous(), dtype=wp.mat44)).numpy()[0]
    return ConfigurationCost(T_world_base_rest=xyz_wxyz, include_joints=False)


class _Recorder(ConfigurationCost):
    """A pose prior that keeps the context of each level it is resolved for, as a mask term receives it."""

    def resolve(self, var_values: Any, context: Mapping):
        self.contexts.append(dict(context))
        super().resolve(var_values, context)


class TestHandEyeCalibratorSolve:
    @pytest.fixture(autouse=True)
    def init_warp(self):
        wp.init()

    @pytest.mark.parametrize(
        ("config", "options", "observations", "match"),
        [
            ({}, {}, {"target_masks": None, "q": None}, "no data stored"),
            ({}, {}, {"q": None}, "pass q"),
            ({"optimize_q": True}, {}, {"q": torch.zeros(2, 2)}, "one finite initial q"),
            ({"optimize_q": True}, {}, {"q": torch.tensor([float("nan"), 0.0])}, "one finite initial q"),
            ({"optimize_q": True}, {}, {"q": torch.tensor([5.0, 0.0])}, "within joint limits"),
            ({}, {"target_link_names": []}, {}, "cannot be empty"),
            ({}, {"target_link_names": [["arm"], ["hand"], ["base"]]}, {}, "3 target link groups for 2"),
            ({}, {"render_link_names": ["base"], "target_link_names": ["arm"]}, {}, r"not rendered: \['arm'\]"),
            ({"candidate_metric": "iou"}, {}, {"target_masks": None, "target_depths": "ones"}, "IoU candidate"),
            ({"optimize_q": True, "offset": True}, {}, {"q": torch.zeros(2)}, "shared model-offset"),
            ({"optimize_q": True, "prior": True}, {}, {"q": torch.zeros(2)}, "needs a MaskAlignmentNormalEqCost"),
            ({}, {}, {"target_keypoints": torch.zeros(2, 1, 2)}, "keypoints require optimize_q"),
            ({"depth": True}, {}, {}, "no target_depths"),
            ({"optimize_camera": False}, {}, {}, "enable optimize_q, optimize_camera or a model-offset term"),
        ],
    )
    def test_rejects_invalid_observations(
        self, mesh_robot: Robot, config: dict, options: dict, observations: dict, match: str
    ):
        config = dict(config)
        if config.pop("offset", False):
            config["terms"] = [hec.mask_alignment_cost.MaskAlignmentOffsetCost(offset_joints=[0, 1])]
        if config.pop("prior", False):
            config["terms"] = [_prior(torch.eye(4))]
        if config.pop("depth", False):
            config.update(levels=[hec.PyramidLevel(1, 0.0, 2, use_depth=True)], solver=PopulationSolverConfig())
        helper = hec.HandEyeCalibrator(hec.HandEyeCalibratorConfig(**config), mesh_robot, K, 64, 64, **options)
        inputs = {"target_masks": torch.ones(2, 64, 64), "q": Q, **observations}
        if isinstance(inputs.get("target_depths"), str):
            inputs["target_depths"] = torch.ones(2, 64, 64)
        with pytest.raises(ValueError, match=match):
            helper.solve(torch.eye(4), **inputs)


class TestCalibratorPyramid:
    @pytest.mark.parametrize("with_masks", [False, True])
    def test_levels_downscale_the_observations(self, mesh_robot: Robot, with_masks: bool):
        """Coarse levels keep the largest views and their links, average masks, stride-sample depths and rescale K."""
        wp.init()
        depths = torch.zeros(3, 128, 128)
        depths[0, 10:30, 10:30], depths[1, :60, :60], depths[2, 50:90, 50:90] = 1.0, 1.2, 0.8
        depths[:, 1::2] = 0.0  # holes on odd rows, which averaging would bleed into the depths
        masks = (depths > 0).float() if with_masks else None
        intrinsics = K.repeat(3, 1, 1)
        intrinsics[:, 0, 0] += torch.tensor([0.0, 10.0, 20.0])
        q, weights = torch.tensor([[0.1, 0.0], [0.2, 0.1], [0.3, 0.2]]), torch.tensor([1.0, 2.0, 3.0])
        recorder = _Recorder(T_world_base_rest=np.array([0, 0, 0, 1, 0, 0, 0.0]), include_joints=False)
        recorder.contexts = []
        config = hec.HandEyeCalibratorConfig(
            levels=[hec.PyramidLevel(4, 1.0, 2, obs_subset_size=2), hec.PyramidLevel(1, 0.0, 2, use_depth=True)],
            solver=PopulationSolverConfig(stages=[Stage(1, 2), Stage(1, 1)]),
            terms=[recorder],
        )
        groups = [["arm"], ["hand", "finger"], ["base"]]  # the links each view's target shows
        helper = hec.HandEyeCalibrator(config, mesh_robot, intrinsics, 128, 128, target_link_names=groups)
        helper.solve(torch.eye(4), target_masks=masks, target_depths=depths, observation_weights=weights, q=q)
        C, (coarse, fine) = hec.HandEyeContext, recorder.contexts
        views = [1, 2]  # the two largest robot areas
        full = (depths > 0).float() if masks is None else masks
        scaled = intrinsics[views].clone()
        scaled[:, :2] /= 4
        expected_coarse = {
            C.HEIGHT: 32,
            C.Q: q[views],
            C.CAMERA_INTRINSIC: scaled,
            C.OBSERVATION_WEIGHTS: weights[views] * 16,
            C.TARGET_DEPTHS: None,
            C.LINK_POSES: hec.build_robot_render_data(mesh_robot, q)[0][views],
            C.TARGET_MASKS: torch.nn.functional.avg_pool2d(full[views, None], 4)[:, 0]
            if with_masks
            else (depths[views, 2::4, 2::4] > 0).float(),
        }
        shown = torch.tensor([[0, 0, 1, 0, 0], [0, 0, 0, 1, 1], [0, 1, 0, 0, 0]], dtype=torch.bool)  # background first
        expected_coarse[C.TARGET_LINK_MASK] = shown[views]
        expected_fine = {C.HEIGHT: 128, C.Q: q, C.CAMERA_INTRINSIC: intrinsics, C.OBSERVATION_WEIGHTS: weights}
        expected_fine[C.TARGET_LINK_MASK] = shown
        expected_fine.update({C.TARGET_DEPTHS: depths, C.TARGET_MASKS: full})
        for context, expected in ((coarse, expected_coarse), (fine, expected_fine)):
            for key, value in expected.items():
                if value is None or isinstance(value, int):
                    assert context[key] == value, key
                else:
                    torch.testing.assert_close(context[key], value, msg=str(key))
