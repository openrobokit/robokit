"""Humanoid retargeters: input validation, height scaling, velocity clamps, resets and interaction-mesh retargeting."""

from dataclasses import replace
from typing import Dict, Tuple

import numpy as np
import pytest
import trimesh

from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import (
    HumanoidRetargeterOnline,
    HumanoidRetargeterOnlineConfig,
    LinkMapping,
)
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_interaction
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.robo import Robot


def _online_config(links: Dict[str, str], clamp: float = 0.0, stages: int = 3) -> HumanoidRetargeterOnlineConfig:
    """Track `{robot_link: human_joint}` on one candidate, with only the position limit as a regularizer."""
    zero, identity = np.zeros(3, np.float32), np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    config = HumanoidRetargeterOnlineConfig(
        link_mapping={link: LinkMapping(joint, zero, identity) for link, joint in links.items()},
        velocity_clamp_scale=clamp,
        velocity_limit_override=[1.0] * 29,
        solver=PopulationSolverConfig(
            stages=[Stage(stages, optimizer=LMOptimizerConfig(lm_lambda=1.0))], cuda_graph_mode="none"
        ),
    )
    for name in ("smoothness", "velocity_limit"):
        config.term(name).weight = 0.0
    config.term("smoothness").base_weight = 0.0
    config.term("position_limit").warmup_frames = 0
    config.term("target").position_weight = dict.fromkeys(links, 100.0)
    config.term("target").orientation_weight = {
        link: 20.0 if joint == "pelvis" else 0.0 for link, joint in links.items()
    }
    return config


def _frame(*positions: np.ndarray) -> np.ndarray:
    """One `(1, joints, 7)` human frame at `positions`, unrotated."""
    frame = np.zeros((1, len(positions), 7), dtype=np.float32)
    frame[0, :, :3] = positions
    frame[0, :, 3] = 1.0
    return frame


class TestInteractionRetargeting:
    @staticmethod
    def _setup(g1_robot: Robot) -> Tuple[Robot, HumanoidRetargeterOnlineConfig, WarpScene]:
        """`g1_interaction` on three links, one wrist sphere per side and one object mesh in the scene."""
        robot = Robot(
            replace(
                g1_robot.spec,
                local_collision_sphere_centers=np.zeros((2, 3), dtype=np.float32),
                collision_sphere_radii=np.full(2, 0.03, dtype=np.float32),
                collision_spheres_link_indices=np.array(
                    [g1_robot.link_names.index(f"{side}_wrist_yaw_link") for side in ("left", "right")], dtype=np.int32
                ),
            )
        )
        config = replace(
            g1_interaction,
            link_mapping={
                "pelvis": LinkMapping("Pelvis"),
                "left_wrist_yaw_link": LinkMapping("L_Wrist"),
                "right_wrist_yaw_link": LinkMapping("R_Wrist"),
            },
        )
        box = trimesh.creation.box((0.1, 0.1, 0.1)).apply_translation((0.6, 0.0, 0.1))
        scene = WarpScene(1, "cpu").add("mesh", [box])
        return robot, config, scene

    def test_setup_errors(self, g1_robot: Robot):
        """Interaction needs a scene with exactly one mesh, one candidate and batch size 1."""
        robot, config, scene = self._setup(g1_robot)
        with pytest.raises(RuntimeError, match="interaction is not enabled"):
            _ = HumanoidRetargeterOnline(
                _online_config({"pelvis": "pelvis"}), robot=robot, device="cpu"
            ).interaction_task
        with pytest.raises(ValueError, match="weighted scene collision term requires scene"):
            HumanoidRetargeterOnline(config, robot=robot, device="cpu")
        no_collision = replace(config, terms=[t for t in config.terms if t.name != "collision"])
        with pytest.raises(ValueError, match="interaction retargeting requires scene"):
            HumanoidRetargeterOnline(no_collision, robot=robot, device="cpu")
        boxes = WarpScene(1, "cpu").add("box", np.full((1, 3), 0.05))
        with pytest.raises(ValueError, match="requires one scene mesh"):
            HumanoidRetargeterOnline(no_collision, robot=robot, scene=boxes, device="cpu")
        wide = replace(config, solver=PopulationSolverConfig(stages=[Stage(2, 2), Stage(1, 1)]))
        with pytest.raises(AssertionError, match="one stage with one candidate"):
            HumanoidRetargeterOnline(wide, robot=robot, scene=scene, device="cpu")
        helper = HumanoidRetargeterOnline(config, robot=robot, scene=scene, device="cpu")
        with pytest.raises(ValueError, match="supports batch_size=1"):
            helper.warmup(2)
