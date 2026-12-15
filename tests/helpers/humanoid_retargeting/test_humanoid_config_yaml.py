"""Humanoid retargeting configs: legacy flat YAML keys, round trips, term lookup and serialization guards."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.interaction_mesh_cost import InteractionMeshCost
from robokit.helpers.humanoid_retargeting import (
    CorrespondenceEdge,
    HumanoidContext,
    HumanoidRetargeterOfflineConfig,
    HumanoidRetargeterOnlineConfig,
)
from robokit.robo import Robot


class TestOnlineConfigYaml:
    @staticmethod
    def _legacy() -> dict:
        """A flat pre-`terms` online YAML that sets every legacy key."""
        return {
            "human_root_name": "hips",
            "human_height_assumption": 1.7,
            "scale_table": {"hips": 0.9, "hand": 0.8},
            "link_mapping": {
                "base_link": {
                    "human_joint": "hips",
                    "position_offset": [0.0, 0.0, 0.1],
                    "rotation_offset": [1.0, 0.0, 0.0, 0.0],
                    "position_weight": 100.0,
                    "orientation_weight": 10.0,
                },
                "hand_link": {
                    "human_joint": "hand",
                    "position_offset": [0.0, 0.0, 0.0],
                    "rotation_offset": [0.0, 0.0, 0.0, 0.0],
                    "position_weight": 50.0,
                },
            },
            "position_limit_weight": 40.0,
            "velocity_limit_weight": 2.0,
            "scene_collision_weight": 5.0,
            "scene_collision_margin": 0.03,
            "self_collision_weight": 7.0,
            "self_collision_margin": 0.02,
            "smoothness_weight": [1.0, 2.0],
            "base_smoothness_weight": 0.5,
            "rest_weight": 0.25,
            "velocity_limit_dt": 0.02,
            "velocity_clamp_scale": 0.4,
            "collision_spheres_path": "spheres.yaml",
            "self_collision_max_active_pairs": 64,
            "velocity_limit_override": [3.0, 4.0],
            "position_limit_mode": "abs",
            "per_dof_limit_mask": {"j1": 0.5},
            "limit_warmup_frames": 12,
            "correspondence_edges": [
                {
                    "origin_link": "base_link",
                    "task_link": "hand_link",
                    "origin_joint": "hips",
                    "task_joint": "hand",
                    "weight": 3.0,
                },
                {"origin_link": "hand_link", "task_link": "base_link", "origin_joint": "hand", "task_joint": "hips"},
            ],
            "interaction": {"laplacian_weight": 25.0},
            "cuda_graph_mode": "none",
        }

    def _check_legacy(self, config: HumanoidRetargeterOnlineConfig):
        """Every legacy key lands on the setting or term attribute it names."""
        assert (config.human_root_name, config.human_height_assumption) == ("hips", 1.7)
        assert config.scale_table == {"hips": 0.9, "hand": 0.8}
        np.testing.assert_allclose(config.link_mapping["base_link"].position_offset, [0.0, 0.0, 0.1], atol=1e-7)
        assert config.link_mapping["hand_link"].human_joint == "hand"
        assert config.term("target").position_weight == {"base_link": 100.0, "hand_link": 50.0}
        assert config.term("target").orientation_weight == {"base_link": 10.0, "hand_link": 0.0}
        limit = config.term("position_limit")
        assert (limit.weight, limit.residual_mode, limit.mask, limit.warmup_frames) == (40.0, "abs", {"j1": 0.5}, 12)
        assert config.term("velocity_limit").weight == 2.0
        assert (config.term("collision").weight, config.term("collision").margin) == (5.0, 0.03)
        self_collision = config.term("self_collision")
        assert (self_collision.weight, self_collision.margin, self_collision.max_active_pairs) == (7.0, 0.02, 64)
        assert (config.term("smoothness").weight, config.term("smoothness").base_weight) == ([1.0, 2.0], 0.5)
        assert config.term("rest").weight == 0.25
        assert (config.velocity_limit_dt, config.velocity_clamp_scale) == (0.02, 0.4)
        assert str(config.collision_spheres_path) == "spheres.yaml"
        assert list(config.velocity_limit_override or []) == [3.0, 4.0]
        assert config.correspondence_edges == [
            CorrespondenceEdge("base_link", "hand_link", "hips", "hand"),
            CorrespondenceEdge("hand_link", "base_link", "hand", "hips"),
        ]
        assert config.term("correspondence").weight == [3.0, 1.0]
        (interaction,) = config.interaction_terms
        assert isinstance(interaction, InteractionMeshCost)
        assert (interaction.name, interaction.weight) == ("interaction", 25.0)
        assert interaction.robot_link_indices is HumanoidContext.TARGET_LINKS
        assert config.solver.cuda_graph_mode == "none"
        assert config.solver.num_candidates == HumanoidRetargeterOnlineConfig().solver.num_candidates

    def test_legacy_config_round_trips(self, tmp_path: Path):
        """Saving a legacy-loaded config writes `terms` that restore the same settings, and saving again is stable."""
        legacy, saved, again = tmp_path / "legacy.yaml", tmp_path / "saved.yaml", tmp_path / "again.yaml"
        legacy.write_text(yaml.safe_dump(self._legacy()))
        HumanoidRetargeterOnlineConfig.from_yaml(legacy).to_yaml(saved)
        assert "terms" in yaml.safe_load(saved.read_text())
        restored = HumanoidRetargeterOnlineConfig.from_yaml(saved)
        self._check_legacy(restored)
        restored.to_yaml(again)
        assert again.read_text() == saved.read_text()

    def test_task_lookup_and_guards(self, g1_robot: Robot):
        """`add` chains; duplicate names and missing terms raise; built (robot-bound) terms refuse to serialize."""
        for config in (HumanoidRetargeterOnlineConfig(), HumanoidRetargeterOfflineConfig()):
            extra = ConfigurationCost(weight=2.0)
            assert config.add(extra, name="extra") is config
            assert config.term("extra") is extra
            with pytest.raises(ValueError, match="Duplicate term name 'rest'"):
                config.add(ConfigurationCost(weight=1.0), name="rest")
            with pytest.raises(KeyError, match="No term named 'missing'"):
                config.term("missing")
        config = HumanoidRetargeterOnlineConfig()
        config.term("rest").robot = g1_robot
        with pytest.raises(ValueError, match="Serialize term templates before building them"):
            config.to_dict()


class TestOfflineConfigYaml:
    def test_legacy_flat_keys(self, tmp_path: Path):
        """Flat offline keys set the default trajectory terms and top-level solver keys join `solver`."""
        legacy = {
            "self_collision_weight": 3.0,
            "self_collision_margin": 0.02,
            "joint_smoothness_weight": 15.0,
            "root_position_smoothness_weight": 8.0,
            "root_orientation_smoothness_weight": 4.0,
            "limit_weight": 50.0,
            "rest_weight": 0.5,
            "velocity_limit_weight": 2.0,
            "lm_lambda": 0.7,
            "solver": {"max_iter": 9},
        }
        (tmp_path / "offline.yaml").write_text(yaml.safe_dump(legacy))
        config = HumanoidRetargeterOfflineConfig.from_yaml(tmp_path / "offline.yaml")
        assert (config.term("self_collision").weight, config.term("self_collision").margin) == (3.0, 0.02)
        assert config.term("smoothness").weight == 15.0
        np.testing.assert_array_equal(config.term("smoothness").base_weight, [8.0] * 3 + [4.0] * 3)
        assert config.term("position_limit").weight == 50.0
        assert config.term("rest").weight == 0.5
        assert config.term("velocity_limit").weight == 2.0
        assert (config.solver.lm_lambda, config.solver.max_iter) == (0.7, 9)
        assert HumanoidRetargeterOfflineConfig().term("smoothness").base_weight.tolist() == [10.0] * 3 + [5.0] * 3
