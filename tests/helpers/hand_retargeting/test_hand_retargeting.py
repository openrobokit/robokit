"""Public hand-retargeting configuration and preset invariants."""

from dataclasses import is_dataclass, replace

import numpy as np
import pytest
import warp as wp

from robokit.assets.robots.end_effectors import (
    ability_hand,
    allegro_hand,
    inspire_hand,
    leap_hand,
    paxini_hand,
    schunk_hand,
    shadow_hand,
    sharpa_hand,
    wuji_hand_2_2,
    xhand,
)
from robokit.helpers.hand_retargeting import HandRetargeterOffline, HandRetargeterOnline, config, presets
from robokit.opt.population_solver import Stage
from robokit.robo import Robot
from robokit.utils.ee_coord_utils import MANO_LEFT_HAND_COORD_SPEC
from robokit.xform.numpy import quaternion_apply, quaternion_invert


_PRESET_MODULES = (
    presets.ability,
    presets.allegro,
    presets.barrett,
    presets.dclaw,
    presets.inspire,
    presets.leap,
    presets.paxini,
    presets.shadow,
    presets.sharpa,
    presets.svh,
    presets.xarm7_ability,
    presets.xarm7_mano,
    presets.wuji,
    presets.xarm7_xhand,
    presets.xhand,
)


class TestHandRetargetingPresets:
    """Preset metadata stays unit-testable; one fixture robot covers solver wiring."""

    def test_public_config_dataclasses(self) -> None:
        public_dataclasses = {
            name
            for name in config.__all__
            if is_dataclass(getattr(config, name)) and getattr(config, name).__module__ == config.__name__
        }
        assert public_dataclasses == {
            "HandRetargeterOfflineConfig",
            "HandRetargeterOnlineConfig",
            "HandSpec",
            "HandTrajectoryConfig",
        }

    def test_all_named_topologies_are_internally_consistent(self) -> None:
        targets = set(presets.TARGET_NAMES)
        for module in _PRESET_MODULES:
            for name in module.__all__:
                value = getattr(module, name)
                if isinstance(value, config.HandSpec):
                    assert (
                        set(value.target_names) <= targets
                    )  # all 21, or a subset (`spider_<hand>`: the wrist and tips)
                    assert set(value.target_link_names) <= targets
                    assert value.root_target_name in value.target_link_names
                    assert set(value.contact_target_names) <= targets
                elif isinstance(value, config.HandRetargeterOnlineConfig):
                    # presets list only their active terms, so either vector term may be absent
                    weights = {term.name: term.weight for term in value.terms if term.name in ("vectors", "directions")}
                    vectors, directions = weights.get("vectors", {}), weights.get("directions", {})
                    assert {target for pair in (*vectors, *directions) for target in pair[2:]} <= targets
                    assert set(value.pinch_correspondences) <= set(vectors)

    @pytest.mark.regression("#669")
    def test_root_axes_match_the_hand_assets(self) -> None:
        for module, asset in (
            (presets.allegro, allegro_hand),
            (presets.leap, leap_hand),
            (presets.shadow, shadow_hand),
            (presets.sharpa, sharpa_hand),
        ):
            robot = Robot.load(str(asset.URDF_PATH_RIGHT), load_meshes=False)
            T_world_link = robot.forward_kinematics_numpy(np.zeros(robot.spec.num_actuated_joints, np.float32))
            names = (asset.MOUNT_LINK_NAME_RIGHT, module.spec.target_link_names[module.spec.root_target_name])
            q_wxyz_mount, q_wxyz_root = (T_world_link[robot.link_names.index(name), 3:] for name in names)
            assert abs(q_wxyz_mount @ q_wxyz_root) > 1 - 1e-5, module.__name__  # the root link has the mount's axes
            assert module.spec.root_link_coord_spec == asset.EE_COORD_SPEC_RIGHT, module.__name__

    @pytest.mark.regression("#739")
    def test_root_axes_match_each_hand(self) -> None:
        """Each spec's palm axis leaves the palm, its fingers axis runs up the fingers; left ones target MANO's left."""
        for module, asset in (
            (presets.ability, ability_hand),
            (presets.allegro, allegro_hand),
            (presets.inspire, inspire_hand),
            (presets.leap, leap_hand),
            (presets.paxini, paxini_hand),
            (presets.shadow, shadow_hand),
            (presets.sharpa, sharpa_hand),
            (presets.svh, schunk_hand),
            (presets.wuji, wuji_hand_2_2),
            (presets.xhand, xhand),
        ):
            for side, spec in (("right", module.spec), ("left", module.spec_left)):
                robot = Robot.load(str(getattr(asset, f"URDF_PATH_{side.upper()}")), load_meshes=False)
                T_world_link = robot.forward_kinematics_numpy(np.zeros(robot.spec.num_actuated_joints, np.float32))
                tips = [f"{f}_tip" for f in ("thumb", "index", "middle", "ring", "pinky")]
                tips = [name for name in tips if name in spec.target_link_names]
                root, thumb, *four = (
                    T_world_link[robot.link_names.index(spec.target_link_names[name])]
                    for name in (spec.root_target_name, *tips)
                )
                centre = np.mean(four, axis=0)[:3] - root[:3]
                fingers, thumb_side = quaternion_apply(
                    quaternion_invert(root[3:]), np.stack([centre, thumb[:3] - root[:3] - centre])
                )
                fingers /= np.linalg.norm(fingers)
                palm = np.cross(fingers, thumb_side) if side == "left" else np.cross(thumb_side, fingers)
                axes, name = spec.root_link_coord_spec, f"{module.__name__} {side}"
                assert axes.four_fingers_up_vec @ fingers > 0.8, name
                assert axes.palm_forward_vec @ palm / np.linalg.norm(palm) > 0.8, name
            assert module.spec_left.target_coord_spec == MANO_LEFT_HAND_COORD_SPEC, module.__name__

    def test_fixture_topology_resolves_and_solves(self, shadow_hand_robot: Robot) -> None:
        robot = shadow_hand_robot
        spec = presets.shadow.spec
        assert set(spec.target_link_names.values()) <= set(robot.spec.link_names)

        online = presets.shadow.online
        damping = online.solver.optimizer  # the final segment's, when it varies per segment
        online_solver = replace(
            online.solver, stages=[Stage(optimizer=damping[-1] if damping else None)], cuda_graph_mode="none"
        )
        online_helper = HandRetargeterOnline(replace(online, solver=online_solver), robot, spec, device="cpu")
        online_helper.warmup(1)
        online_helper.solve(wp.zeros((1, len(spec.target_names), 3), dtype=wp.float32, device="cpu"))

        offline_helper = HandRetargeterOffline(
            replace(presets.shadow.offline, solver=online_solver), robot, spec, device="cpu"
        )
        offline_helper.warmup(1, 3)
        points = wp.zeros((1, 3, len(spec.target_names), 3), dtype=wp.float32, device="cpu")
        root_quat_wxyz = np.zeros((1, 3, 4), dtype=np.float32)
        root_quat_wxyz[:, :, 0] = 1.0
        offline_helper.solve(points, wp.from_numpy(root_quat_wxyz, dtype=wp.float32, device="cpu"))
