"""Shipped humanoid presets map onto their own robots."""

import importlib
import pkgutil

import numpy as np
import pytest

from robokit.costs.dense.self_collision_cost import compute_active_collision_pairs
from robokit.helpers.humanoid_retargeting import (
    HumanoidRetargeterOfflineConfig,
    HumanoidRetargeterOnlineConfig,
    presets,
)
from robokit.xform.numpy import quaternion_apply


MODULES = [m.name for m in pkgutil.iter_modules(presets.__path__) if not m.name.startswith("_")]
mujoco = pytest.importorskip("mujoco")
# the fixtures' MJCF came from MuJoCo 3.17's writer, whose attributes older MuJoCo rejects (Apollo's `input`)
MJCF = tuple(int(v) for v in mujoco.__version__.split(".")[:2]) >= (3, 17)


class TestPresets:
    @pytest.mark.parametrize("name", MODULES)
    def test_presets_name_robot_links(self, name: str):
        """Each preset's links (or link mapping) name links of the robot it loads."""
        module = importlib.import_module(f"{presets.__name__}.{name}")
        configs = [
            v
            for v in vars(module).values()
            if isinstance(v, (HumanoidRetargeterOfflineConfig, HumanoidRetargeterOnlineConfig))
        ]
        assert configs
        robots = {}
        for config in configs:
            if config.urdf_path.endswith(".xml") and not MJCF:
                pytest.skip("its MJCF fixture needs MuJoCo 3.17")
            key = (config.urdf_path, str(config.collision_spheres_path))
            robots[key] = robots.get(key) or config.load_robot()
            assert set(config.links.values()) | set(config.link_mapping) <= set(robots[key].spec.link_names)

    def test_joint_limits_narrow_the_solve_only(self):
        """`joint_limits` bound the solve within the URDF's; the robot that scores keeps the URDF's."""
        from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOffline
        from robokit.helpers.humanoid_retargeting.presets.g1 import G1_ARM_LIMITS, g1_smplx

        retargeter = HumanoidRetargeterOffline(g1_smplx, device="cpu")
        urdf, solve = retargeter.robot.spec, retargeter._robot.spec
        for name, (lower, upper) in G1_ARM_LIMITS.items():
            i = urdf.actuated_joint_names.index(name)
            bounds = max(lower, urdf.actuated_joint_limits[i, 0]), min(upper, urdf.actuated_joint_limits[i, 1])
            np.testing.assert_allclose(solve.actuated_joint_limits[solve.actuated_joint_names.index(name)], bounds)
        assert (urdf.actuated_joint_limits != solve.actuated_joint_limits).any()

    @pytest.mark.regression("#710")
    @pytest.mark.parametrize("name", MODULES)
    def test_sc_presets_clear_at_rest(self, name: str):
        """No sphere pair an `_sc` preset's term keeps overlaps at rest: the robot's ignore list skips those."""
        module = importlib.import_module(f"{presets.__name__}.{name}")
        for config in [v for k, v in vars(module).items() if k.endswith("_smplx_sc")]:
            robot = config.load_robot()
            s = robot.spec
            link = s.collision_spheres_link_indices
            ignored = {(int(a), int(b)) for a, b in s.self_collision_ignored_pairs}
            ignored |= {(b, a) for a, b in ignored}
            pairs = [(i, j) for i, j in compute_active_collision_pairs(s) if (link[i], link[j]) not in ignored]
            i, j = np.array(pairs).T
            T = robot.forward_kinematics_numpy(
                np.zeros((1, s.num_actuated_joints)), np.array([[0, 0, 0, 1, 0, 0, 0.0]])
            )
            c = T[0, link, :3] + quaternion_apply(T[0, link, 3:], s.local_collision_sphere_centers)
            r = s.collision_sphere_radii
            assert (np.linalg.norm(c[i] - c[j], axis=1) - r[i] - r[j]).min() >= 0
