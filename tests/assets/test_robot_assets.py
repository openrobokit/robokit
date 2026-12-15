"""Each robot asset module loads from the fixture Hub, and its names, rest poses and sphere files match its models."""

import importlib
import json
import pkgutil
from pathlib import Path

import pytest
import yaml

from robokit import assets
from robokit.assets import robots
from robokit.robo.robot_spec import RobotSpec


mujoco = pytest.importorskip("mujoco")
MODULES = sorted(i.name for i in pkgutil.walk_packages(robots.__path__, robots.__name__ + ".") if not i.ispkg)
# the fixtures' MJCF came from MuJoCo 3.17's writer, whose attributes older MuJoCo rejects
MJCF = tuple(int(v) for v in mujoco.__version__.split(".")[:2]) >= (3, 17)
STALE = {f"{robots.__name__}.end_effectors.shadow_hand": "its MJCF files use `apirate`, which MuJoCo 3 dropped"}


def _names(module: object) -> tuple:
    """Link and joint names across the module's URDF (parsed) and MJCF (compiled) models, without meshes."""
    links, joints = set(), set()
    for name, value in vars(module).items():
        if not (name.isupper() and isinstance(value, Path) and value.is_file()):
            continue
        if value.suffix == ".urdf":
            spec = RobotSpec.parse(value)
            links |= set(spec.link_names)
            joints |= set(spec.joint_names)
        elif value.suffix == ".xml" and MJCF:
            model = mujoco.MjModel.from_xml_path(str(value))
            links |= {model.body(i).name for i in range(model.nbody)}
            joints |= {model.joint(i).name for i in range(model.njnt)}
    return links, joints


class TestRobotAssets:
    @pytest.mark.parametrize(
        "name",
        [
            pytest.param(m, marks=pytest.mark.xfail(MJCF, reason=STALE[m], strict=True)) if m in STALE else m
            for m in MODULES
        ],
    )
    def test_constants_match_the_models(self, name: str):
        """Paths exist; mount links and rest-pose joints exist; sphere and ignore files name the models' links."""
        module = importlib.import_module(name)
        paths = {k: v for k, v in vars(module).items() if k.isupper() and isinstance(v, Path)}
        missing = [k for k, p in paths.items() if assets.ASSETS_DIR in p.parents and not p.exists()]
        assert not missing, f"missing asset files: {missing}"
        links, joints = _names(module)
        if not links:
            pytest.skip("no robot model of its own")
        for key, value in vars(module).items():
            if "MJ" in key and not MJCF:  # names of the MJCF models, skipped above
                continue
            if key.startswith("MOUNT_LINK_NAME") and isinstance(value, str):
                assert value in links, key
            elif "REST_Q" in key and isinstance(value, dict):
                assert set(value) <= joints, f"{key}: {sorted(set(value) - joints)}"
            elif "COLLISION_SPHERE" in key and isinstance(value, Path) and value.suffix in (".yaml", ".yml"):
                assert set(yaml.safe_load(value.read_text()).get("collision_spheres", {})) & links, key
            elif "SELF_COLLISION_IGNORE" in key and isinstance(value, Path):
                assert set(yaml.safe_load(value.read_text())["self_collision_ignore"] or {"": 0}) & links, key
            elif key.startswith("CONTACT") and isinstance(value, Path) and value.suffix == ".json":
                assert json.loads(value.read_text()), key
