"""Every `EnvConfig` in a task module passes `EnvConfig.check`."""

import importlib
import pkgutil

import pytest


pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")  # the tasks need Python 3.10+ and MuJoCo Warp, as `test_tasks.py`
pytestmark = pytest.mark.torch

import robokit.tasks  # noqa: E402
from robokit.env import EnvConfig  # noqa: E402


MODULES = sorted(m.name for m in pkgutil.walk_packages(robokit.tasks.__path__, "robokit.tasks."))


class TestTaskRules:
    @pytest.mark.parametrize("name", MODULES)
    def test_configs_check(self, name: str):
        """`EnvConfig.check` passes for every config a task module holds (`test_style.py` checks their layout)."""
        for config in vars(importlib.import_module(name)).values():
            if isinstance(config, EnvConfig):
                config.check()
