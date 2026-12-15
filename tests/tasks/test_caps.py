"""Tasks whose contacts or constraint rows overflowed MuJoCo Warp's caps, which drops the rest without a word."""

import dataclasses
import importlib

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytestmark = [pytest.mark.torch, pytest.mark.slow]

from robokit.env import Env  # noqa: E402


CONFIGS = [  # those that overflow within 30 steps of 8 worlds, built from the test assets
    "dex.ability_flower:ABILITY_INSERT_FLOWER",
    "dex.allegro_rotate:LEVEL2",
    "dex.dclaw_valve:LEVEL0",
    "dex.g1_part_assembly:G1_PART_ASSEMBLY",
    "dex.g1_part_assembly:G1_PART_ASSEMBLY_EVAL",
    "dex.shadow_handover:SHADOW_HANDOVER_UNIFORM",
    "locomotion.velocity:GO2_VELOCITY",
]


class TestCaps:
    @pytest.mark.regression("#654")
    @pytest.mark.parametrize("name", CONFIGS)
    def test_random_steps_stay_within_caps(self, name: str):
        """Random actions in 8 worlds ask for no more contacts or constraint rows than the task allocates."""
        module, config = name.split(":")
        env = Env(dataclasses.replace(getattr(importlib.import_module(f"robokit.tasks.{module}"), config), num_envs=8))
        env.reset(seed=0)
        data, rng = env.sim._d, torch.Generator().manual_seed(0)
        for _ in range(30):
            env.step((torch.rand(env.num_envs, len(env.action_names), generator=rng) * 2 - 1).to(env.device))
            assert int(data.nefc.numpy().max()) <= data.njmax
            assert int(data.nacon.numpy()[0]) <= data.naconmax
