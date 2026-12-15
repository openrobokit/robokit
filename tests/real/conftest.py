"""Fixtures for the real drivers: stand-ins for their asset modules, which download, and a virtual clock for `loop`."""

import importlib
import sys
import types
from typing import Any, Callable, Dict, Optional, Sequence

import pytest


def _chain_urdf(names: Sequence[str], limits: Sequence[float] = ()) -> str:
    """A mesh-free URDF: one revolute chain over `names`, joint `i` within ±`limits[i]` rad (±1 by default)."""
    limits = list(limits) or [1.0] * len(names)
    joints = "".join(
        f'<link name="l{i + 1}"/><joint name="{name}" type="revolute"><parent link="l{i}"/><child link="l{i + 1}"/>'
        f'<axis xyz="0 0 1"/><limit lower="{-limit}" upper="{limit}" effort="1" velocity="1"/></joint>'
        for i, (name, limit) in enumerate(zip(names, limits))
    )
    return f'<robot name="chain"><link name="l0"/>{joints}</robot>'


class _Clock:
    """A driver module's `time`: each `sleep` advances it, runs `at[count]`, and stops the loop after `steps` sleeps."""

    def __init__(self, io: Dict[str, Any], steps: int, at: Dict[int, Callable[[], Any]]):
        self.io, self.steps, self.at, self.now, self.sleeps = io, steps, at, 0.0, 0

    def sleep(self, seconds: float):
        self.now += seconds
        self.sleeps += 1
        if self.sleeps in self.at:
            self.at[self.sleeps]()
        if self.sleeps >= self.steps:
            self.io["running"].value = False

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def robot_assets(monkeypatch: pytest.MonkeyPatch):
    """Stand-ins for the xArm6, xArm7, Ability, Sharpa and Vega asset modules: chain URDFs over the drivers' joints."""
    parts = (("torso_j", 3), ("head_j", 3), ("L_arm_j", 7), ("R_arm_j", 7))
    vega = [f"{prefix}{i}" for prefix, n in parts for i in range(1, n + 1)]
    ability = ("index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q2", "thumb_q1")
    stubs = {
        "arms.xarm6": types.SimpleNamespace(URDF_PATH=_chain_urdf([f"joint{i}" for i in range(1, 7)], [2.0] * 6)),
        "arms.xarm7": types.SimpleNamespace(URDF_PATH=_chain_urdf([f"joint{i}" for i in range(1, 8)])),
        "end_effectors.ability_hand": types.SimpleNamespace(URDF_PATH_RIGHT=_chain_urdf(ability)),
        "end_effectors.sharpa_hand": types.SimpleNamespace(
            URDF_PATH_RIGHT=_chain_urdf([f"joint{i}" for i in range(22)])
        ),
        "assembly.vega_sharpa": types.SimpleNamespace(upper_body_urdf=lambda: _chain_urdf(vega)),
    }
    for name, stub in stubs.items():
        package, module = f"robokit.assets.robots.{name}".rsplit(".", 1)
        monkeypatch.setitem(sys.modules, f"{package}.{module}", stub)
        monkeypatch.setattr(importlib.import_module(package), module, stub, raising=False)


@pytest.fixture
def run_loop(monkeypatch: pytest.MonkeyPatch) -> Callable[..., _Clock]:
    """Run a driver's `loop` in this process on a virtual clock for `steps` sleeps, calling `at[k]` at the k-th."""

    def run(driver: Any, steps: int, at: Optional[Dict[int, Callable[[], Any]]] = None) -> _Clock:
        clock = _Clock(driver._io, steps, at or {})
        monkeypatch.setattr(sys.modules[type(driver).__module__], "time", clock)
        driver._io["running"].value = True
        driver.loop()
        return clock

    return run
