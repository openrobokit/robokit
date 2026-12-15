import logging
import sys
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest

from robokit.real import XArmDriver, XArmDriverConfig


class _FakeArm:
    """An `XArmAPI` whose joints reach each servo angle, or move by each velocity for `dt`, at once."""

    def __init__(self, q: Any, dt: float, fail: Optional[Dict[str, int]] = None):
        self.q, self.dt, self.fail, self.calls = np.array(q, dtype=np.float64), dt, fail or {}, []
        self.reads = {"get_state": 0, "get_joint_states": 0}

    def open(self, ip: str, is_radian: bool) -> "_FakeArm":
        self.calls.append(("open", ip, is_radian))
        return self

    def motion_enable(self, enable: bool):
        self.calls.append(("motion_enable", enable))

    def set_mode(self, mode: int):
        self.calls.append(("set_mode", mode))

    def set_state(self, state: int):
        self.calls.append(("set_state", state))

    def clean_warn(self):
        self.calls.append(("clean_warn",))

    def clean_error(self):
        self.calls.append(("clean_error",))

    def get_state(self) -> Tuple[int, int]:
        self.reads["get_state"] += 1
        return int(self.reads["get_state"] == self.fail.get("get_state")), 4

    def get_joint_states(self, is_radian: bool) -> Tuple[int, List[List[float]]]:
        self.reads["get_joint_states"] += 1
        return 2 * int(self.reads["get_joint_states"] == self.fail.get("get_joint_states")), [self.q.tolist()] * 3

    def set_servo_angle_j(self, angles: List[float]):
        self.calls.append(("servo", angles))
        self.q = np.array(angles)

    def vc_set_joint_velocity(self, velocity: List[float]):
        self.calls.append(("velocity", velocity))
        self.q = self.q + self.dt * np.array(velocity)

    def disconnect(self):
        self.calls.append(("disconnect",))


def _driver(monkeypatch: pytest.MonkeyPatch, arm: _FakeArm, **config: Any) -> XArmDriver:
    """An `XArmDriver` whose SDK serves `arm`."""
    wrapper = types.SimpleNamespace(XArmAPI=arm.open)
    monkeypatch.setitem(sys.modules, "xarm", types.SimpleNamespace(wrapper=wrapper))
    monkeypatch.setitem(sys.modules, "xarm.wrapper", wrapper)
    return XArmDriver(XArmDriverConfig("10.0.0.7", **config))


@pytest.mark.usefixtures("robot_assets")
class TestXArmDriver:
    @pytest.mark.parametrize(
        ("fail", "message"),
        [({"get_state": 3}, "xArm fault: code 1, state 4; stopping"), ({"get_joint_states": 4}, "code 2; stopping")],
    )
    def test_faults_stop_the_arm(
        self,
        fail: Dict[str, int],
        message: str,
        monkeypatch: pytest.MonkeyPatch,
        run_loop: Callable,
    ):
        """A fault in the third tick logs, sends zero velocity and disconnects without waiting for `running`."""
        logged = []
        monkeypatch.setattr(logging.getLogger("robokit"), "warning", logged.append)
        arm = _FakeArm(np.zeros(7), 0.01, fail)
        clock = run_loop(_driver(monkeypatch, arm, mode="velocity"), 100)
        assert len(logged) == 1
        assert logged[0].endswith(message)
        assert clock.sleeps == 4  # the start's settle and three ticks
        assert [call[0] for call in arm.calls[-4:]] == ["velocity", "velocity", "velocity", "disconnect"]
        assert arm.calls[-2] == ("velocity", [0.0] * 7)

    def test_six_joints_take_the_xarm6_limits(self, monkeypatch: pytest.MonkeyPatch):
        """Six `joint_names` clip to the xArm6 URDF's limits, not the xArm7's."""
        driver = _driver(monkeypatch, _FakeArm(np.zeros(6), 0.01), joint_names=tuple(f"joint{i}" for i in range(1, 7)))
        np.testing.assert_array_equal(driver.limits, [[-2.0, 2.0]] * 6)
