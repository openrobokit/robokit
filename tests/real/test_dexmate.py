import sys
import types
from typing import Callable, Dict, List

import numpy as np
import pytest

from robokit.real import DexmateDriver, DexmateDriverConfig


class _Part:
    """One `dexcontrol` part's joints."""

    def __init__(self, n: int):
        self.q = np.zeros(n)

    def get_joint_pos(self) -> List[float]:
        return self.q.tolist()


class _SaggingVega:
    """A `dexcontrol` robot whose joints settle `sag` rad below each position command."""

    def __init__(self, sag: float):
        self.sag, self.commands, self.shut_down = sag, [], False
        self.torso, self.head, self.left_arm, self.right_arm = _Part(3), _Part(3), _Part(7), _Part(7)

    def open(self, auto_shutdown: bool) -> "_SaggingVega":
        self.auto_shutdown = auto_shutdown
        return self

    def set_joint_pos(self, targets: Dict[str, List[float]]):
        self.commands.append(targets)
        for name, q in targets.items():
            getattr(self, name).q = np.array(q) - self.sag

    def shutdown(self):
        self.shut_down = True


@pytest.mark.usefixtures("robot_assets")
class TestDexmateDriver:
    def test_steps_the_command_not_the_sagging_pose(self, monkeypatch: pytest.MonkeyPatch, run_loop: Callable):
        """Read-only until commanded; then each command moves `max_velocity * dt` from the last one, not the pose."""
        robot = _SaggingVega(sag=0.003)
        monkeypatch.setitem(sys.modules, "dexcontrol", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "dexcontrol.robot", types.SimpleNamespace(Robot=robot.open))
        driver = DexmateDriver(DexmateDriverConfig(dt=0.01, max_velocity=1.0))  # 0.01 rad per step
        target = np.zeros((1, 20))
        target[0, driver.joint_names.index("torso_j1")] = -3.0  # past its 1 rad limit
        target[0, driver.joint_names.index("R_arm_j7")] = 0.1
        run_loop(driver, 150, {5: lambda: driver.send_command(target)})
        assert not robot.auto_shutdown
        assert robot.shut_down
        assert len(robot.commands) == 150 - 4  # none before the command
        assert [(name, len(q)) for name, q in robot.commands[0].items()] == [
            ("torso", 3),
            ("head", 3),
            ("left_arm", 7),
            ("right_arm", 7),
        ]
        wrist = np.array([command["right_arm"][-1] for command in robot.commands])
        np.testing.assert_allclose(wrist[:10], np.arange(1, 11) * 0.01)  # full steps while the arm lags by `sag`
        torso = np.array([command["torso"][0] for command in robot.commands])
        np.testing.assert_allclose(torso[[0, 99, -1]], [-0.01, -1.0, -1.0])
        assert {command["head"][0] for command in robot.commands} == {0.0}  # idle joints do not follow the sag down
        np.testing.assert_allclose(driver._io["current"][:], target[0].clip(-1, 1) - 0.003)
