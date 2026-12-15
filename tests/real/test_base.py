from typing import List

import numpy as np
import pytest

from robokit.real import DexmateDriver
from robokit.real.drivers import base


class _Clock:
    """`base.time`: each `sleep` advances it and records the driver's target."""

    def __init__(self, driver: DexmateDriver):
        self.driver, self.now, self.targets = driver, 0.0, []

    def sleep(self, seconds: float):
        self.now += seconds
        self.targets.append(np.array(self.driver._io["target"][:]))

    def monotonic(self) -> float:
        return self.now


@pytest.mark.usefixtures("robot_assets")
class TestMoveTo:
    def test_straight_at_the_cap_then_waits(self, monkeypatch: pytest.MonkeyPatch):
        """A bad goal sends nothing; a good one moves `max_velocity * dt` per command, the rest held, then waits."""
        driver = DexmateDriver()
        clock = _Clock(driver)
        monkeypatch.setattr(base, "time", clock)
        measured: List[np.ndarray] = []  # empty: the joints track the target at once
        monkeypatch.setattr(
            driver, "get_measurement", lambda: {"q": [measured[0] if measured else driver._io["target"][:]]}
        )
        for goal in ({"R_arm_j1": 2.0}, {"nope": 0.0}):  # past the 1 rad limit, unknown
            with pytest.raises(ValueError, match="nothing moved"):
                driver.move_to(goal, max_velocity=1.0)
        assert not driver._io["commanded"].value
        r7, t1 = driver.joint_names.index("R_arm_j7"), driver.joint_names.index("torso_j1")
        assert driver.move_to({"R_arm_j7": 0.5, "torso_j1": -0.25}, max_velocity=1.0) == 0.0
        targets = np.array(clock.targets)
        assert len(targets) == 25  # 0.5 rad at 1 rad/s in 0.02 s steps, no wait
        np.testing.assert_allclose(targets[:, r7], np.arange(1, 26) * 0.02)
        np.testing.assert_allclose(targets[:, t1], -np.arange(1, 26) * 0.01)
        assert not np.delete(targets, [r7, t1], axis=1).any()
        measured.append(np.zeros(20))  # the joints stay put
        assert driver.move_to({"R_arm_j7": 0.0}, max_velocity=1.0, wait=0.5) == 0.0  # already there
        assert driver.move_to({"R_arm_j7": 0.3}, max_velocity=1.0, wait=0.5) == pytest.approx(0.3)
        assert clock.now == pytest.approx(0.5 + 0.02 + 0.3 + 0.5, abs=0.03)  # each move, then the wait that runs out
