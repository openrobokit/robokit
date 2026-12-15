"""`DexmateDriver`: a Dexmate Vega-1's torso, head and arms over `dexcontrol`."""

import time
from dataclasses import dataclass

import numpy as np

from robokit.real.drivers.base import RealDriver


@dataclass(frozen=True)
class DexmateDriverConfig:
    """A Dexmate Vega-1's loop."""

    dt: float = 1.0 / 50
    """The loop's period (s)."""
    max_velocity: float = 0.2
    """Each joint's command moves toward the target at up to this speed (rad/s)."""


class DexmateDriver(RealDriver):
    """A Dexmate Vega-1's torso, head and arms over `dexcontrol`; it only reads until the first `send_command`.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)  # downloads the robot's assets
        >>> driver = DexmateDriver()  # nothing connects until `connect()`
        >>> len(driver.joint_names), driver.joint_names[:2], driver.joint_names[6]
        (20, ('torso_j1', 'torso_j2'), 'L_arm_j1')
    """

    def __init__(self, config: DexmateDriverConfig = DexmateDriverConfig()):
        from robokit.assets.robots.assembly import vega_sharpa  # fetches the robot's assets on first use

        self.config = config
        parts = (("torso_j", 3), ("head_j", 3), ("L_arm_j", 7), ("R_arm_j", 7))
        names = [f"{prefix}{i}" for prefix, n in parts for i in range(1, n + 1)]
        super().__init__(names, vega_sharpa.upper_body_urdf())

    def loop(self):
        from dexcontrol.robot import Robot  # pyright: ignore[reportMissingImports]

        c, io, robot = self.config, self._io, Robot(auto_shutdown=False)

        parts = {"torso": robot.torso, "head": robot.head, "left_arm": robot.left_arm, "right_arm": robot.right_arm}

        def read() -> np.ndarray:
            return np.concatenate([np.asarray(part.get_joint_pos()) for part in parts.values()])

        io["target"][:] = io["current"][:] = read()
        io["ready"].value = True
        max_step, command = c.max_velocity * c.dt, None
        while io["running"].value:
            time.sleep(c.dt)
            q = read()
            io["current"][:] = q
            if io["commanded"].value:
                # step the command, not the measured pose: a setpoint stepped from a sagging arm follows it down
                command = q.copy() if command is None else command
                command += np.clip(np.asarray(io["target"][:]) - command, -max_step, max_step)
                robot.set_joint_pos({name: q.tolist() for name, q in zip(parts, np.split(command, [3, 6, 13]))})
        robot.shutdown()
