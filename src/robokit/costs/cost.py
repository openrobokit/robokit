"""`VarKey`: the keys of the variables robokit's terms and helpers read."""

from enum import Enum


class VarKey(Enum):
    """Keys of the variables robokit's terms and helpers read; a problem with its own variables defines its own enum."""

    ROBOT = 0
    """Robot joint configuration and optional floating base (or a camera pose for hand-eye calibration)."""
    TIMING = 1
    """Shared trajectory timestep of a motion-planning population."""
    ACTION = 2
    """Control actions that MPPI samples, or that a dynamics model steps under (iLQR)."""
    CONTACTS = 3
    """Discrete contact choices of grasp optimization."""
    QPOS_OFFSET = 4
    """Joint-encoder offsets that hand-eye calibration estimates."""
    MOUNT_OFFSET = 5
    """Mount-pose offset that hand-eye calibration estimates."""
    STATE = 6
    """States a dynamics model steps from (`ILQROptimizer`'s residual terms read them beside `ACTION`)."""


__all__ = ["VarKey"]
