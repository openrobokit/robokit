"""`XArmDriver`: an xArm over `xarm-python-sdk`."""

import logging
import time
from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np

from robokit.real.drivers.base import RealDriver


logger = logging.getLogger("robokit")


@dataclass(frozen=True)
class XArmDriverConfig:
    """An xArm7's address and loop, or an xArm6's with six `joint_names`; its joints' limits are its URDF's, by name."""

    ip: str
    joint_names: Tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
    mode: str = "servo"
    """`"servo"` streams positions with `set_servo_angle_j`; `"velocity"` tracks them by a smoother velocity PD."""
    dt: float = 1.0 / 250
    """The loop's period (s)."""
    max_velocity: Union[float, Tuple[float, ...]] = 0.8
    """Each joint's speed cap (rad/s): one value, or one per joint."""
    kp: Union[float, Tuple[float, ...]] = 5.0
    """The velocity mode's PD gains, one value or one per joint."""
    kd: Union[float, Tuple[float, ...]] = 0.25


class XArmDriver(RealDriver):
    """An xArm over `xarm-python-sdk`, its loop at `1 / config.dt` Hz with each joint's speed capped.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)  # downloads the robot's assets
        >>> XArmDriver(XArmDriverConfig("192.168.1.242")).joint_names[:2]  # nothing connects until `connect()`
        ('joint1', 'joint2')
    """

    def __init__(self, config: XArmDriverConfig):
        if config.mode not in ("servo", "velocity"):
            raise ValueError(f"mode must be 'servo' or 'velocity', got {config.mode!r}")
        if len(config.joint_names) == 6:  # importing an arm fetches its assets on first use
            from robokit.assets.robots.arms import xarm6 as arm
        else:
            from robokit.assets.robots.arms import xarm7 as arm

        self.config = config
        super().__init__(config.joint_names, arm.URDF_PATH)

    def loop(self):
        from xarm.wrapper import XArmAPI  # pyright: ignore[reportMissingImports]

        c, io, n = self.config, self._io, len(self.joint_names)
        max_velocity, kp, kd = (
            np.broadcast_to(np.asarray(v, dtype=np.float64), (n,)) for v in (c.max_velocity, c.kp, c.kd)
        )
        arm = XArmAPI(c.ip, is_radian=True)
        arm.motion_enable(enable=True)
        arm.set_mode(0)
        arm.set_state(state=0)
        arm.clean_warn()
        arm.clean_error()
        arm.set_mode(1 if c.mode == "servo" else 4)  # joint servo, or joint velocity
        arm.set_state(state=0)
        time.sleep(0.5)
        code, joints = arm.get_joint_states(is_radian=True)
        if code != 0:
            raise RuntimeError(f"xArm get_joint_states failed: code {code}")
        io["target"][:] = io["current"][:] = np.asarray(joints[0][:n], dtype=np.float64)
        io["ready"].value = True
        previous = np.zeros(n)
        while io["running"].value:
            time.sleep(c.dt)
            code, state = arm.get_state()
            if code != 0:
                logger.warning(f"xArm fault: code {code}, state {state}; stopping")
                break
            code, joints = arm.get_joint_states(is_radian=True)
            if code != 0:
                logger.warning(f"xArm get_joint_states failed: code {code}; stopping")
                break
            q = np.asarray(joints[0][:n], dtype=np.float64)
            io["current"][:] = q
            error = np.asarray(io["target"][:]) - q
            if c.mode == "servo":
                scale = max(float(np.max(np.abs(error) / (max_velocity * c.dt))), 1.0)
                arm.set_servo_angle_j(angles=(q + error / scale).tolist())
            else:
                velocity = kp * error + kd * (error - previous) / c.dt
                previous = error
                arm.vc_set_joint_velocity(
                    (velocity / max(float(np.max(np.abs(velocity) / max_velocity)), 1.0)).tolist()
                )
        if c.mode == "velocity":
            arm.vc_set_joint_velocity([0.0] * n)
        arm.disconnect()
