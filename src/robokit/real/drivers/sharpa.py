"""`SharpaDriver`: a Sharpa Wave hand over its vendor SDK, with fingertip forces."""

import io
import logging
import os
import shutil
import sys
import sysconfig
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from robokit.real.drivers.base import RealDriver


logger = logging.getLogger("robokit")


# the SDK header's warning-level fault codes, shown once each; any other code but NORMAL (0) stops the hand
WARNINGS = (
    0x0101,
    0x0301,
    0x0302,
    0x0401,
    0x0402,
    0x0501,
    0x0502,
    0x0503,
    0x0504,
    0x0505,
    0x0601,
    0x0602,
    0x0603,
    0x0707,
    0x0831,
    0x0832,
)


@dataclass(frozen=True)
class SharpaDriverConfig:
    """A Sharpa Wave hand's serial number, SDK and loop."""

    serial: Optional[str] = None
    """The hand's serial number; the first one found when unset."""
    dt: float = 1.0 / 100
    """The loop's period (s)."""
    speed_coeff: float = 0.3
    current_coeff: float = 0.3
    max_velocity: float = 2.0
    """Each joint's command moves toward the target at up to this speed (rad/s)."""
    tare: bool = True
    """Zero the tactile sensors on connect: keep the fingertips free then."""
    channels: Tuple[int, ...] = (4, 3, 2, 1, 0)
    """The tactile channels of `"force"`, thumb first; the SDK numbers the tips from the little finger."""
    sdk: Path = Path.home() / ".robokit" / "sharpa-sdk"
    """The vendor SDK's folder (`lib/`, `python/sharpa/`)."""
    sdk_deb: Optional[str] = None
    """The URL of the vendor's `.deb` (its `opt/sharpa-wave-sdk/`) that `connect` installs when `sdk` is missing."""


class SharpaDriver(RealDriver):
    """A Sharpa Wave hand on its vendor SDK that floats until its first command and reads fingertip forces `(5, 3)`.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)  # downloads the robot's assets
        >>> SharpaDriver().joint_names[:2]  # nothing connects until `connect()`
        ('right_thumb_CMC_FE', 'right_thumb_CMC_AA')
    """

    def __init__(self, config: SharpaDriverConfig = SharpaDriverConfig()):
        from robokit.assets.robots.end_effectors import sharpa_hand  # fetches the hand's assets on first use
        from robokit.robo.robot_spec import RobotSpec

        self.config = config
        names = RobotSpec.parse_urdf(sharpa_hand.URDF_PATH_RIGHT).actuated_joint_names
        super().__init__(names, sharpa_hand.URDF_PATH_RIGHT, {"force": (len(config.channels), 3)})

    def connect(self):
        """Find the SDK (installing it from `sdk_deb` if missing), start the loop, wait for the first reading."""
        sdk = Path(self.config.sdk)
        if not (sdk / "python" / "sharpa" / "__init__.py").is_file():
            if self.config.sdk_deb is None:
                raise RuntimeError(f"no Sharpa SDK at {sdk}: install the vendor SDK (lib/, python/sharpa/) there")
            sdk.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=sdk.parent) as folder:
                urllib.request.urlretrieve(self.config.sdk_deb, Path(folder) / "sdk.deb")
                deb, at = (Path(folder) / "sdk.deb").read_bytes(), 8  # an ar archive: its magic, then members
                while not deb[at : at + 16].startswith(b"data.tar"):  # each member: a 60-byte header, an even size
                    at += 60 + (int(deb[at + 48 : at + 58]) + 1) // 2 * 2
                with tarfile.open(fileobj=io.BytesIO(deb[at + 60 : at + 60 + int(deb[at + 48 : at + 58])])) as tar:
                    tar.extractall(folder)
                shutil.rmtree(sdk, ignore_errors=True)  # a partial install
                shutil.move(str(Path(folder) / "opt" / "sharpa-wave-sdk"), str(sdk))
        super().connect()

    def loop(self):
        c, io, sdk = self.config, self._io, Path(self.config.sdk)
        entries = [str(sdk / "lib"), str(sysconfig.get_config_var("LIBDIR"))]  # the SDK's libraries, then Python's
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            [*entries, *filter(None, os.environ.get("LD_LIBRARY_PATH", "").split(":"))]
        )
        sys.path.insert(0, str(sdk / "python"))
        from sharpa import ControlMode, ControlSource, SharpaWaveManager  # pyright: ignore[reportMissingImports]

        def check(error: Any, what: str):
            if error.code != 0:
                raise RuntimeError(f"Sharpa {what} failed: {error.message}")

        manager, devices, deadline = SharpaWaveManager.get_instance(), [], time.monotonic() + 10.0
        while not devices or (c.serial is not None and c.serial not in devices):
            if time.monotonic() > deadline:
                raise RuntimeError(f"no Sharpa hand {c.serial or ''} found; saw {devices}")
            devices = list(manager.get_all_device_sn())
            time.sleep(0.5)
        hand = manager.connect(c.serial or devices[0])
        if hand is None:
            raise RuntimeError(f"Sharpa connect to {c.serial or devices[0]} failed")
        check(hand.set_control_mode(ControlMode.FLOATING), "set_control_mode")
        check(hand.set_speed_coeff(c.speed_coeff), "set_speed_coeff")
        check(hand.set_current_coeff(c.current_coeff), "set_current_coeff")
        check(hand.set_control_source(ControlSource.SDK), "set_control_source")
        hand.start()
        time.sleep(0.5)
        if c.tare and not hand.calib_tactile(20, 10):
            logger.warning("SharpaDriver: tactile tare failed; forces keep their offsets")
        force, slots = io["force"], {channel: k for k, channel in enumerate(c.channels)}

        def on_tactile(frame: Dict[str, Any]):  # the SDK's thread: each channel's latest F6
            f6 = frame.get("content", {}).get("F6")
            if frame.get("channel") in slots and f6 is not None:
                k = slots[frame["channel"]]
                force[3 * k : 3 * k + 3] = np.asarray(f6, dtype=np.float64)[:3]

        hand.set_tactile_callback(on_tactile)
        io["target"][:] = io["current"][:] = np.asarray(hand.get_states().angles, dtype=np.float64)
        io["ready"].value = True
        holding, faults_checked, warned = False, time.monotonic(), set()
        max_step, command = c.max_velocity * c.dt, np.zeros(len(self.joint_names))
        while io["running"].value:
            time.sleep(c.dt)
            io["current"][:] = np.asarray(hand.get_states().angles, dtype=np.float64)
            if time.monotonic() - faults_checked > 0.5:
                faults_checked, faults = time.monotonic(), hand.get_fault_code()
                active = {code: joints for code, joints in faults.items() if int(code) != 0}  # some have no joints
                warnings = {code: joints for code, joints in active.items() if int(code) in WARNINGS}
                for code, joints in warnings.items():
                    if (int(code), tuple(joints)) not in warned:
                        warned.add((int(code), tuple(joints)))
                        logger.warning(f"Sharpa warning (shown once): {code} on joints {list(joints)}")
                if len(active) > len(warnings):
                    logger.warning(f"Sharpa fault: {active}; stopping")
                    break
            if io["commanded"].value and not holding:  # hold where it is, then track
                command = np.asarray(io["current"][:])
                check(hand.set_joint_position(command.tolist(), True), "set_joint_position")
                check(hand.set_control_mode(ControlMode.POSITION), "set_control_mode")
                holding = True
            if holding:
                command = command + np.clip(np.asarray(io["target"][:]) - command, -max_step, max_step)
                check(hand.set_joint_position(command.tolist(), True), "set_joint_position")
        hand.stop()
        manager.disconnect_all()
