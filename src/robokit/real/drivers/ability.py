"""`AbilityHandDriver`: a PSYONIC Ability Hand over its serial protocol."""

import struct
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from robokit.real.drivers.base import RealDriver


@dataclass(frozen=True)
class AbilityHandDriverConfig:
    """An Ability Hand's serial port and loop."""

    port: str
    """Its serial port (e.g. `/dev/serial/by-id/...`)."""
    joint_names: Tuple[str, ...] = ("index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q2", "thumb_q1")
    """In the firmware's channel order: four fingers, the thumb's flexor (`thumb_q2`), its rotator."""
    dt: float = 1.0 / 160
    """The loop's period (s)."""
    ramp_deg_per_s: float = 60.0
    """The position ramp's rate, which keeps the firmware from current-limiting into a stall."""


class AbilityHandDriver(RealDriver):
    """A PSYONIC Ability Hand over its serial protocol, with position targets ramped at `config.ramp_deg_per_s`.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)  # downloads the robot's assets
        >>> AbilityHandDriver(AbilityHandDriverConfig("/dev/ttyUSB0")).joint_names
        ('index_q1', 'middle_q1', 'ring_q1', 'pinky_q1', 'thumb_q2', 'thumb_q1')
    """

    def __init__(self, config: AbilityHandDriverConfig):
        from robokit.assets.robots.end_effectors import ability_hand  # fetches the hand's assets on first use

        self.config = config
        super().__init__(config.joint_names, ability_hand.URDF_PATH_RIGHT)

    def loop(self):
        import serial  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

        c, io, frame = self.config, self._io, bytearray()
        port = serial.Serial(c.port, 460800, timeout=0, write_timeout=0)
        port.reset_input_buffer()
        time.sleep(0.1)

        def exchange(command_deg: np.ndarray, velocity: bool = False) -> Optional[np.ndarray]:  # command, read replies
            nonlocal frame
            port.write(_ability_frame(command_deg, velocity))
            measured = None
            for byte in port.read(512):
                frame.append(byte)
                if byte == 0x7E and len(frame) > 2:
                    parsed = _ability_positions(bytes(frame))
                    measured = measured if parsed is None else parsed
                if byte == 0x7E:
                    frame = bytearray([0x7E])
            return measured

        measured_deg = np.zeros(6)
        for _ in range(5):  # zero velocity, which holds the hand still, until it reports where it is
            measured = exchange(np.zeros(6), velocity=True)
            measured_deg = measured_deg if measured is None else measured
            time.sleep(c.dt)
        command_deg = measured_deg.copy()
        io["target"][:] = io["current"][:] = np.deg2rad(measured_deg)
        io["ready"].value = True
        max_step = c.ramp_deg_per_s * c.dt
        while io["running"].value:
            command_deg += np.clip(np.rad2deg(np.asarray(io["target"][:])) - command_deg, -max_step, max_step)
            measured = exchange(command_deg)
            if measured is not None:
                io["current"][:] = np.deg2rad(measured)
            time.sleep(c.dt)
        port.close()


def _ability_frame(command: np.ndarray, velocity: bool = False) -> bytes:
    """A PPP-framed position (deg) or velocity (deg/s) command to the hand at address 0x50, with its checksum."""
    message = bytearray([0x50, 0x21 if velocity else 0x11])
    scale = 32767.0 / (3000.0 if velocity else 150.0)
    for value in command:
        message.extend(struct.pack("<h", int(np.clip(value * scale, -32767, 32767))))
    message.append((-sum(message)) & 0xFF)
    out = bytearray([0x7E])
    for byte in message:
        out.extend([0x7D, byte ^ 0x20] if byte in (0x7E, 0x7D) else [byte])
    out.append(0x7E)
    return bytes(out)


def _ability_positions(framed: bytes) -> Optional[np.ndarray]:
    """The six positions (deg) in a PPP-framed reply, or None when it is malformed."""
    payload, escaped = bytearray(), False
    for byte in framed[1:-1]:
        if escaped:
            payload.append(byte ^ 0x20)
            escaped = False
        elif byte == 0x7D:
            escaped = True
        else:
            payload.append(byte)
    buffer = np.frombuffer(bytes(payload), dtype=np.uint8)
    if buffer.size == 0:
        return None
    variant = (buffer[0] & 0x0F) + 1
    if buffer.size != (38 if variant == 3 else 72) or np.uint8(-np.sum(np.int8(buffer[:-1]))) != buffer[-1]:
        return None
    stride = 2 if variant == 3 else 4
    positions = np.array(
        [struct.unpack("<h", buffer[1 + i * stride : 3 + i * stride].tobytes())[0] * 150.0 / 32767.0 for i in range(6)]
    )
    return None if np.any(np.abs(positions) > 160.0) else positions
