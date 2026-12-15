import struct
import sys
import types
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pytest

from robokit.real import AbilityHandDriver, AbilityHandDriverConfig
from robokit.real.drivers.ability import _ability_frame, _ability_positions


def _payload(frame: bytes) -> bytes:
    """A PPP frame's bytes between its flags, unescaped."""
    return frame[1:-1].replace(b"\x7d\x5e", b"\x7e").replace(b"\x7d\x5d", b"\x7d")


def _reply(deg: Sequence[float], header: int = 0x12, size: Optional[int] = None) -> bytes:
    """A framed reply: `header`, the positions (deg) every 2 bytes (format 0x?2, 38 bytes) or 4 (72), a checksum."""
    stride = 2 if header & 0x0F == 2 else 4
    body = bytearray((size or (38 if stride == 2 else 72)) - 1)
    body[0] = header
    for i, value in enumerate(deg):
        body[1 + i * stride : 3 + i * stride] = struct.pack("<h", round(value * 32767 / 150))
    body.append(-sum(body) & 0xFF)
    escaped = b"".join(bytes([0x7D, byte ^ 0x20]) if byte in (0x7E, 0x7D) else bytes([byte]) for byte in body)
    return b"\x7e" + escaped + b"\x7e"


class _FakePort:
    """A `serial.Serial` hand that moves to each position command and replies; `read` holds back `hold` bytes."""

    def __init__(self, deg: Sequence[float], hold: int = 0):
        self.deg, self.hold, self.commands, self.pending, self.closed = np.array(deg), hold, [], b"", False

    def open(self, *args: Any, **kwargs: Any) -> "_FakePort":
        self.opened = (args, kwargs)
        return self

    def reset_input_buffer(self):
        self.pending = b""

    def write(self, frame: bytes):
        payload = _payload(frame)
        assert payload[0] == 0x50  # the hand's address
        assert sum(payload) & 0xFF == 0  # a zero-sum checksum
        values = np.array(struct.unpack("<6h", payload[2:14]), dtype=np.float64)
        if payload[1] == 0x11:
            self.deg = values * 150 / 32767
        self.commands.append((payload[1], values * (150 if payload[1] == 0x11 else 3000) / 32767))
        self.pending += _reply(self.deg)

    def read(self, size: int) -> bytes:
        cut = len(self.pending) - self.hold
        out, self.pending = self.pending[:cut], self.pending[cut:]
        return out

    def close(self):
        self.closed = True


class TestAbilityProtocol:
    def test_frames(self):
        """A reply round-trips to positions; commands escape PPP's flag and escape bytes."""
        body = bytes([0x12]) + b"".join(struct.pack("<h", int(v * 32767 / 150)) for v in [10, 20, 30, 40, 50, -60])
        body += bytes(37 - len(body))
        body += bytes([int(np.uint8(-np.sum(np.int8(np.frombuffer(body, np.uint8)))))])
        positions = _ability_positions(bytes([0x7E]) + body + bytes([0x7E]))
        assert positions is not None
        np.testing.assert_allclose(positions, [10, 20, 30, 40, 50, -60], atol=0.01)
        assert (
            _ability_positions(bytes([0x7E]) + body[:-1] + bytes([(body[-1] + 1) % 256, 0x7E])) is None
        )  # bad checksum
        frame = _ability_frame(np.full(6, 0.577))  # 0.577 deg encodes as 0x007E, the flag byte
        assert frame[0] == frame[-1] == 0x7E
        assert 0x7E not in frame[1:-1]


@pytest.mark.usefixtures("robot_assets")
class TestAbilityHandDriver:
    def test_holds_still_then_ramps(self, monkeypatch: pytest.MonkeyPatch, run_loop: Callable):
        """Zero velocity until the hand reports, then positions ramp at `ramp_deg_per_s` to the clipped target."""
        start = [10.0, 20.0, 30.0, 40.0, 50.0, -20.0]
        port = _FakePort(start, hold=3)  # each reply ends in the next read
        monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=port.open))
        driver = AbilityHandDriver(AbilityHandDriverConfig("/dev/fake", dt=0.01, ramp_deg_per_s=100.0))
        target = np.deg2rad([[15.0, 20.0, 30.0, 40.0, 50.0, -90.0]])  # the thumb past its 1 rad limit
        run_loop(driver, 200, {10: lambda: driver.send_command(target)})
        assert port.opened == (("/dev/fake", 460800), {"timeout": 0, "write_timeout": 0})
        assert port.closed
        kinds, values = zip(*port.commands)
        assert kinds[:5] == (0x21,) * 5
        assert set(kinds[5:]) == {0x11}
        np.testing.assert_array_equal(values[:5], np.zeros((5, 6)))
        positions = np.array(values[5:])
        np.testing.assert_allclose(positions[0], start, atol=0.01)  # holds where it read
        assert np.abs(np.diff(positions, axis=0)).max() <= 1.0 + 0.01  # 100 deg/s for 10 ms
        np.testing.assert_allclose(positions[-1], [15.0, 20.0, 30.0, 40.0, 50.0, -np.rad2deg(1.0)], atol=0.01)
        np.testing.assert_allclose(driver._io["current"][:], np.deg2rad(positions[-1]), atol=1e-4)
