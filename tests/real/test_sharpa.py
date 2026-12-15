import io
import logging
import sys
import tarfile
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import pytest

from robokit.real import SharpaDriver, SharpaDriverConfig


_FAKE_SHARPA = """
import json, os

def _log(*event):
    with open(os.environ["FAKE_SHARPA_LOG"], "a") as f:
        f.write(json.dumps(event) + "\\n")

class _Ok:
    code, message = 0, ""

class ControlMode:
    FLOATING, POSITION = "floating", "position"

class ControlSource:
    SDK = "sdk"

class _State:
    def __init__(self, angles):
        self.angles = angles

class _Hand:
    def __init__(self):
        self.q = [0.1] * 22
    def set_control_mode(self, mode):
        _log("mode", mode)
        return _Ok()
    def set_speed_coeff(self, coeff):
        return _Ok()
    def set_current_coeff(self, coeff):
        return _Ok()
    def set_control_source(self, source):
        return _Ok()
    def start(self):
        pass
    def calib_tactile(self, frames, retries):
        return True
    def set_tactile_callback(self, callback):
        callback(dict(channel=3, ts=0.0, content=dict(F6=[0.0, 3.0, 4.0, 9.0, 9.0, 9.0])))  # the index tip
    def get_states(self):
        return _State(list(self.q))
    def get_fault_code(self):
        return {}
    def set_joint_position(self, q, interpolate):
        _log("position", q)
        self.q = list(q)
        return _Ok()
    def stop(self):
        _log("stop")

class SharpaWaveManager:
    @staticmethod
    def get_instance():
        return SharpaWaveManager()
    def get_all_device_sn(self):
        return ["SN1"]
    def connect(self, serial):
        return _Hand()
    def disconnect_all(self):
        pass
"""


class _FakeSharpa:
    """The SDK's manager and its one hand, which reaches each joint command at once and reports scripted faults."""

    def __init__(self, devices: Sequence[List[str]], faults: Sequence[Dict[int, List[int]]] = (), fail: str = ""):
        self.devices, self.faults, self.fail, self.found = list(devices), list(faults), fail, True
        self.q, self.tare, self.calls = [0.1] * 22, True, []

    def _result(self, *call: Any) -> types.SimpleNamespace:
        self.calls.append(call)
        return types.SimpleNamespace(code=int(call[0] == self.fail), message=f"{call[0]} refused")

    def get_instance(self) -> "_FakeSharpa":
        return self

    def get_all_device_sn(self) -> List[str]:
        return self.devices.pop(0) if len(self.devices) > 1 else self.devices[0]

    def connect(self, serial: str) -> Any:
        self.calls.append(("connect", serial))
        return self if self.found else None

    def set_control_mode(self, mode: str) -> types.SimpleNamespace:
        return self._result("set_control_mode", mode)

    def set_speed_coeff(self, coeff: float) -> types.SimpleNamespace:
        return self._result("set_speed_coeff", coeff)

    def set_current_coeff(self, coeff: float) -> types.SimpleNamespace:
        return self._result("set_current_coeff", coeff)

    def set_control_source(self, source: str) -> types.SimpleNamespace:
        return self._result("set_control_source", source)

    def start(self):
        self.calls.append(("start",))

    def calib_tactile(self, frames: int, retries: int) -> bool:
        self.calls.append(("calib_tactile", frames, retries))
        return self.tare

    def set_tactile_callback(self, callback: Callable[[Dict[str, Any]], Any]):
        callback({"channel": 4, "content": {"F6": [1.0, 2.0, 3.0, 9.0, 9.0, 9.0]}})  # the thumb tip
        callback({"channel": 0, "content": {"F6": [4.0, 5.0, 6.0, 9.0, 9.0, 9.0]}})  # the little finger's
        callback({"channel": 9, "content": {"F6": [7.0, 7.0, 7.0, 7.0, 7.0, 7.0]}})  # not a fingertip
        callback({"channel": 3, "content": {}})  # no F6 yet

    def get_states(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(angles=list(self.q))

    def get_fault_code(self) -> Dict[int, List[int]]:
        return self.faults.pop(0) if self.faults else {}

    def set_joint_position(self, q: List[float], interpolate: bool) -> types.SimpleNamespace:
        self.q = list(q)
        return self._result("set_joint_position", list(q), interpolate)

    def stop(self):
        self.calls.append(("stop",))

    def disconnect_all(self):
        self.calls.append(("disconnect_all",))


def _driver(monkeypatch: pytest.MonkeyPatch, fake: _FakeSharpa, sdk: Path, **config: Any) -> SharpaDriver:
    """A `SharpaDriver` whose SDK serves `fake`, with `LD_LIBRARY_PATH` and `sys.path` restored afterwards."""
    sharpa = types.SimpleNamespace(
        ControlMode=types.SimpleNamespace(FLOATING="floating", POSITION="position"),
        ControlSource=types.SimpleNamespace(SDK="sdk"),
        SharpaWaveManager=fake,
    )
    monkeypatch.setitem(sys.modules, "sharpa", sharpa)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/lib")
    monkeypatch.setattr(sys, "path", list(sys.path))
    return SharpaDriver(SharpaDriverConfig(sdk=sdk, **config))


@pytest.mark.usefixtures("robot_assets")
class TestSharpaDriver:
    def test_warns_once_then_stops_on_a_fault(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_loop: Callable
    ):
        """Warning codes log once per joint set; any other nonzero code stops the hand; a failed tare only warns."""
        logged = []
        monkeypatch.setattr(logging.getLogger("robokit"), "warning", logged.append)
        faults = [{0: [], 0x0101: [3]}, {0x0101: [3]}, {0x0101: [3], 0x0832: [1, 2]}, {0x0101: [3], 0x0001: []}]
        fake = _FakeSharpa([["SN1"]], faults)
        fake.tare = False
        clock = run_loop(_driver(monkeypatch, fake, tmp_path, dt=0.01), 1000)
        assert logged == [
            "SharpaDriver: tactile tare failed; forces keep their offsets",
            "Sharpa warning (shown once): 257 on joints [3]",
            "Sharpa warning (shown once): 2098 on joints [1, 2]",
            "Sharpa fault: {257: [3], 1: []}; stopping",
        ]
        assert clock.sleeps < 1000  # stopped by itself, at the fourth check
        assert fake.calls[-2:] == [("stop",), ("disconnect_all",)]
        assert not any(call[0] == "set_joint_position" for call in fake.calls)  # never commanded: it floats

    @pytest.mark.torch
    def test_installs_a_missing_sdk(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Without an SDK, `connect` downloads `sdk_deb` and unpacks its `opt/sharpa-wave-sdk/` into `sdk`."""
        (tmp_path / "SDK" / "python" / "sharpa").mkdir(parents=True)
        (tmp_path / "SDK" / "python" / "sharpa" / "__init__.py").write_text(_FAKE_SHARPA)
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:xz") as tar:
            tar.add(tmp_path / "SDK", arcname="./opt/sharpa-wave-sdk")
        deb = b"!<arch>\n"  # an ar archive, as dpkg-deb writes: a 60-byte header before each member, padded to even
        for name, body in [
            (b"debian-binary", b"2.0\n"),
            (b"control.tar.xz", b"abc"),
            (b"data.tar.xz", data.getvalue()),
        ]:
            header = name.ljust(16) + b"0".ljust(12) + b"0".ljust(6) * 2 + b"100644".ljust(8)
            deb += header + str(len(body)).encode().ljust(10) + b"`\n" + body + b"\n" * (len(body) % 2)
        urls = []
        monkeypatch.setattr(
            "urllib.request.urlretrieve", lambda url, path: urls.append(url) or Path(path).write_bytes(deb)
        )
        monkeypatch.setenv("FAKE_SHARPA_LOG", str(tmp_path / "log.jsonl"))
        sdk = tmp_path / "home" / "sharpa-sdk"
        driver = SharpaDriver(SharpaDriverConfig(sdk=sdk, sdk_deb="https://example.com/sdk.deb"))
        driver.connect()
        driver.disconnect()
        assert urls == ["https://example.com/sdk.deb"]
        assert (sdk / "python" / "sharpa" / "__init__.py").is_file()
        assert list(sdk.parent.iterdir()) == [sdk]
