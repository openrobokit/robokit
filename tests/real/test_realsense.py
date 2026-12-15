import multiprocessing
import signal
import sys
import time
import types
from typing import Any, Dict, Optional

import numpy as np
import pytest

from robokit.real import RealSenseCamera, RealSenseCameraConfig


class _FakeRealSense:
    """A `pyrealsense2` with one camera: each of its objects is this one, which records the calls that configure it."""

    stream = types.SimpleNamespace(color="color", depth="depth")
    format = types.SimpleNamespace(bgr8="bgr8", z16="z16")

    def __init__(self, io: Dict[str, Any], frames: Optional[int] = None, fail: bool = False):
        self.io, self.frames, self.fail, self.calls, self.served = io, frames, fail, [], 0
        self.color = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)  # BGR
        self.depth = np.array([[0, 1000, 2000, 65535]] * 3, dtype=np.uint16)

    def config(self) -> "_FakeRealSense":
        return self

    def enable_device(self, serial: str):
        self.calls.append(("enable_device", serial))

    def enable_stream(self, *args: Any):
        self.calls.append(("enable_stream", *args))

    def pipeline(self) -> "_FakeRealSense":
        return self

    def start(self, config: Any) -> "_FakeRealSense":
        if self.fail:
            raise RuntimeError("No device connected")
        return self

    def align(self, stream: str) -> "_FakeRealSense":
        self.calls.append(("align", stream))
        return self

    def get_stream(self, stream: str) -> "_FakeRealSense":
        return self

    def as_video_stream_profile(self) -> "_FakeRealSense":
        return self

    def get_intrinsics(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(fx=600.0, fy=601.0, ppx=2.0, ppy=1.5, height=3, width=4)

    def get_device(self) -> "_FakeRealSense":
        return self

    def first_depth_sensor(self) -> "_FakeRealSense":
        return self

    def get_depth_scale(self) -> float:
        return 0.001

    def wait_for_frames(self) -> "_FakeRealSense":
        self.served += 1
        if self.served == self.frames:
            self.io["running"].value = False
        time.sleep(0.001)
        return self

    def process(self, frames: Any) -> "_FakeRealSense":
        return self

    def get_color_frame(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(get_data=lambda: self.color)

    def get_depth_frame(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(get_data=lambda: self.depth)

    def stop(self):
        self.calls.append(("stop",))


class TestRealSenseCamera:
    @pytest.mark.parametrize("serial", [None, "123456"])
    def test_loop_streams_aligned_frames(self, serial: Optional[str], monkeypatch: pytest.MonkeyPatch):
        """The loop asks for BGR color and z16 depth aligned to color, shares intrinsics and the frame, then stops."""
        camera = RealSenseCamera(RealSenseCameraConfig(serial=serial, width=4, height=3, fps=15))
        rs = _FakeRealSense(camera._io, frames=3)
        handlers = []
        monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
        monkeypatch.setattr(signal, "signal", lambda *args: handlers.append(args))
        camera._io["running"].value = True
        camera.loop()
        assert handlers == [(signal.SIGINT, signal.SIG_IGN)]  # Ctrl+C is for the parent's `disconnect`
        assert rs.calls == [("enable_device", serial)] * (serial is not None) + [
            ("enable_stream", "color", 4, 3, "bgr8", 15),
            ("enable_stream", "depth", "z16", 15),
            ("align", "color"),
            ("stop",),
        ]
        np.testing.assert_allclose(camera._io["intrinsics"][:], [600.0, 601.0, 2.0, 1.5, 3, 4, 0.001])
        np.testing.assert_array_equal(np.frombuffer(camera._io["color"], np.uint8, 36), rs.color.ravel())
        np.testing.assert_array_equal(np.frombuffer(camera._io["depth"], np.uint16, 12), rs.depth.ravel())
        assert camera._io["ready"].value

    @pytest.mark.torch
    def test_connect_shares_frames_from_its_process(self, monkeypatch: pytest.MonkeyPatch):
        """`connect` builds `K`; `get_measurement` turns the child's BGR into RGB and depth units into meters."""
        torch = pytest.importorskip("torch")
        monkeypatch.setattr("robokit.real.drivers.realsense.mp", multiprocessing.get_context("fork"))
        camera = RealSenseCamera(RealSenseCameraConfig(width=4, height=3))
        rs = _FakeRealSense(camera._io)
        monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
        camera.connect()
        try:
            frame = camera.get_measurement()
        finally:
            camera.disconnect()
        assert camera._process is None
        np.testing.assert_array_equal(camera.K, [[600.0, 0.0, 2.0], [0.0, 601.0, 1.5], [0.0, 0.0, 1.0]])
        assert frame["rgb"].shape == (1, 3, 4, 3)
        assert frame["rgb"].dtype == torch.uint8
        np.testing.assert_array_equal(frame["rgb"][0].numpy(), rs.color[..., ::-1])
        torch.testing.assert_close(frame["depth"][0], torch.tensor([[0.0, 1.0, 2.0, 65.535]] * 3))
        torch.testing.assert_close(frame["K"][0], torch.tensor(camera.K, dtype=torch.float32))
        rs.fail = True
        with pytest.raises(RuntimeError, match="RealSenseCamera failed to connect"):
            RealSenseCamera(RealSenseCameraConfig(width=4, height=3)).connect()
