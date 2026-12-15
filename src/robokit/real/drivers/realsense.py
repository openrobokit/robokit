"""`RealSenseCamera`: an Intel RealSense RGB-D camera over `pyrealsense2`."""

import ctypes
import multiprocessing as mp
import signal
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class RealSenseCameraConfig:
    """A RealSense camera's serial number and color stream."""

    serial: Optional[str] = None
    """The camera's serial number; the first one found when unset."""
    width: int = 1280
    height: int = 720
    fps: int = 30


class RealSenseCamera:
    """An Intel RealSense RGB-D camera over `pyrealsense2`, depth aligned to color, frames captured in a child process.

    Attributes:
        K: The `(3, 3)` color intrinsics, set by `connect()`.

    Example:
        >>> RealSenseCamera(RealSenseCameraConfig(serial="123456")).K is None  # nothing connects until `connect()`
        True
    """

    _MAX_PIXELS = 1920 * 1080

    device = "cpu"  # where its frames live

    def __init__(self, config: RealSenseCameraConfig = RealSenseCameraConfig()):
        self._io: Dict[str, Any] = {
            "color": mp.Array(ctypes.c_uint8, self._MAX_PIXELS * 3, lock=False),  # raw: no lock, numpy views
            "depth": mp.Array(ctypes.c_uint16, self._MAX_PIXELS, lock=False),
            "intrinsics": mp.Array(ctypes.c_double, 7),  # fx, fy, cx, cy, height, width, depth scale
            "running": mp.Value(ctypes.c_bool, False),
            "ready": mp.Value(ctypes.c_bool, False),
        }
        self.config = config
        self._process: Optional[mp.Process] = None
        self.K: Optional[np.ndarray] = None

    def connect(self):
        """Start capturing and wait for the first frame."""
        self._io["running"].value, self._io["ready"].value = True, False
        process = mp.Process(target=self.loop, daemon=True)
        process.start()  # before `_process` is set: a spawned child gets a copy of `self` without it
        self._process = process
        while not self._io["ready"].value:
            if not process.is_alive():
                raise RuntimeError("RealSenseCamera failed to connect; see the error above")
            time.sleep(0.01)
        fx, fy, cx, cy = self._io["intrinsics"][:4]
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    def disconnect(self):
        """Stop capturing."""
        self._io["running"].value = False
        if self._process is not None:
            self._process.join(timeout=5.0)
            self._process = None

    def get_measurement(self) -> Dict[str, Any]:
        """The latest frame, as tensors of one world.

        Returns:
            `"rgb"` `(1, H, W, 3)` uint8, `"depth"` `(1, H, W)` float32 meters (0 where invalid) and `"K"` `(1, 3, 3)`.
        """
        import torch

        intrinsics = self._io["intrinsics"]
        h, w, scale = int(intrinsics[4]), int(intrinsics[5]), intrinsics[6]
        bgr = np.frombuffer(self._io["color"], dtype=np.uint8, count=h * w * 3).reshape(h, w, 3)
        depth = np.frombuffer(self._io["depth"], dtype=np.uint16, count=h * w).reshape(h, w)
        rgb, meters = bgr[..., ::-1].copy(), depth.astype(np.float32) * np.float32(scale)
        frame = {"rgb": rgb, "depth": meters, "K": np.asarray(self.K, dtype=np.float32)}
        return {name: torch.from_numpy(value)[None] for name, value in frame.items()}

    def loop(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches the whole group; `disconnect` stops the camera
        import pyrealsense2 as rs  # pyright: ignore[reportMissingImports]

        c, io, config = self.config, self._io, rs.config()
        if c.serial is not None:
            config.enable_device(c.serial)
        config.enable_stream(rs.stream.color, c.width, c.height, rs.format.bgr8, c.fps)
        config.enable_stream(rs.stream.depth, rs.format.z16, c.fps)
        pipeline = rs.pipeline()
        profile = pipeline.start(config)
        align = rs.align(rs.stream.color)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        io["intrinsics"][:] = [intr.fx, intr.fy, intr.ppx, intr.ppy, intr.height, intr.width, scale]
        pixels = intr.height * intr.width
        color_view = np.frombuffer(io["color"], dtype=np.uint8, count=pixels * 3)
        depth_view = np.frombuffer(io["depth"], dtype=np.uint16, count=pixels)
        while io["running"].value:
            frames = align.process(pipeline.wait_for_frames())
            color_view[:] = np.asarray(frames.get_color_frame().get_data()).ravel()
            depth_view[:] = np.asarray(frames.get_depth_frame().get_data()).ravel()
            io["ready"].value = True
        pipeline.stop()
