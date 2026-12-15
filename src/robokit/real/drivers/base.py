"""`RealDriver`: the `robokit.env` device every real arm and hand subclasses, its loop in a child process."""

import ctypes
import multiprocessing as mp
import signal
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


class RealDriver:
    """A device loop that tracks the shared `target` `q` and publishes the measured `current`; drivers implement `loop`.

    Args:
        urdf: The device's model, as a path or text, whose joint `limits` each target is clipped to.
        sensed: Shapes of more measurements, such as fingertip forces, to share and add to `get_measurement`.
    """

    device = "cpu"  # where its measurements live

    def __init__(self, joint_names: Sequence[str], urdf: Union[str, Path], sensed: Mapping[str, Tuple[int, ...]] = {}):
        from robokit.robo.robot_spec import RobotSpec

        self.joint_names: Tuple[str, ...] = tuple(joint_names)
        spec = RobotSpec.parse_urdf(urdf)
        limits = dict(zip(spec.actuated_joint_names, spec.actuated_joint_limits))
        self.limits = np.array([limits[name] for name in self.joint_names], dtype=np.float64)
        self._shapes = dict(sensed)
        n = len(self.joint_names)
        self._io: Dict[str, Any] = {"target": mp.Array(ctypes.c_double, n), "current": mp.Array(ctypes.c_double, n)}
        self._io.update({name: mp.Array(ctypes.c_double, int(np.prod(shape))) for name, shape in sensed.items()})
        self._io.update({name: mp.Value(ctypes.c_bool, False) for name in ("commanded", "running", "ready")})
        self._process: Optional[mp.Process] = None

    def connect(self):
        """Start the loop and wait until it has read the device's first position, which becomes the target."""
        self._io["running"].value, self._io["ready"].value, self._io["commanded"].value = True, False, False
        process = mp.Process(target=self._run, daemon=True)
        process.start()  # before `_process` is set: a spawned child gets a copy of `self` without it
        self._process = process
        while not self._io["ready"].value:
            if not process.is_alive():
                raise RuntimeError(f"{type(self).__name__} failed to connect; see the error above")
            time.sleep(0.01)

    def disconnect(self):
        """Stop the loop; it stops the device its own way."""
        self._io["running"].value = False
        if self._process is not None:
            self._process.join(timeout=5.0)
            self._process = None

    def get_measurement(self) -> Dict[str, Any]:
        """The measured `"q"` `(1, len(joint_names))` and each `sensed` value `(1, *shape)`, as float32 tensors.

        Raises:
            RuntimeError: Once the loop has stopped.
        """
        import torch

        if self._process is None or not self._process.is_alive() or not self._io["ready"].value:
            raise RuntimeError(f"{type(self).__name__} is not running")  # or has not read the device yet
        state = {"q": np.array(self._io["current"][:])}
        state.update({name: np.array(self._io[name][:]).reshape(shape) for name, shape in self._shapes.items()})
        return {name: torch.tensor(value, dtype=torch.float32)[None] for name, value in state.items()}

    def send_command(self, q: Any):
        """Track target positions `q` `(1, len(joint_names))` from now on, each clipped to its joint's `limits`."""
        q = np.asarray(q.cpu() if hasattr(q, "cpu") else q, dtype=np.float64)
        if q.shape != (1, len(self.joint_names)) or not np.isfinite(q).all():
            raise ValueError(f"expected (1, {len(self.joint_names)}) finite targets, got {q}")
        self._io["target"][:] = np.clip(q[0], self.limits[:, 0], self.limits[:, 1])
        self._io["commanded"].value = True

    def move_to(self, goal: Mapping[str, float], max_velocity: float, tol: float = 0.02, wait: float = 1.0) -> float:
        """Move straight to `goal`, the other joints held, then wait for it; returns the largest miss (rad).

        Args:
            goal: The target `{joint name: rad}`.
            max_velocity: Each joint's speed cap (rad/s).
            tol: The miss (rad) that ends the wait.
            wait: The longest wait (s) after the move.

        Raises:
            ValueError: A goal joint unknown or outside its limits, before any move.
            RuntimeError: Once the loop has stopped.
        """
        idx = [self.joint_names.index(name) for name in goal if name in self.joint_names]
        end_goal = np.array([goal[self.joint_names[i]] for i in idx])
        lower, upper = self.limits[idx].T
        if len(idx) < len(goal) or not np.all((lower - 1e-6 <= end_goal) & (end_goal <= upper + 1e-6)):
            raise ValueError(f"nothing moved: a joint of {dict(goal)} is unknown or outside its limits")
        start = np.asarray(self.get_measurement()["q"][0], dtype=np.float64)
        end = start.copy()
        end[idx] = end_goal
        dt = 0.02
        steps = max(1, int(np.ceil(np.abs(end - start).max() / (max_velocity * dt) - 1e-9)))
        for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
            self.send_command((start + (end - start) * s)[None])
            time.sleep(dt)
        deadline = time.monotonic() + wait
        while True:
            miss = float(np.abs(np.asarray(self.get_measurement()["q"][0])[idx] - end_goal).max(initial=0.0))
            if miss <= tol or time.monotonic() > deadline:
                return miss
            time.sleep(dt)

    def _run(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches the whole group; `disconnect` stops the device
        self.loop()

    def loop(self):
        """In a child process, set `_io["ready"]` once the device answers and stop it when `_io["running"]` clears."""
        raise NotImplementedError
