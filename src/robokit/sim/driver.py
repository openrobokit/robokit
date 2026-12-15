"""`SimDriver`: what the actuators of a `Sim` drive, as a `robokit.env` device over its worlds."""

from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch


if TYPE_CHECKING:
    from robokit.sim.base import Sim


class SimDriver:
    """A driver over the joints or tendons of `sim` in all its worlds, reading `"q"` and writing actuator `ctrl`.

    Args:
        sim: The simulation; the env's `sim.step()` applies the commands.
        joint_names: Joints or tendons to drive; None takes every one an actuator drives, in `ctrl` order.
        sensors: More measurements, each name mapped to sensor names stacked into `(worlds, len(names), dim)`.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> from robokit.sim import build_sim
        >>> xml = '<mujoco><worldbody><body><joint name="a"/><geom size=".1"/><site name="s"/></body></worldbody>'
        >>> xml += '<actuator><position joint="a" kp="10"/></actuator><sensor><jointpos joint="a" name="p"/></sensor>'
        >>> xml += "</mujoco>"
        >>> driver = SimDriver(build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2), sensors=dict(angle=["p"]))
        >>> driver.send_command(torch.tensor([[0.5], [-0.5]], device=driver.device))
        >>> driver.joint_names, driver.sim.data.torch.ctrl.tolist(), driver.get_measurement()["angle"].shape
        (('a',), [[0.5], [-0.5]], torch.Size([2, 1, 1]))
    """

    def __init__(
        self, sim: "Sim", joint_names: Optional[Sequence[str]] = None, sensors: Mapping[str, Sequence[str]] = {}
    ):
        mjm = sim.mjm
        self.sim, self.device = sim, sim.data.torch.qpos.device
        tendon = mujoco.mjtTrn.mjTRN_TENDON
        acting = {}  # each joint or tendon an actuator drives: that actuator, in `ctrl` order
        for a in range(mjm.nu):
            kind, i = mjm.actuator_trntype[a], int(mjm.actuator_trnid[a, 0])
            name = (
                mjm.joint(i).name
                if kind == mujoco.mjtTrn.mjTRN_JOINT
                else mjm.tendon(i).name
                if kind == tendon
                else None
            )
            if name in acting:
                raise ValueError(f"two actuators drive {name!r}: {acting[name]} and {a}")
            if name is not None:
                acting[name] = a
        self.joint_names = tuple(acting if joint_names is None else joint_names)
        missing = [name for name in self.joint_names if name not in acting]
        if missing:
            raise ValueError(f"neither a joint nor a tendon with an actuator: {missing}")
        actuators = [acting[name] for name in self.joint_names]
        self._ctrl = torch.tensor(actuators, device=self.device)
        self.in_order = actuators == list(range(mjm.nu))
        """Whether it drives every actuator, in `ctrl` order: commands are `ctrl` itself."""
        tendons = [k for k, a in enumerate(actuators) if mjm.actuator_trntype[a] == tendon]
        qpos = [0 if k in tendons else int(mjm.jnt_qposadr[mjm.actuator_trnid[a, 0]]) for k, a in enumerate(actuators)]
        self._qpos = torch.tensor(qpos, device=self.device)
        self._tendons: Optional[Tuple[torch.Tensor, torch.Tensor]] = None  # their columns in "q", their ids
        if tendons:
            ids = [int(mjm.actuator_trnid[actuators[k], 0]) for k in tendons]
            self._tendons = (torch.tensor(tendons, device=self.device), torch.tensor(ids, device=self.device))
        self._sensors: Dict[str, Tuple[torch.Tensor, int, int]] = {}
        for reading, names in sensors.items():
            ids = [mjm.sensor(name).id for name in names]
            dim = int(mjm.sensor_dim[ids[0]])
            if any(int(mjm.sensor_dim[i]) != dim for i in ids):
                raise ValueError(f"{reading}: sensors of different sizes {[int(mjm.sensor_dim[i]) for i in ids]}")
            index = [int(mjm.sensor_adr[i]) + k for i in ids for k in range(dim)]
            self._sensors[reading] = (torch.tensor(index, device=self.device), len(ids), dim)

    def connect(self):
        """The sim is always there."""

    def disconnect(self):
        """Nothing to release."""

    def get_measurement(self) -> Dict[str, torch.Tensor]:
        """`"q"` `(worlds, len(joint_names))` and each sensor reading `(worlds, len(names), dim)`."""
        data = self.sim.data.torch
        state = {"q": data.qpos[:, self._qpos]}
        if self._tendons is not None:
            columns, ids = self._tendons
            state["q"][:, columns] = data.ten_length[:, ids]
        for reading, (index, count, dim) in self._sensors.items():
            state[reading] = data.sensordata[:, index].view(-1, count, dim)
        return state

    def send_command(self, q: torch.Tensor):
        """Write `(worlds, len(joint_names))` to their actuators' `ctrl`."""
        if self.in_order:
            self.sim.data.torch.ctrl.copy_(q)
        else:
            self.sim.data.torch.ctrl[:, self._ctrl] = q


class MotorDriver:
    """A device that writes controls in the model's actuator order."""

    def __init__(self, sim: Any):
        self.ctrl = sim.data.torch.ctrl
        self.device = self.ctrl.device
        self.joint_names = tuple(sim.mjm.actuator(i).name or str(i) for i in range(sim.mjm.nu))

    def connect(self):
        """The simulated actuator is ready at construction."""

    def disconnect(self):
        """The simulator owns the actuator buffers."""

    def get_measurement(self) -> Dict[str, torch.Tensor]:
        return {}

    def send_command(self, action: torch.Tensor):
        self.ctrl.copy_(action)


__all__ = ["MotorDriver", "SimDriver"]
