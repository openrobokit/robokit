"""Single-world MuJoCo simulation with live, double-precision CPU views."""

from typing import TYPE_CHECKING, Any, Callable, Dict, Literal, Mapping, Optional, Sequence, Union

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import warp as wp

from robokit.sim.base import _STATE, Sim, _initial_data
from robokit.xform.numpy.rotation_conversions import matrix_to_quaternion


if TYPE_CHECKING:
    from robokit.sim import Entity


class _TorchFields:
    """Batch the NumPy views of a MuJoCo model or data without copying."""

    def __init__(self, owner: Any):
        self._owner = owner

    def __getattr__(self, name: str) -> Any:
        import torch

        if name.endswith("_xquat") and not hasattr(self._owner, name):  # MuJoCo before 4.1: matrices, a fresh copy
            R = getattr(self._owner, name[: -len("quat")] + "mat").reshape(-1, 3, 3)
            return torch.from_numpy(matrix_to_quaternion(R))[None]
        value = getattr(self._owner, name)
        if not isinstance(value, np.ndarray):
            raise AttributeError(name)
        view = torch.from_numpy(value)[None]
        if name.endswith("xmat"):
            view = view.reshape(1, value.shape[0], 3, 3)
        if not name.startswith("efc_"):  # constraint rows: sized anew by every `forward()`
            self.__dict__[name] = view
        return view


class _Fields:
    def __init__(self, owner: Any):
        self.torch = _TorchFields(owner)

    def __getattr__(self, name: str) -> Any:
        value = wp.from_torch(getattr(self.torch, name))
        if name in self.torch.__dict__:  # a live view, not a copy
            self.__dict__[name] = value
        return value


class MujocoCpuSim(Sim):
    """MuJoCo's C engine in one CPU world with direct access to its state."""

    physics: str = "mujoco"

    stream: Optional[wp.Stream] = None
    graph_revision: int = 0
    model_is_live: bool = True

    def __init__(
        self,
        model: Any,
        nworld: int = 1,
        *,
        data: Optional[Union[mujoco.MjData, Mapping[str, Any]]] = None,
        key: Optional[str] = None,
        substeps: int = 1,
        dt: Optional[float] = None,
        step_refresh: Union[bool, Literal["kinematics"]] = True,
    ):
        self.mjm = model.compile() if isinstance(model, mujoco.MjSpec) else model
        self.native = _initial_data(self.mjm, data, key)
        self._initial_state = {f: np.copy(getattr(self.native, f)) for f in _STATE}  # what `reset` restores
        self.data, self.model = _Fields(self.native), _Fields(self.mjm)
        self._sensors = {
            self.mjm.sensor(i).name: self.data.torch.sensordata[:, int(start) : int(start + dim)]
            for i, (start, dim) in enumerate(zip(self.mjm.sensor_adr, self.mjm.sensor_dim))
        }
        self.device, self.nworld = wp.get_device("cpu"), nworld
        self.substeps = substeps if dt is None else round(dt / self.mjm.opt.timestep)
        if dt is not None and abs(dt - self.substeps * self.mjm.opt.timestep) > 1e-9:
            raise ValueError(f"the control step {dt} s is not a multiple of the timestep {self.mjm.opt.timestep} s")
        self.step_refresh: Union[bool, Literal["kinematics"]] = step_refresh
        self._key = key
        self._prepared = False

    def build_entity(self, prefix: str, soft_joint_pos_limit_factor: float = 1.0) -> "Entity":
        """Build an entity whose defaults come from this world's initial state or keyframe."""
        from robokit.sim.entity import Entity

        return Entity(self, prefix, self._initial_state["qpos"], soft_joint_pos_limit_factor)

    def step(self, refresh: Optional[Union[bool, Literal["kinematics"]]] = None, *, rollout: bool = False):
        """Step the C engine and refresh poses or position- and velocity-dependent fields."""
        model, data = self.mjm, self.native
        refresh = self.step_refresh if refresh is None else refresh
        if refresh is True and self._prepared and model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4:
            mujoco.mj_step2(model, data)
            if self.substeps > 1:
                mujoco.mj_step(model, data, nstep=self.substeps - 1)
        else:
            mujoco.mj_step(model, data, nstep=self.substeps)
        self._prepared = False
        if rollout and refresh == "kinematics":
            self.kinematics()
        elif refresh:
            mujoco.mj_step1(model, data)
            self._prepared = True

    def rollout_step(self):
        """Step, refreshing only kinematics when that is all the caller uses."""
        self.step(rollout=True)

    def forward(self):
        """Refresh all derived state and sensors."""
        mujoco.mj_forward(self.mjm, self.native)
        self._prepared = True

    def kinematics(self):
        """Refresh body, geom, site and camera frames."""
        mujoco.mj_kinematics(self.mjm, self.native)
        if self.mjm.ncam:
            mujoco.mj_camlight(self.mjm, self.native)
        self._prepared = False

    def reset(self, mask: wp.array):
        """Return the world to its initial state (`data`, else keyframe `key`'s) if the mask selects it."""
        if not mask.numpy()[0]:
            return
        if self._key is None:
            mujoco.mj_resetData(self.mjm, self.native)
        else:
            mujoco.mj_resetDataKeyframe(self.mjm, self.native, self.mjm.key(self._key).id)
        for f, value in self._initial_state.items():
            if f == "time":
                self.native.time = float(value)
            else:
                getattr(self.native, f)[:] = value
        self._prepared = False

    def state(self, world: int = 0) -> Dict[str, np.ndarray]:
        """The world's `qpos`, `qvel`, `act`, `ctrl`, `qacc_warmstart` and `time`: a start for `build_sim`'s `data`."""
        return {f: np.array(getattr(self.native, f)) for f in _STATE}

    def _mjdata(self, world: int) -> mujoco.MjData:
        return self.native  # as of the last `forward()`

    def inverse(self):
        """Recompute `qfrc_inverse` from `qpos`, `qvel` and `qacc`, as `mj_inverse`."""
        mujoco.mj_inverse(self.mjm, self.native)

    def reset_batch(self, edit: Callable, ids: Any, fields: Sequence[str], settle_steps: int, refresh: Any):
        """Edit the selected world's initial state, optionally settling it before starting the clock."""
        wp_mask = wp.ones(1, dtype=int, device=self.device)
        self.reset(wp_mask)
        if settle_steps:
            self.forward()
        edit(self, ids)
        if settle_steps:
            mujoco.mj_step(self.mjm, self.native, nstep=settle_steps)
            self.native.time = 0.0
        self.forward()

    def contact_mask(self) -> Any:
        """Find collisions at the current positions without taking a physics step."""
        import torch

        self.kinematics()
        mujoco.mj_collision(self.mjm, self.native)
        return torch.tensor([self.native.ncon > 0])

    def get_sensor(self, name: str) -> Any:
        """Read the current values of one named sensor."""
        return self._sensors[name]

    def resized(self, nworld: int) -> Any:
        """Make a simulator using this model and the requested world count."""
        from robokit.sim import build_sim

        return build_sim(
            self.mjm,
            "mujoco",
            nworld,
            device="cpu",
            substeps=self.substeps,
            key=self._key,
            step_refresh=self.step_refresh,
            cpu_state=True,
        )
