# pyright: reportMissingImports=false
"""`EngineSim`: a `Sim` whose `step()` runs another engine; its MuJoCo data stays what every reader sees."""

from typing import List, Literal, Union

import numpy as np
import warp as wp

from robokit.sim.base import _BATCHED, Sim


_PUSHED = ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat")
"""The data fields an engine starts each physics step from."""


@wp.kernel
def _tick_kernel(time: wp.array(dtype=float), dt: float):
    w = wp.tid()
    time[w] = time[w] + dt


class EngineSim(Sim):
    """`Sim`'s worlds stepped by another engine (`_push`, `_advance`, `_pull`; `_push_model` at reset)."""

    def step(self, refresh: Union[bool, Literal["kinematics"]] = False, *, rollout: bool = False):
        """Advance `substeps` engine steps of `mjm.opt.timestep`, each followed by `forward()`: always refreshed."""
        dt = float(self.mjm.opt.timestep)
        self.forward()  # `substep_sensordata[k]`: the state before substep k, as MuJoCo Warp's
        for k in range(self.substeps):
            wp.copy(self.data.substep_sensordata, self._d.sensordata, dest_offset=k * self._d.sensordata.size)
            self._push()
            self._advance(dt)
            self._pull()
            wp.launch(_tick_kernel, dim=self.nworld, inputs=[self.data.time, dt], device=self.device)
            self.forward()

    def reset(self, mask: wp.array):
        """`Sim.reset`, then the masked worlds' model rows to the engine."""
        super().reset(mask)
        if self.__dict__.get("_ready"):  # not while `Sim.__init__` starts the worlds, before the engine is
            self._push_model(np.asarray(mask.numpy(), dtype=bool))

    def batched_model(self) -> List[str]:
        """The model fields with a row per world, which `MjModel` has too: what `_push_model` hands the engine."""
        return [f for f in sorted(_BATCHED) if hasattr(self.mjm, f) and getattr(self._m, f).shape[0] == self.nworld]

    def _push(self):
        raise NotImplementedError

    def _advance(self, dt: float):
        raise NotImplementedError

    def _pull(self):
        raise NotImplementedError

    def _push_model(self, mask: np.ndarray):
        raise NotImplementedError


__all__ = ["EngineSim"]
