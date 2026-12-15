# pyright: reportMissingImports=false
"""`MujocoSim`: MuJoCo's C engine steps the worlds on the CPU, world by world (`physics="mujoco"`): the reference."""

import copy
from typing import Any, List

import mujoco
import numpy as np

from robokit.sim.backends.engine import _PUSHED, EngineSim


class MujocoSim(EngineSim):
    """MuJoCo's C engine on the CPU, one `MjData` per world; the state lives on `device` as every `Sim`'s.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .3"><freejoint/>'
        >>> model = mujoco.MjModel.from_xml_string(xml + '<geom size=".1"/></body></worldbody></mujoco>')
        >>> from robokit.sim import build_sim
        >>> sim, warp = (build_sim(model, p, 2, substeps=50, device="cpu") for p in ("mujoco", "mjwarp"))
        >>> sim.step(), warp.step(refresh=True)  # 0.1 s onto the plane; derived fields at the final state, as here
        (None, None)
        >>> (
        ...     np.allclose(sim.data.qpos.numpy(), warp.data.qpos.numpy(), atol=1e-6),
        ...     np.allclose(sim.data.xpos.numpy(), warp.data.xpos.numpy(), atol=1e-6),
        ... )
        (True, True)
    """

    physics: str = "mujoco"

    def __init__(self, model: Any, nworld: Any, **kwargs: Any):
        super().__init__(model, nworld, **kwargs)
        self._models: List[mujoco.MjModel] = [self.mjm] * self.nworld  # a world's own copy once its rows differ
        self._worlds_data = [mujoco.MjData(self.mjm) for _ in range(self.nworld)]
        self._push_model(np.ones(self.nworld, dtype=bool))
        self._ready = True

    def _push(self):
        d = self._d
        for f in _PUSHED:
            rows = getattr(d, f).numpy().reshape(self.nworld, -1)
            for w, data in enumerate(self._worlds_data):
                getattr(data, f).flat[:] = rows[w]

    def _advance(self, dt: float):
        for model, data in zip(self._models, self._worlds_data):
            mujoco.mj_step(model, data)

    def _pull(self):
        d = self._d
        for f in ("qpos", "qvel", "act"):
            out = getattr(d, f)
            out.assign(np.stack([getattr(data, f) for data in self._worlds_data]).reshape(out.shape))

    def _push_model(self, mask: np.ndarray):
        fields = {f: getattr(self._m, f).numpy() for f in self.batched_model()}
        gravity = self._m.opt.gravity.numpy().reshape(-1, 3)  # a row per world once a task sets them
        for w in np.flatnonzero(mask):
            g = gravity[w % len(gravity)]
            if self._models[w] is self.mjm and (
                not np.allclose(g, self.mjm.opt.gravity)
                or any(
                    not np.array_equal(rows[w].ravel(), np.ravel(getattr(self.mjm, f))) for f, rows in fields.items()
                )
            ):
                self._models[w] = copy.deepcopy(self.mjm)
            if self._models[w] is not self.mjm:
                self._models[w].opt.gravity[:] = g
                for f, rows in fields.items():
                    out = getattr(self._models[w], f)
                    if out.size == rows[w].size:  # MuJoCo Warp's own layouts (padded, packed) stay shared
                        out.flat[:] = rows[w].ravel()


__all__ = ["MujocoSim"]
