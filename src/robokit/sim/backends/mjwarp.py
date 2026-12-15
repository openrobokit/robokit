# pyright: reportMissingImports=false
"""`MjWarpSim`: MuJoCo Warp steps the worlds, with the scene's own solver settings (`physics="mjwarp"`)."""

import dataclasses
from typing import Any, Callable, Dict, Literal, Optional, Union

import mujoco_warp as mjw
import warp as wp

from robokit.sim.base import Sim


class MjWarpSim(Sim):
    """`Sim`'s worlds stepped by MuJoCo Warp's `step`; on a GPU each `step()` is one cached CUDA graph."""

    def __init__(self, *args: Any, legacy_boxes: bool = False, solver: Optional[Dict[str, int]] = None, **kwargs: Any):
        self.legacy_boxes = legacy_boxes  # box pairs as MuJoCo 3.3 to 3.11 collided them (`MjWarpConfig.legacy_boxes`)
        super().__init__(*args, **kwargs)
        self._args["legacy_boxes"], self._args["solver"] = legacy_boxes, solver
        for name, value in (solver or {}).items():  # `MjWarpConfig.iterations`, `ls_iterations`: 0 keeps the scene's
            if value:
                setattr(self._m.opt, name, value)
        if legacy_boxes:  # MuJoCo Warp then collides box pairs with its primitive table, which `_launch` swaps in
            self._m.opt.disableflags |= int(mjw.DisableBit.NATIVECCD)
        self.rollout_step = self._rollout_step if self.step_refresh == "kinematics" else None

    def _launch(self, name: Optional[str], body: Callable[[], None]):
        if not self.legacy_boxes:
            return super()._launch(name, body)
        from robokit.sim._box_box import legacy_box_box

        def legacy():
            with legacy_box_box():
                body()

        return super()._launch(name, legacy)

    def _rollout_step(self):
        self.step(rollout=True)

    def step(self, refresh: Optional[Union[bool, Literal["kinematics"]]] = None, *, rollout: bool = False):
        """Advance `substeps`, optionally refresh the final state, and omit auxiliary work in pose-only rollouts."""
        model, data = self._m, self._d
        refresh = self.step_refresh if refresh is None else refresh
        poses_only = (
            rollout
            and refresh == "kinematics"
            and self.device.is_cuda
            and model.opt.integrator == mjw.IntegratorType.RK4
            and not model.opt.enableflags & mjw.EnableBit.SLEEP
            and not any((model.nsensor, model.ntendon, model.neq, model.nflex, model.na, data.naconmax))
            and not any(vars(model.callback).values())
        )

        def body():
            physics = model
            if poses_only:
                option = dataclasses.replace(model.opt, enableflags=model.opt.enableflags & ~mjw.EnableBit.ENERGY)
                physics = dataclasses.replace(model, opt=option, ncam=0, nlight=0)
            for k in range(self.substeps):
                mjw.step(physics, data)
                wp.copy(self.data.substep_sensordata, data.sensordata, dest_offset=k * data.sensordata.size)

            if refresh == "kinematics":
                self._kinematics()
            elif refresh:
                mjw.fwd_position(model, data, factorize=False)
                mjw.sensor_pos(model, data)
                mjw.fwd_velocity(model, data)
                mjw.sensor_vel(model, data)

        name = "step_kinematics" if refresh == "kinematics" else "step_refresh" if refresh else "step"
        self._launch("step_rollout" if poses_only else name, body)


__all__ = ["MjWarpSim"]
