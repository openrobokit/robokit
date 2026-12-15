"""`build_sim`: a scene's worlds on the physics backend that a name or a backend's settings pick."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Type


if TYPE_CHECKING:
    from robokit.sim import Sim


@dataclass(frozen=True)
class MjWarpConfig:
    """MuJoCo Warp on the GPU, with the scene's own solver settings."""

    legacy_boxes: bool = False
    """Collide box pairs as MuJoCo 3.3 to 3.11 did, as scenes recorded on those (e.g. LIBERO's) need."""
    iterations: int = 0
    """The solver's iterations at most; 0: the scene's `opt.iterations`."""
    ls_iterations: int = 0
    """Its line search's iterations at most; 0: the scene's `opt.ls_iterations`."""

    def build(self, model: Any, nworld: Any, **kwargs: Any) -> "Sim":
        from robokit.sim.backends.mjwarp import MjWarpSim

        solver = {"iterations": self.iterations, "ls_iterations": self.ls_iterations}
        return MjWarpSim(model, nworld, legacy_boxes=self.legacy_boxes, solver=solver, **kwargs)


@dataclass(frozen=True)
class MujocoConfig:
    """Run MuJoCo's C engine with live CPU views for one CPU world when `cpu_state=True`."""

    def build(self, model: Any, nworld: Any, **kwargs: Any) -> "Sim":
        if kwargs.pop("cpu_state", False):
            import warp as wp

            device = kwargs.get("device")
            if nworld == 1 and device in (None, "cpu"):
                from robokit.sim.backends.mujoco_cpu import MujocoCpuSim

                for name in ("device", "compact_contacts", "njmax", "nconmax", "nccdmax"):  # C MuJoCo sizes its own
                    kwargs.pop(name, None)
                return MujocoCpuSim(model, nworld, **kwargs)
            if device is None and not wp.is_cuda_available():
                kwargs["device"] = "cpu"
            kwargs.pop("compact_contacts", None)
            kwargs["step_refresh"] = True
        from robokit.sim.backends.mujoco import MujocoSim

        return MujocoSim(model, nworld, **kwargs)


@dataclass(frozen=True)
class NeuralConfig:
    """A trained `NeuralDynamics` in place of the physics; MuJoCo Warp's `forward()` for the rest."""

    dynamics: Any = None
    """The model, or its checkpoint's path (`torch.save(dynamics, path)`)."""
    control: Optional[Callable[[], Any]] = None
    """The model's control input, e.g. the actions; None: `ctrl`."""
    context: Optional[Callable[[], Any]] = None
    """The model's context input, e.g. randomized parameters; None: none."""

    def build(self, model: Any, nworld: Any, **kwargs: Any) -> "Sim":
        from robokit.sim.backends.neural import NeuralSim

        return NeuralSim(model, nworld, self.dynamics, self.control, self.context, **kwargs)


@dataclass(frozen=True)
class NewtonConfig:
    """Newton: its MuJoCo Warp solver on Newton's model of the scene, or Featherstone.

    Example:
        >>> NewtonConfig(solver="featherstone").contact_ke
        20000.0
    """

    solver: str = "mjwarp"
    """`"mjwarp"` (`SolverMuJoCo`: the scene's own solver settings) or `"featherstone"` (`SolverFeatherstone`)."""
    contact_ke: float = 2e4
    """Featherstone's penalty contacts' stiffness."""
    contact_kd: float = 200.0
    """Featherstone's penalty contacts' damping."""
    contact_kf: float = 200.0
    """Featherstone's penalty contacts' friction stiffness."""
    limit_ke: float = 2e3
    """Featherstone's penalty joint limits' stiffness."""
    limit_kd: float = 5.0
    """Featherstone's penalty joint limits' damping."""
    substeps: int = 1
    """Rigid steps per timestep for Featherstone or a coupled Newton simulation."""

    def build(self, model: Any, nworld: Any, **kwargs: Any) -> "Sim":
        from robokit.sim.backends.newton import NewtonSim

        return NewtonSim(model, nworld, config=self, **kwargs)


@dataclass(frozen=True)
class PhysXConfig:
    """GPU PhysX's TGS solver through ovphysx, on the scene converted to USD."""

    position_iterations: int = 0
    """Solver position iterations per articulation and body; 0: the scene's `opt.iterations`, from 4 to 32."""
    velocity_iterations: int = 0
    """Solver velocity iterations per articulation and body (with many position iterations, hands blew up at 1)."""
    contact_offset: float = 0.005
    """Each collider's contact offset (m): how far apart contacts start."""

    def build(self, model: Any, nworld: Any, **kwargs: Any) -> "Sim":
        from robokit.sim.backends.physx import PhysXSim

        return PhysXSim(model, nworld, config=self, **kwargs)


BACKENDS: Dict[str, Type[Any]] = {
    "mjwarp": MjWarpConfig, "mujoco": MujocoConfig, "newton": NewtonConfig, "physx": PhysXConfig, "neural": NeuralConfig,
}  # fmt: skip
"""Each backend's settings class by name, built with its defaults when a task names it."""


def build_sim(model: Any, physics: Any = "mjwarp", nworld: Any = 1, **kwargs: Any) -> "Sim":
    """`nworld` worlds of `model` on `physics`: a backend's name (`BACKENDS`) or its settings, such as `MjWarpConfig()`.

    Args:
        model: A `mujoco.MjModel`, or `mujoco.MjSpec` scenes, as `Sim` takes.
        physics: The backend's name or its settings.
        nworld: The worlds, or each scene's.
        kwargs: `Sim`'s `data`, `dt`, `key`, and other settings, plus Newton's optional `deformable` scene declaration.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> import mujoco
        >>> xml = '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        >>> sim = build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 4)
        >>> type(sim).__name__, sim.nworld
        ('MjWarpSim', 4)
    """
    if isinstance(physics, str):
        if physics not in BACKENDS:
            raise ValueError(f"unknown physics {physics!r}: one of {sorted(BACKENDS)}")
        physics = BACKENDS[physics]()
    if not isinstance(physics, MujocoConfig):
        kwargs.pop("cpu_state", None)
    if kwargs.get("deformable") is not None and not isinstance(physics, NewtonConfig):
        raise ValueError("coupled deformables require Newton physics")
    return physics.build(model, nworld, **kwargs)


__all__ = ["BACKENDS", "MjWarpConfig", "MujocoConfig", "NeuralConfig", "NewtonConfig", "PhysXConfig", "build_sim"]
