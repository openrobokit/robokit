"""Batched simulation: `Sim`'s worlds as Warp arrays, stepped by a private backend that `build_sim` picks."""

from typing import TYPE_CHECKING

from robokit.sim.backend import BACKENDS, MjWarpConfig, MujocoConfig, NeuralConfig, NewtonConfig, PhysXConfig, build_sim
from robokit.sim.particles import ParticleMaterial
from robokit.sim.render import RENDERERS, RenderConfig


if TYPE_CHECKING:
    from robokit.sim import mjcf_scene, usd_scene
    from robokit.sim.backends.neural import Layout, NeuralDynamics
    from robokit.sim.base import Sim
    from robokit.sim.contact import ContactTarget, fit_contacts
    from robokit.sim.deformables import Rod, Rods
    from robokit.sim.driver import MotorDriver, SimDriver
    from robokit.sim.dynamics import QposVar, SimDynamics, SimKey
    from robokit.sim.entity import Entity
    from robokit.sim.mjcf_scene import SceneConfig
    from robokit.sim.sensor import ContactSensor


_LAZY = {
    "Sim": "base", "MotorDriver": "driver", "ContactTarget": "contact", "fit_contacts": "contact", "SimDriver": "driver", "QposVar": "dynamics",
    "SimDynamics": "dynamics", "SimKey": "dynamics", "Entity": "entity", "SceneConfig": "mjcf_scene",
    "ContactSensor": "sensor", "Rod": "deformables", "Rods": "deformables", "mjcf_scene": "mjcf_scene", "usd_scene": "usd_scene",
    "Layout": "backends.neural", "NeuralDynamics": "backends.neural",
}  # fmt: skip
"""Each name's module (a module: itself), imported on first use: MuJoCo Warp needs Python >= 3.10."""


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        module = importlib.import_module(f"robokit.sim.{_LAZY[name]}")
        return module if name == _LAZY[name] else getattr(module, name)
    raise AttributeError(f"module 'robokit.sim' has no attribute {name!r}")


__all__ = [
    "BACKENDS", "RENDERERS", "ContactSensor", "ContactTarget", "Entity", "Layout", "MjWarpConfig", "MotorDriver", "MujocoConfig", "NeuralConfig",
    "NeuralDynamics", "NewtonConfig", "ParticleMaterial", "PhysXConfig", "QposVar", "RenderConfig", "Rod", "Rods", "SceneConfig", "Sim", "SimDriver",
    "SimDynamics", "SimKey", "build_sim", "fit_contacts", "mjcf_scene", "usd_scene",
]  # fmt: skip
