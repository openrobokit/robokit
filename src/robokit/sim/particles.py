"""Particle material for a scene with coupled rigid and granular dynamics."""

from dataclasses import dataclass
from typing import Any, Literal, Tuple


@dataclass(frozen=True)
class ParticleMaterial:
    """A particle cloud and the rigid geometry it can collide with."""

    positions: Any
    """Initial particle centers, an array of shape (particles, 3) in the scene frame."""
    radius: float
    density: float
    voxel_size: float
    colliders: Tuple[str, ...]
    """Names of static scene geoms that support or contain the particles."""
    proxy_bodies: Tuple[str, ...]
    """Names of rigid scene bodies that exchange contact impulses with the particles."""
    friction: float = 0.7
    yield_pressure: float = 1.0e12
    proxy_mass_scale: float = 1.0
    proxy_mode: Literal["lagged", "staggered"] = "lagged"
    substeps: int = 1
    max_active_cells: int = 32768
    """Active MPM grid cells per world."""


__all__ = ["ParticleMaterial"]
