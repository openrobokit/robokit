"""Elastic cable descriptions for the Newton backend."""

from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple


@dataclass(frozen=True)
class Rod:
    """A cable's centerline in world coordinates and its elastic and contact material."""

    points: Sequence[Tuple[float, float, float]]
    radius: float
    density: float
    anchor_first: bool = False
    stretch_stiffness: float = 1.0e7
    stretch_damping: float = 200.0
    bend_stiffness: float = 5.0
    bend_damping: float = 1.0
    tip_length: float = 0.0
    tip_stiffness: float = 100.0
    friction: float = 1.0
    inertia_regularization: float = 0.0


@dataclass(frozen=True)
class Rods:
    """Named rods and the iteration counts of their VBD and contact coupling solves."""

    rods: Mapping[str, Rod]
    vbd_iterations: int = 12
    coupling_iterations: int = 2


__all__ = ["Rod", "Rods"]
