"""Fused optimizers, terms' sums; rules: 1 iteration kernels, 2 work pairs, 3 copies, 4 windows, 5 barriers, memory."""

from robokit.opt.fused._evaluator import AROUND_FIELDS, Around, FusedBackend, FusedEvaluator
from robokit.opt.fused.cost import (
    HERE,
    RES,
    Accumulate,
    Entry,
    FusedCost,
    FusedLayout,
    FusionError,
    Item,
    bound,
    entry,
    fused_func,
    lanes,
)


__all__ = [
    "AROUND_FIELDS",
    "HERE",
    "RES",
    "Accumulate",
    "Around",
    "Entry",
    "FusedBackend",
    "FusedCost",
    "FusedEvaluator",
    "FusedLayout",
    "FusionError",
    "Item",
    "bound",
    "entry",
    "fused_func",
    "lanes",
]
