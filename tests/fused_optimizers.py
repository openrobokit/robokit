"""The fused optimizers tests compare: each optimizer built with `fused=True` in its config."""

from dataclasses import replace
from typing import Any, Callable

from robokit.opt.gd.optimizer import AnnealedGDOptimizer, GDOptimizer
from robokit.opt.lbfgs.optimizer import LBFGSOptimizer
from robokit.opt.lm.optimizer import LMOptimizer


def _fused(cls: Any) -> Callable[..., Any]:
    """`cls` with its config's `fused` set."""

    def make(terms: Any, config: Any = None, *args: Any, **kwargs: Any) -> Any:
        return cls(terms, replace(config if config is not None else cls._config_type(), fused=True), *args, **kwargs)

    return make


FusedGD = _fused(GDOptimizer)
FusedAnnealedGD = _fused(AnnealedGDOptimizer)
FusedLBFGS = _fused(LBFGSOptimizer)
FusedLM = _fused(LMOptimizer)
