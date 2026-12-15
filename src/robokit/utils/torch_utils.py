"""Torch building blocks shared by learned models and their learners."""

from typing import Callable, Optional

import torch
from torch import nn


class RunningNorm(nn.Module):
    """Running mean and variance of features, updated in place (CUDA graphs read its buffers), frozen at `max_count`.

    Example:
        >>> norm = RunningNorm(2)
        >>> norm.update(torch.tensor([[1.0, 0.0], [3.0, 0.0]]))
        >>> norm.mean.tolist(), norm(torch.tensor([[2.0, 0.0]])).tolist()
        ([2.0, 0.0], [[0.0, 0.0]])
    """

    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    def __init__(self, dim: int, eps: float = 1e-2, max_count: float = 2e8):
        super().__init__()
        self.eps, self.max_count = eps, max_count
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))

    @torch.no_grad()
    def update(
        self,
        x: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        """Add the rows of `x` (..., dim), those where `valid` (...) is set; `gather`: x -> every GPU's x, stacked."""
        x = x.reshape(-1, x.shape[-1]).float()
        if valid is None:
            n, m, v = x.shape[0], x.mean(0), x.var(0, unbiased=False)
        else:
            wt = valid.reshape(-1, 1).float()
            n = wt.sum().clamp_min(1)
            m = (x * wt).sum(0) / n
            v = ((x - m) ** 2 * wt).sum(0) / n
        if gather is not None:  # every GPU's batch: one population
            mv = gather(torch.stack((m, v)))
            m = mv[:, 0].mean(0)
            v, n = mv[:, 1].mean(0) + ((mv[:, 0] - m) ** 2).mean(0), n * mv.shape[0]
        cnt = self.count
        tot, delta, live = cnt + n, m - self.mean, cnt < self.max_count
        self.var.copy_(torch.where(live, (self.var * cnt + v * n + delta**2 * cnt * n / tot) / tot, self.var))
        self.mean.copy_(torch.where(live, self.mean + delta * n / tot, self.mean))
        self.count.copy_(torch.where(live, tot, cnt))

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()


__all__ = ["RunningNorm"]
