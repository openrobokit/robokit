"""Import-only `nvdiffrast` stand-in, so CPU tests reach the hand-eye math; every render call raises."""

import importlib.util
import sys
import types
from typing import Optional


HAS_NVDIFFRAST = importlib.util.find_spec("nvdiffrast") is not None


def _render(*args, **kwargs):
    """Fail loudly: CPU tests never rasterize."""
    raise RuntimeError("nvdiffrast is not installed; rendering needs it and CUDA")


class _RasterizeContext:
    """The rasterizer handle terms cache at `resolve`; it never renders."""

    def __init__(self, device: Optional[int] = None):
        self.device = device


def install():
    """Register the stand-in when PyTorch is present and the real `nvdiffrast` is not."""
    if HAS_NVDIFFRAST or "nvdiffrast" in sys.modules or importlib.util.find_spec("torch") is None:
        return
    import torch

    ops = types.ModuleType("nvdiffrast.torch.ops")
    ops._antialias_func, ops._get_plugin = torch.autograd.Function, _render
    dr = types.ModuleType("nvdiffrast.torch")
    dr.ops, dr.RasterizeCudaContext = ops, _RasterizeContext
    dr.rasterize = dr.interpolate = dr.antialias = _render
    root = types.ModuleType("nvdiffrast")
    root.torch = dr
    sys.modules.update({"nvdiffrast": root, "nvdiffrast.torch": dr, "nvdiffrast.torch.ops": ops})
