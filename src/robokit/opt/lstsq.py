"""Linear least squares on LM, in place of `np.linalg.lstsq` and `torch.linalg.lstsq`."""

from enum import Enum
from typing import TYPE_CHECKING, Dict, Optional, cast

import numpy as np
import warp as wp

from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.optimizer import ResidualCost
from robokit.opt.var_values import VarValues, VectorVar
from robokit.utils.warp_utils import wp_device_type


if TYPE_CHECKING:
    import torch


class _Key(Enum):
    X = 0


_SOLVERS: Dict[tuple, tuple] = {}  # (batch, rows, columns, device) -> (term, solver, values, load), each a CUDA graph


@wp.kernel
def _load_kernel(
    A: wp.array3d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    A_own: wp.array3d(dtype=wp.float32),
    b_own: wp.array2d(dtype=wp.float32),
    x: wp.array2d(dtype=wp.float32),
):
    i, j, k = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    A_own[i, j, k] = A[i, j, k]
    if k == 0:
        b_own[i, j] = b[i, j]
    if j == 0:  # the start
        x[i, k] = 0.0


@wp.kernel
def _residual_kernel(
    A: wp.array3d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    x: wp.array2d(dtype=wp.float32),
    row_offset: int,
    out: wp.array2d(dtype=wp.float32),
):
    i, j = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    r = -b[i, j]
    for k in range(A.shape[2]):
        r += A[i, j, k] * x[i, k]
    out[i, row_offset + j] = r


@wp.kernel
def _jacobian_kernel(A: wp.array3d(dtype=wp.float32), row_offset: int, out: wp.array3d(dtype=wp.float32)):
    i, j, k = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    out[i, row_offset + j, k] = A[i, j, k]


class _LinearCost(ResidualCost):
    """Residual `A x - b`."""

    residual_weight = None
    var_key = _Key.X

    def __init__(self, batch: int, m: int, n: int, device: wp_device_type):
        self.A = wp.zeros((batch, m, n), dtype=float, device=device)  # the solve's own copies
        self.b = wp.zeros((batch, m), dtype=float, device=device)

    @property
    def residual_dim(self) -> int:
        return self.A.shape[1]

    def compute_weighted_residual(
        self, var_values: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        x = cast(VectorVar, var_values.get(self.var_key)).x
        if out_residual is None:
            out_residual = wp.empty(self.b.shape, dtype=float, device=self.A.device)
        inputs = [self.A, self.b, x, row_offset]
        wp.launch(_residual_kernel, self.b.shape, inputs=inputs, outputs=[out_residual], device=self.A.device)
        return out_residual

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        if out_jacobian is None:
            out_jacobian = wp.empty(self.A.shape, dtype=float, device=self.A.device)
        inputs = [self.A, row_offset]
        wp.launch(_jacobian_kernel, self.A.shape, inputs=inputs, outputs=[out_jacobian], device=self.A.device)
        return out_jacobian


def lstsq(A: wp.array, b: wp.array) -> wp.array:
    """Return an `x` minimizing `|A x - b|` per batch element: one undamped LM step from 0, `JᵀJ` in float64.

    Args:
        A: (B, m, n) float32 matrices.
        b: (B, m) float32 right-hand sides.

    Returns:
        (B, n) float32 solutions, on `A`'s device; a column dependent at float32's precision gets 0.

    Examples:
        >>> A = wp.array([[[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]]], dtype=wp.float32, device="cpu")
        >>> b = wp.array([[1.0, 4.0, 5.0]], dtype=wp.float32, device="cpu")
        >>> lstsq(A, b).numpy().round(4).tolist()
        [[1.0, 2.0]]
    """
    (batch, m, n), device = A.shape, A.device
    key = (batch, m, n, str(device))
    if key not in _SOLVERS:
        term = _LinearCost(batch, m, n, device)
        # no damping, the step always taken and float64 normal equations: Gauss-Newton, exact on a linear problem
        config = LMOptimizerConfig(
            max_iter=1, early_stopping_interval=0, lm_lambda=0.0, lambda_min=0.0, rho_min=-1e30,
            linear_solver="cholesky64", cuda_graph_mode="full",
        )  # fmt: skip
        x = wp.zeros((batch, n), dtype=float, device=device)
        # a recorded launch: a fraction of `wp.launch`'s cost, which for small problems is much of the solve's
        load = wp.launch(_load_kernel, A.shape, [A, b], [term.A, term.b, x], device=device, record_cmd=True)
        _SOLVERS[key] = (term, config.build([term], device), VarValues.from_var(VectorVar(x), _Key.X), load)
    term, solver, values, load = _SOLVERS[key]
    load.set_param_at_index(0, A)
    load.set_param_at_index(1, b)
    load.launch()
    solver.solve(values)
    return wp.clone(cast(VectorVar, values.get(_Key.X)).x)


def lstsq_numpy(a: np.ndarray, b: np.ndarray, device: str = "cpu") -> np.ndarray:
    """`np.linalg.lstsq(a, b)[0]` by `lstsq`: `a` is (m, n), `b` is (m,) or (m, k), and `x` is (n,) or (n, k).

    Examples:
        >>> a = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])  # a line through 3 points
        >>> lstsq_numpy(a, np.array([1.0, 2.0, 2.0])).round(4).tolist()
        [0.6667, 0.5]
    """
    a, b = np.asarray(a), np.asarray(b)
    rhs = b.reshape(len(b), -1).T  # (k, m): one problem per column
    A = np.ascontiguousarray(np.broadcast_to(a, (len(rhs), *a.shape)), dtype=np.float32)
    x = lstsq(wp.array(A, device=device), wp.array(np.ascontiguousarray(rhs, dtype=np.float32), device=device)).numpy()
    return (x.T if b.ndim == 2 else x[0]).astype(np.result_type(a, b, np.float32))


def lstsq_torch(A: "torch.Tensor", B: "torch.Tensor") -> "torch.Tensor":
    """`torch.linalg.lstsq(A, B).solution` by `lstsq`: `A` is (*, m, n), `B` is (*, m, k), and `x` is (*, n, k).

    Examples:
        >>> # xdoctest: +REQUIRES(module:torch)
        >>> import torch
        >>> A = torch.tensor([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]], dtype=torch.float64)
        >>> lstsq_torch(A, torch.tensor([[1.0], [2.0], [2.0]])).round(decimals=4).ravel().tolist()
        [0.6667, 0.5]
    """
    batch = (*np.broadcast_shapes(A.shape[:-2], B.shape[:-2]),)
    (m, n), k = A.shape[-2:], B.shape[-1]
    A_k = A.expand(*batch, m, n).unsqueeze(-3).expand(*batch, k, m, n).reshape(-1, m, n)
    B_k = B.expand(*batch, m, k).transpose(-1, -2).reshape(-1, m)
    x = lstsq(wp.from_torch(A_k.float().contiguous()), wp.from_torch(B_k.float().contiguous()))
    return wp.to_torch(x).reshape(*batch, k, n).transpose(-1, -2).to(A.dtype)
