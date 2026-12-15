import numpy as np
import pytest
import warp as wp

from robokit.opt.lstsq import lstsq, lstsq_numpy, lstsq_torch


def _problems() -> list:
    rng = np.random.default_rng(0)
    a, w = rng.normal(size=(20, 3)), rng.normal(size=(60, 20))
    U, _, Vt = np.linalg.svd(rng.normal(size=(40, 6)), full_matrices=False)
    return [
        (rng.normal(size=(30, 5)), rng.normal(size=30)),  # tall
        (rng.normal(size=(7, 7)), rng.normal(size=(7, 6))),  # square, several right-hand sides
        (1e-4 * rng.normal(size=(30, 4)), rng.normal(size=30)),  # small scale
        (1e4 * rng.normal(size=(30, 4)), rng.normal(size=30)),  # large scale
        (np.c_[a, a[:, 0] + a[:, 1]], rng.normal(size=20)),  # rank-deficient
        (U @ np.diag(np.logspace(0, -2, 6)) @ Vt, rng.normal(size=40)),  # condition number 100
        (rng.normal(size=(30, 4)) * [1.0, 1e3, 1e-3, 1.0], rng.normal(size=30)),  # columns of mixed scale
        (rng.normal(size=(100, 33)), rng.normal(size=100)),  # wide: tiled
        (np.c_[w, w[:, 0] + w[:, 1]], rng.normal(size=60)),  # wide and rank-deficient: tiled, then pivoted
    ]


class TestLstsq:
    def _test_close(self, x: np.ndarray, a: np.ndarray, b: np.ndarray):
        expected, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        assert (x.shape, x.dtype) == (expected.shape, expected.dtype)
        np.testing.assert_allclose(a @ x, a @ expected, rtol=0, atol=1e-4 * np.abs(b).max())  # any minimizer's fit
        if rank == a.shape[1]:  # the only minimizer; rank-deficient `a` gets one, not always the shortest
            np.testing.assert_allclose(x, expected, rtol=0, atol=1e-4 * np.abs(expected).max())

    def test_numpy(self, device: str):
        for a, b in _problems():
            self._test_close(lstsq_numpy(a, b, device=device), a, b)

    def test_warp_batch(self, device: str):
        rng = np.random.default_rng(1)
        A, b = rng.normal(size=(3, 10, 4)).astype(np.float32), rng.normal(size=(3, 10)).astype(np.float32)
        x = lstsq(wp.array(A, device=device), wp.array(b, device=device)).numpy()
        for i in range(3):
            self._test_close(x[i], A[i], b[i])

    @pytest.mark.torch
    def test_torch_batch(self, device: str):
        torch = pytest.importorskip("torch")
        rng = np.random.default_rng(2)
        A = torch.tensor(rng.normal(size=(2, 1, 10, 4)), device=device)
        B = torch.tensor(rng.normal(size=(3, 10, 2)), device=device)
        x = lstsq_torch(A, B)
        expected = torch.linalg.lstsq(A.expand(2, 3, 10, 4).cpu(), B.expand(2, 3, 10, 2).cpu()).solution
        torch.testing.assert_close(x.cpu(), expected, rtol=0, atol=1e-3 * expected.abs().max().item())
