"""A rigid object's trajectory fit by LM over the object terms: depth points place it, a hand sets its scale."""

from enum import Enum

import numpy as np
import pytest
import torch
import warp as wp
from scipy.spatial.transform import Rotation

from robokit.costs.cost import VarKey
from robokit.costs.sparse.object_costs import DepthPointCost, PriorCost, SurfaceContactCost
from robokit.costs.sparse.trajectory_smoothness_cost import TrajectorySmoothnessCost
from robokit.opt.lm_optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.var_values import VarValues, VectorVar
from robokit.robo import Robot


pytestmark = pytest.mark.torch
_OBJECT = '<robot name="object"><link name="object"/></robot>'  # a floating base alone


class Key(Enum):
    SCALE = 0
    SIZE = 1


def _fit(terms, start: np.ndarray, device: str, iterations: int = 10, rounds: int = 8):
    """LM over `terms` from poses `start` [N, 4, 4]: the fitted poses [N, 4, 4], log scale and log size."""
    n = len(start)
    robot = Robot.load(_OBJECT)
    q_xyzw = Rotation.from_matrix(start[:, :3, :3]).as_quat()
    base = np.concatenate([start[:, :3, 3], q_xyzw[:, [3, 0, 1, 2]]], 1)[None].astype(np.float32)
    state = robot.state(q=wp.zeros((1, n, 0), dtype=wp.float32, device=device),
                        T_world_base=wp.array(base, dtype=wp.types.vector(7, wp.float32), device=device))  # fmt: skip
    shared = {k: VectorVar(wp.zeros((1, 1), dtype=wp.float32, device=device)) for k in Key}
    values = VarValues({VarKey.ROBOT: state, **shared})
    config = LMOptimizerConfig(max_iter=iterations, early_stopping_interval=0, linear_solver="torch_cholesky")
    for _ in range(rounds):  # ICP rounds: each solve matches once
        values, _ = LMOptimizer(terms, config, device).solve(values)
    base = values.get(VarKey.ROBOT).T_world_base.numpy()[0]
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3], T[:, :3, 3] = Rotation.from_quat(base[:, [4, 5, 6, 3]]).as_matrix(), base[:, :3]
    return T, *(float(values.get(k).x.numpy()[0, 0]) for k in Key)


class TestObjectCosts:
    def _scene(self, device):
        rng = np.random.default_rng(0)
        samples = rng.uniform(-1, 1, (400, 3)) * [0.04, 0.03, 0.02]  # a box's interior and faces, 8 x 6 x 4 cm
        samples[:, 0] = np.where(rng.random(400) < 0.5, np.sign(samples[:, 0]) * 0.04, samples[:, 0])
        true = np.tile(np.eye(4), (5, 1, 1))
        true[:, :3, :3] = Rotation.from_rotvec(np.linspace(0, 0.3, 5)[:, None] * [0, 0, 1]).as_matrix()
        true[:, :3, 3] = [0.0, 0.0, 0.5] + np.linspace(0, 0.05, 5)[:, None] * [1, 0, 0]
        start = true.copy()
        start[:, :3, :3] = start[:, :3, :3] @ Rotation.from_rotvec([0.02, -0.01, 0.015]).as_matrix()
        start[:, :3, 3] += [0.003, -0.002, 0.004]
        points = np.einsum("nij,pj->npi", true[:, :3, :3], samples) + true[:, None, :3, 3]
        f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        return f32(samples), f32(points), true, start, f32

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_depth_points_place_the_object(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("no CUDA")
        samples, points, true, start, _ = self._scene(device)
        T, _, _ = _fit([DepthPointCost(points, samples, trim=100.0, least=10)], start, device)
        assert np.abs(T[:, :3, 3] - true[:, :3, 3]).max() < 1e-3
        assert np.abs(T[:, :3, :3] - true[:, :3, :3]).max() < 1e-2

    def test_a_touching_hand_sets_the_scale(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        samples, points, true, start, f32 = self._scene(device)
        half = np.array([0.04, 0.03, 0.02])
        planes = f32([[*n, -h] for i, h in enumerate(half) for n in (np.eye(3)[i], -np.eye(3)[i])])
        touch = np.array([[half[0], 0, 0], [-half[0], 0, 0], [0, half[1], 0]]) * 1.2  # on the box at 1.2 times its size
        hand = f32(1.2 * (np.einsum("nij,pj->npi", true[:, :3, :3], touch / 1.2) + true[:, None, :3, 3]))
        terms = [
            DepthPointCost(points, samples, trim=100.0, least=10, scale_key=Key.SCALE),
            SurfaceContactCost(hand, planes, [[0], [1], [2]], contact=3.0, touch=3, gate=0.2, scale_key=Key.SCALE),
            PriorCost(f32(true[:, :3, :3]), scale_weight=0.01, scale_key=Key.SCALE),
        ]
        _, s, _ = _fit(terms, start, device)
        assert abs(np.exp(s) - 1.2) < 0.02

    def test_depth_points_set_the_size(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        samples, points, true, start, f32 = self._scene(device)
        terms = [
            DepthPointCost(points, samples / 1.1, trim=100.0, least=10, size_key=Key.SIZE),
            PriorCost(f32(true[:, :3, :3]), size_weight=0.01, size_key=Key.SIZE),
        ]
        _, _, l = _fit(terms, start, device)
        assert abs(np.exp(l) - 1.1) < 0.01

    def test_second_order_smoothness_steadies_a_jittered_path(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        true = self._scene(device)[2]
        start = np.tile(true, (2, 1, 1))[:6].copy()
        start[:, :3, 3] = np.linspace(0, 0.05, 6)[:, None] * [1, 0, 0] + [0, 0, 0.5]
        start[1::2, :3, 3] += [0, 0.01, 0]  # every other frame 1 cm off the line
        jolt = lambda T: np.abs(np.diff(T[:, :3, 3], 2, axis=0)).max()
        steady = TrajectorySmoothnessCost(
            Robot.load(_OBJECT), 6, weight=0.0, order=2, base_weight=[10.0] * 3 + [0.0] * 3
        )
        T, _, _ = _fit([steady], start, device, iterations=20, rounds=1)
        assert jolt(T) < 0.1 * jolt(start)
