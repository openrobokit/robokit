"""Mask-term math that needs no rasterizer: offset screws, union normalization, step state and IoU ranking."""

from typing import Any, Optional

import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.lie.se3 import SE3Var, se3_from_matrix, se3_to_matrix
from robokit.opt.var_values import VarValues
from robokit.robo import Robot


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

hec = pytest.importorskip("robokit.helpers.hand_eye_calibration")
mask_term = pytest.importorskip("robokit.helpers.hand_eye_calibration.mask_alignment_cost")

RENDERED = ["base", "arm", "hand", "finger"]


def _setup(
    robot: Robot,
    task: Any,
    candidates: int = 2,
    masks: Optional[torch.Tensor] = None,
    T_mount_base: Optional[torch.Tensor] = None,
    blur: float = 0.0,
) -> VarValues:
    """Resolve `task` for two views at known q and return its variables, cameras ~1.5 m from the robot."""
    q = torch.tensor([[0.3, -0.4], [-0.2, 0.5]])
    masks = torch.zeros(2, 16, 16) if masks is None else masks
    poses, vertices, faces = hec.build_robot_render_data(robot, q, T_mount_base, RENDERED)
    C = mask_term.HandEyeContext
    context = {
        C.CAMERA_INTRINSIC: torch.tensor([[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]]),
        C.TARGET_MASKS: masks,
        C.TARGET_DEPTHS: None,
        C.TARGET_LINK_MASK: None,
        C.OBSERVATION_WEIGHTS: torch.tensor([1.0, 2.0]),
        C.LINK_POSES: poses,
        C.LINK_VERTICES: vertices,
        C.LINK_FACES: faces,
        C.HEIGHT: masks.shape[1],
        C.WIDTH: masks.shape[2],
        C.BLUR_SIGMA: blur,
        C.PATIENCE: 2,
        C.ROBOT: robot,
        C.Q: q,
        C.LINK_INDICES: np.array([robot.spec.link_names.index(n) for n in RENDERED]),
        C.T_MOUNT_BASE: T_mount_base,
    }
    T = np.eye(4, dtype=np.float32)
    c, s = np.cos([0.3, -0.2]), np.sin([0.3, -0.2])
    T[:3, :3] = np.array([[c[0], -s[0], 0], [s[0], c[0], 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, c[1], -s[1]], [0, s[1], c[1]]]
    )
    T[:3, 3] = [0.1, -0.05, 1.5]
    camera = SE3Var(se3_from_matrix(wp.from_numpy(np.tile(T, (candidates, 1, 1)), dtype=wp.mat44)))
    variables = VarValues({VarKey.ROBOT: camera, **task.initial_vars(candidates, "cpu")})
    task.resolve(variables, context)
    return variables


class TestMaskAlignmentOffsetCost:
    @pytest.fixture(autouse=True)
    def init_warp(self):
        wp.init()
        with wp.ScopedDevice("cpu"):  # Warp's default device must match the CPU tensors when a GPU is visible
            yield

    def _camera_vertices(self, task: Any, variables: VarValues) -> torch.Tensor:
        """Rendered vertices `[S, N, V, 3]` in camera coordinates."""
        T = wp.to_torch(se3_to_matrix(variables.get(VarKey.ROBOT).xyz_wxyz))
        return torch.einsum("sij,snvj->snvi", T[:, :3, :3], task._vertices(variables)) + T[:, None, None, :3, 3]

    @pytest.mark.parametrize(
        ("kwargs", "mounted"),
        [
            ({"offset_joints": [0, 1]}, False),
            ({"offset_link": "hand"}, True),
            ({"offset_joints": [1], "offset_link": "arm", "offset_link_dofs": (0, 1, 2)}, False),
            ({"offset_joints": [0, 1], "optimize_q": True}, True),
        ],
    )
    def test_screws_match_vertex_finite_differences(self, mesh_robot: Robot, kwargs: dict, mounted: bool):
        """Each offset column moves every vertex by `v + w x p` in camera coordinates, as the pixel Jacobian needs."""
        task = mask_term.MaskAlignmentOffsetCost(**kwargs, **({"robot": mesh_robot} if "optimize_q" in kwargs else {}))
        T_mount_base = None
        if mounted:
            T_mount_base = torch.eye(4).repeat(2, 1, 1)
            T_mount_base[:, :3, 3] = torch.tensor([[0.05, 0.0, -0.02], [0.0, -0.04, 0.03]])
        variables = _setup(mesh_robot, task, T_mount_base=T_mount_base)
        offset = variables.get(VarKey.QPOS_OFFSET) if "offset_joints" in kwargs else None
        if offset is not None and not task.optimize_q:
            wp.to_torch(offset.x).copy_(torch.tensor([[0.05, -0.03], [0.02, 0.01]])[:, : len(task.offset_joints)])
        screws = wp.to_torch(task._extra_screws(variables))
        D = task.num_extra_dofs
        assert screws.shape == (2, 2, D, len(RENDERED) + 1, 6)
        assert screws[:, :, :, 0].abs().max() == 0  # background pixels have no link
        points = self._camera_vertices(task, variables)
        links = torch.cat([torch.full((len(v),), i + 1) for i, v in enumerate(task.link_vertices)])
        eps, dofs = 1e-3, set(task.offset_link_dofs)
        for d in range(D):
            moved = []
            for step in (eps, -eps):
                velocity = np.zeros((2, variables.tangent_dim), dtype=np.float32)
                velocity[:, 6 + d] = step
                moved.append(
                    self._camera_vertices(task, variables.integrate(wp.from_numpy(velocity, dtype=wp.float32)))
                )
            numeric = (moved[0] - moved[1]) / (2 * eps)
            screw = screws[:, :, d][:, :, links]
            predicted = screw[..., :3] + torch.cross(screw[..., 3:], points, dim=-1)
            if task.offset_link is not None and d >= D - 6 and d - (D - 6) not in dofs:
                assert screw.abs().max() == 0  # a frozen mount dof gets no column
            else:
                assert numeric.abs().max() > 1e-2  # every free dof moves some rendered link
                torch.testing.assert_close(predicted, numeric, atol=5e-4, rtol=1e-2)


class TestMaskAlignmentState:
    @pytest.fixture(autouse=True)
    def init_warp(self):
        wp.init()
        with wp.ScopedDevice("cpu"):  # Warp's default device must match the CPU tensors when a GPU is visible
            yield

    def test_union_normalization_matches_loss_gradient(self, mesh_robot: Robot):
        """Weights and the union term give the gradient of `0.5 w area / union * SSE`, an empty target scale one."""
        target = torch.zeros(2, 8, 8)
        target[0, 2:6, 2:6] = 1.0
        task = mask_term.MaskAlignmentNormalEqCost()
        _setup(mesh_robot, task, candidates=1, masks=target)
        task.normalize_by_union = True
        task._alloc_buffers(1, "cpu")
        rendered = torch.zeros(2, 8, 8)
        rendered[0, 3:7, 2:6] = 0.9
        rendered[1, 1:3, 1:3] = 0.5
        task._blurred_curr.copy_(rendered)
        task._normalize_mask_loss(False)

        weights = torch.tensor([1.0, 2.0])
        leaf = rendered.clone().requires_grad_(True)
        area = target.sum((-2, -1))
        union = torch.where(leaf > target, leaf, target).sum((-2, -1))  # ties grow the union only one way
        scale = torch.where(area > 0, area / union, torch.ones(2))
        loss = (0.5 * weights * scale * (leaf - target).square().sum((-2, -1))).sum()
        (expected,) = torch.autograd.grad(loss, leaf)
        w, g = task._current_weights[:, None, None], task._union_gradient[:, None, None]
        gradient = w * ((rendered - target) - g * (rendered > target))
        torch.testing.assert_close(gradient, expected)
        torch.testing.assert_close(0.5 * (w * (rendered - target).square()).sum(), loss.detach())
        assert task._union_gradient[1] == 0
        assert task._current_weights[1] == 2.0
        task._blurred_prop.copy_(target)
        task._normalize_mask_loss(True)
        torch.testing.assert_close(task._proposed_weights, weights)  # a perfect proposal's union is the target

    @pytest.mark.parametrize("offsets", [False, True])
    def test_accepted_renders_and_patience(self, mesh_robot: Robot, offsets: bool):
        task = (
            mask_term.MaskAlignmentOffsetCost(offset_joints=[0, 1])
            if offsets
            else mask_term.MaskAlignmentNormalEqCost()
        )
        variables = _setup(mesh_robot, task, blur=0.0 if offsets else 1.0)
        assert task.residual_dim == 0
        with pytest.raises(NotImplementedError):
            task.compute_weighted_residual(variables)
        task._alloc_buffers(2, "cpu")
        task._current_var = variables.get(VarKey.ROBOT)
        wp.to_torch(task._current_var.xyz_wxyz)[1, 0] += 0.25
        buffers = [task._rendered_curr, task._positions_curr]
        proposals = [task._rendered_prop, task._positions_prop]
        # without blur the blurred buffers alias the renders; offset terms also keep pixel links
        extra = [(task._pixel_link, task._pixel_link_prop)] if offsets else [(task._blurred_curr, task._blurred_prop)]
        buffers += [current for current, _ in extra]
        proposals += [proposal for _, proposal in extra]
        for i, (current, proposal) in enumerate(zip(buffers, proposals)):
            current.fill_(i + 1)
            proposal.fill_(10 * (i + 1))
        assert not task.on_step(wp.array([1, 0], dtype=wp.int32), 0, wp.array([3.0, 1.0], dtype=wp.float32))
        for i, current in enumerate(buffers):
            assert (current[:2] == 10 * (i + 1)).all()
            assert (current[2:] == i + 1).all()
        assert task._curr_is_fresh
        np.testing.assert_array_equal(task._best_xyz_wxyz, task._current_var.xyz_wxyz.numpy()[1])
        # gains below float32 resolution do not reset patience
        assert not task.on_step(wp.zeros(2, dtype=wp.int32), 1, wp.array([3.0, 1.0 - 6e-8], dtype=wp.float32))
        assert task.on_step(wp.zeros(2, dtype=wp.int32), 2, wp.array([3.0, 1.0], dtype=wp.float32))
        assert task._best_cost == 1.0
        assert task._last_improvement == 0


class TestMaskCandidateScore:
    @pytest.fixture(autouse=True)
    def init_warp(self):
        wp.init()
        with wp.ScopedDevice("cpu"):  # Warp's default device must match the CPU tensors when a GPU is visible
            yield

    def test_soft_iou_ranks_candidates(self, mesh_robot: Robot):
        """The score is `0.5 sum(w area (1 - IoU))`, with false-positive mass for an empty target."""
        target = torch.zeros(2, 10, 10)
        target[0, 2:6, 2:6] = 1.0
        task = mask_term.MaskAlignmentNormalEqCost()
        variables = _setup(mesh_robot, task, candidates=3, masks=target)
        task._alloc_buffers(3, "cpu")
        rendered = torch.zeros(3, 2, 10, 10)
        rendered[0, 0] = target[0]
        rendered[1, 0, 2:6, 4:8] = 1.0  # half the square: IoU 8 / 24
        rendered[2, 0] = target[0]
        rendered[2, 1, :2, :5] = 0.5  # 10 false-positive pixels on the empty view
        task._rendered_curr.copy_(rendered.reshape(6, 10, 10))
        task._curr_is_fresh = True
        prior = ConfigurationCost(T_world_base_rest=np.array([0, 0, 0, 1, 0, 0, 0.0]), include_joints=False)
        prior.resolve(variables, {})
        prior_cost = 0.5 * wp.to_torch(prior.compute_weighted_residual(variables)).square().sum(-1)
        assert prior_cost.min() > 0.1
        score = hec.calibrator._MaskCandidateScore([task, prior])
        assert score.residual_dim == 1
        assert not score.parallel_safe
        out = wp.zeros((3, 3))
        score.compute_weighted_residual(variables, out_residual=out, row_offset=1)
        cost = 0.5 * wp.to_torch(out)[:, 1].square()
        iou_cost = torch.tensor([0.0, 0.5 * (1 - 8 / 24) * 16, 0.5 * 2 * 10 * 0.25])  # view weights are 1 and 2
        torch.testing.assert_close(cost, iou_cost + prior_cost)
        assert wp.to_torch(out)[:, [0, 2]].abs().max() == 0
