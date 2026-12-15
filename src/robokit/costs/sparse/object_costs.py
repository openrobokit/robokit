"""Costs fitting a rigid object's trajectory to a video: depth points, silhouettes, touching points and a prior."""

import contextlib
from enum import Enum
from typing import List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
import warp as wp

from robokit.costs.cost import VarKey
from robokit.opt.optimizer import EagerCost
from robokit.opt.var_values import VarValues
from robokit.xform.warp.torch_wrappers import matrix_to_axis_angle, quaternion_to_matrix


Rows = List[Tuple[torch.Tensor, torch.Tensor]]
Pose = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
_stream = lambda device: torch.cuda.stream(cast(torch.cuda.Stream, wp.stream_to_torch(device))) if wp.get_device(device).is_cuda else contextlib.nullcontext()  # fmt: skip


class ObjectCost(EagerCost):
    """A link-only robot's base pose per frame (the camera as the world): residuals and Jacobians streamed into LM.

    Attributes:
        scale_key: The log-scale `VectorVar` s, the object scaled by e^s about the camera; only metric points see it.
        size_key: The log-size `VectorVar` l, the mesh scaled by e^l about its own origin; every term sees it.
    """

    residual_weight, var_key = None, VarKey.ROBOT

    def __init__(self, scale_key: Optional[Enum] = None, size_key: Optional[Enum] = None):
        self.scale_key, self.size_key = scale_key, size_key

    @property
    def residual_dim(self) -> int:
        return 0  # streamed: no residual buffer

    def compute_weighted_residual(self, *args, **kwargs) -> wp.array:
        raise NotImplementedError("object terms stream their normal equations")

    def poses(self, var_values: VarValues) -> Pose:
        """Rotations [N, 3, 3], translations [N, 3], the log scale `s` and the log size `l` (0 without their keys)."""
        base = wp.to_torch(var_values.get(VarKey.ROBOT).T_world_base).reshape(-1, 7)  # pyright: ignore[reportAttributeAccessIssue]
        s, l = (wp.to_torch(var_values.get(k).x)[0, 0] if k else base.new_zeros(()) for k in (self.scale_key, self.size_key))  # pyright: ignore[reportAttributeAccessIssue]  # fmt: skip
        return quaternion_to_matrix(base[:, 3:] / base[:, 3:].norm(dim=-1, keepdim=True)), base[:, :3], s, l

    def rows(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor) -> Rows:
        """The term's (residuals [N, K], Jacobians [N, K, 8]: twist, log scale, log size) at the poses."""
        raise NotImplementedError

    def match(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor):
        """Refresh correspondences at the current poses, once per solve."""

    def prepare(self, var_values: VarValues, proposed: bool, iter_idx: int):
        if not proposed and iter_idx == 0:
            with _stream(var_values.device):
                self.match(*self.poses(var_values))

    def accumulate_normal_equations(
        self, var_values: VarValues, *, costs: wp.array, JtJ: Optional[wp.array] = None, Jtr: Optional[wp.array] = None
    ):
        """Add the cost and, given `JtJ`, each frame's twist block and its columns of the shared scale and size."""
        with _stream(costs.device):
            out = self.rows(*self.poses(var_values))
            wp.to_torch(costs).add_(sum(0.5 * r.square().sum() for r, _ in out))
            if JtJ is None or Jtr is None:
                return
            H, g = wp.to_torch(JtJ)[0], wp.to_torch(Jtr)[0, :, 0]
            n = out[0][0].shape[0]
            first = var_values.tangent_offset(VarKey.ROBOT)
            cols = first + 6 * torch.arange(n, device=H.device)[:, None] + torch.arange(6, device=H.device)  # [N, 6]
            shared = [(6 + i, var_values.tangent_offset(k)) for i, k in enumerate((self.scale_key, self.size_key)) if k]
            for r, J in out:
                Hf, gf = torch.einsum("nri,nrj->nij", J, J), torch.einsum("nri,nr->ni", J, r)
                H[cols[:, :, None], cols[:, None, :]] += Hf[:, :6, :6]
                g[cols] += gf[:, :6]
                for i, c in shared:
                    H[cols, c] += Hf[:, :6, i]
                    H[c, cols] += Hf[:, i, :6]
                    g[c] += gf[:, i].sum()
                    for j, e in shared:
                        H[c, e] += Hf[:, i, j].sum()


def _hat(v: torch.Tensor) -> torch.Tensor:
    """Skew matrices [..., 3, 3] of vectors [..., 3]."""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape, 3)


class DepthPointCost(ObjectCost):
    """Each frame's depth points on the posed mesh: point to nearest-sample ICP, the nearest `trim` % of pairs kept.

    Example:
        >>> term = DepthPointCost(torch.zeros(2, 60, 3), torch.ones(10, 3))
        >>> pose = torch.eye(3).expand(2, 3, 3), torch.zeros(2, 3), torch.zeros(()), torch.zeros(())
        >>> term.match(*pose)
        >>> r, J = term.rows(*pose)[0]
        >>> tuple(r.shape), tuple(J.shape), round(float(r.square().sum()), 3)
        ((2, 180), (2, 180, 8), 6.0)
    """

    def __init__(self, points: torch.Tensor, samples: torch.Tensor, weight: float = 1.0, trim: float = 80.0,
                 least: int = 50, scale_key: Optional[Enum] = None, size_key: Optional[Enum] = None):  # fmt: skip
        """`points` [N, P, 3] in the camera, NaN rows missing; `samples` [S, 3] on the mesh; a frame needs `least`."""
        super().__init__(scale_key, size_key)
        self.has = torch.isfinite(points).all(-1)
        self.points, self.samples, self.weight = points.nan_to_num(), samples, weight
        self.trim, self.least, self.pairs, self.keep = trim, least, None, None

    def match(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor):
        q, mesh = torch.einsum("nji,npj->npi", R, self.points - t[:, None]), l.exp() * self.samples  # object frame
        self.pairs = torch.stack([torch.cdist(x, mesh).argmin(-1) for x in q])
        gap = (q - mesh[self.pairs]).norm(dim=-1)
        gap = gap.masked_fill(~self.has, float("inf"))
        count = self.has.sum(1, keepdim=True)
        cut = torch.sort(gap, 1).values.gather(1, (count * self.trim / 100).long().sub(1).clamp(min=0))
        keep = (gap <= cut) & self.has & (count >= self.least)
        self.keep = keep / keep.sum(1, keepdim=True).clamp(min=1).sqrt()

    def rows(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor) -> Rows:
        assert self.pairs is not None, "match first"
        assert self.keep is not None
        w, m = self.weight * self.keep[..., None], l.exp() * self.samples[self.pairs]
        r = w * ((Rm := torch.einsum("nij,npj->npi", R, m)) + t[:, None] - self.points)
        J = torch.zeros(*r.shape, 8, device=r.device)
        J[..., :3], J[..., 3:6], J[..., 7] = w[..., None] * R[:, None], -w[..., None] * R[:, None] @ _hat(m), w * Rm
        return [(r.reshape(len(r), -1), J.reshape(len(r), -1, 8))]


class SilhouetteCost(ObjectCost):
    """Mesh samples projected onto each frame's mask: samples off the allowed pixels, and object pixels left uncovered.

    Example:
        >>> far = torch.ones(1, 32, 32)
        >>> far[0, 8:24, 8:24] = 0  # allowed pixels
        >>> K = torch.tensor([[32.0, 0, 16], [0, 32, 16], [0, 0, 1]])
        >>> term = SilhouetteCost(torch.zeros(1, 3), far, torch.full((1, 4, 2), 16.0), K)
        >>> pose = torch.eye(3)[None], torch.tensor([[0.0, 0.0, 1.0]]), torch.zeros(()), torch.zeros(())
        >>> term.match(*pose)
        >>> [round(float(r.abs().sum()), 3) for r, _ in term.rows(*pose)]
        [0.0, 0.0]
    """

    def __init__(self, samples: torch.Tensor, distance: torch.Tensor, pixels: torch.Tensor, K: torch.Tensor,
                 weight: float = 30.0, cover: float = 30.0, tol: float = 2.0, lateral: bool = True, least: int = 50,
                 scale_key: Optional[Enum] = None, size_key: Optional[Enum] = None):  # fmt: skip
        """Distances in px to each frame's allowed pixels `distance` [N, H, W], its object pixels `pixels` [N, P, 2].

        Args:
            samples: Mesh samples [S, 3].
            distance: Per frame, each pixel's distance in px to the nearest allowed pixel (object or occluder).
            pixels: Per frame, object pixel centres (u, v), NaN rows padding.
            K: The camera's intrinsic [3, 3].
            weight: Weight of samples off the allowed pixels (metres per px at their depth).
            cover: Weight of object pixels farther than `tol` px from every projected sample.
            tol: Pixels within this of a sample count as covered.
            lateral: Move the translation across its ray only, leaving the depth to the other terms.
            least: Frames with fewer object pixels are left out.
            scale_key: The log-scale variable's key.
            size_key: The log-size variable's key.
        """
        super().__init__(scale_key, size_key)
        self.samples, self.K, self.weight, self.cover, self.tol, self.lateral = samples, K, weight, cover, tol, lateral
        self.has = torch.isfinite(pixels).all(-1)
        self.pixels, self.on = pixels.nan_to_num(), (self.has.sum(1) >= least).float()
        self.maps = torch.stack([distance, *torch.gradient(distance, dim=(2, 1))], 1)  # [N, 3, H, W]: px, d/du, d/dv
        self.size = torch.tensor(distance.shape[:0:-1], device=distance.device, dtype=distance.dtype) - 1
        self.near, self.uncovered = None, None

    def project(self, R: torch.Tensor, t: torch.Tensor, m: torch.Tensor):
        """Pixels [N, S, 2] of mesh points `m` [N, S, 3], their Jacobians [N, S, 2, 8], and metres per px."""
        p = (Rm := torch.einsum("nij,nsj->nsi", R, m)) + t[:, None]
        z = p[..., 2].clamp(min=1e-3)
        f, c = self.K.diagonal()[:2], self.K[:2, 2]
        uv = p[..., :2] / z[..., None] * f + c
        Jp = torch.zeros(*p.shape[:2], 3, 8, device=p.device)
        Jp[..., :3], Jp[..., 3:6], Jp[..., 7] = R[:, None], -R[:, None] @ _hat(m), Rm
        if self.lateral:
            ray = t / t.norm(dim=-1, keepdim=True)
            Jp[..., :3] = ((torch.eye(3, device=p.device) - ray[:, :, None] * ray[:, None]) @ R)[:, None]
        Juv = torch.zeros(*p.shape[:2], 2, 3, device=p.device)
        Juv[..., 0, 0], Juv[..., 1, 1], Juv[..., 2] = f[0] / z, f[1] / z, -(uv - c) / z[..., None]
        return uv, Juv @ Jp, z / f[0]

    def match(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor):
        uv = self.project(R, t, l.exp() * self.samples.expand(len(R), -1, -1))[0]
        gap, self.near = map(torch.stack, zip(*[torch.cdist(p, q).min(-1) for p, q in zip(self.pixels, uv)]))
        count = self.has.sum(1, keepdim=True).clamp(min=1)
        self.uncovered = self.has * (gap > self.tol) * self.on[:, None] / count.sqrt()

    def rows(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor) -> Rows:
        assert self.near is not None, "match first"
        assert self.uncovered is not None
        uv, J, metres = self.project(R, t, l.exp() * self.samples.expand(len(R), -1, -1))
        grid = ((uv - 0.5) / self.size * 2 - 1)[:, None]
        got = torch.nn.functional.grid_sample(self.maps, grid, align_corners=True)
        gap, slope = got[:, 0, 0], got[:, 1:, 0].transpose(1, 2)  # [N, S], [N, S, 2]
        live = self.weight * self.on[:, None] * metres * (gap > 0) / len(self.samples) ** 0.5
        out = [(live * gap, live[..., None] * torch.einsum("nsk,nskj->nsj", slope, J))]
        uv, J, metres = self.project(R, t, l.exp() * self.samples[self.near])
        gap = (diff := uv - self.pixels).norm(dim=-1)
        live = self.cover * self.uncovered * metres * (gap > self.tol)
        slope = diff / gap.clamp(min=1e-6)[..., None]
        return [*out, (live * (gap - self.tol), live[..., None] * torch.einsum("nsk,nskj->nsj", slope, J))]


class SurfaceContactCost(ObjectCost):
    """Metric points (a hand) kept out of the object's hull; on touching frames, its `touch` nearest groups on it.

    Example:
        >>> planes = torch.tensor(
        ...     [[1.0, 0, 0, -1], [-1, 0, 0, -1], [0, 1, 0, -1], [0, -1, 0, -1], [0, 0, 1, -1], [0, 0, -1, -1]]
        ... )
        >>> term = SurfaceContactCost(torch.tensor([[[0.5, 0, 0], [1.02, 0, 0]]]), planes, [[0], [1]], touch=1)
        >>> pose = torch.eye(3)[None], torch.zeros(1, 3), torch.zeros(()), torch.zeros(())
        >>> term.match(*pose)
        >>> [round(float(r.abs().sum()), 4) for r, _ in term.rows(*pose)]
        [0.015, 0.0]
    """

    def __init__(self, points: torch.Tensor, planes: torch.Tensor, groups: Sequence[Sequence[int]],
                 penetration: float = 0.03, contact: float = 1.0, touch: int = 6, gate: float = 0.05,
                 touching: Optional[torch.Tensor] = None, scale_key: Optional[Enum] = None,
                 size_key: Optional[Enum] = None):  # fmt: skip
        """`points` [N, V, 3] in the camera (a NaN frame has none), the hull's `planes` [F, 4] (n.x + d <= 0 inside).

        Args:
            points: Metric points per frame, such as a hand's vertices.
            planes: The object's convex hull in its own frame, outward unit normals and offsets.
            groups: Index lists of the points that touch together, such as a hand's finger pads.
            penetration: Weight of points inside the hull.
            contact: Weight of the `touch` nearest groups' distance to the hull, on touching frames.
            touch: Groups pulled onto the hull.
            gate: Frames whose nearest group lies within this of the hull at the first match touch it.
            touching: The touching frames [N] (bool), when known (such as from masks), in place of `gate`.
            scale_key: The log-scale variable's key.
            size_key: The log-size variable's key.
        """
        super().__init__(scale_key, size_key)
        self.has = torch.isfinite(points).all(-1).all(-1)
        self.points, self.planes, self.touch, self.gate = points.nan_to_num(), planes, touch, gate
        self.groups = [torch.as_tensor(np.asarray(g), device=points.device) for g in groups]
        self.penetration, self.contact = penetration, contact
        self.touching = None if touching is None else touching & self.has

    def signed(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor):
        """Each point's signed distance [N, V] to the hull at scale e^s, size e^l; its plane; object-frame points."""
        a = s.exp()
        q = torch.einsum("nji,nkj->nki", R, self.points / a - t[:, None])
        best = [(c @ self.planes[:, :3].T + l.exp() * self.planes[:, 3]).max(-1) for c in q.split(8)]
        return a * torch.cat([b.values for b in best]), torch.cat([b.indices for b in best]), q

    def match(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor):
        if self.touching is None:  # the touching frames, from the start
            value = self.signed(R, t, s, l)[0]
            nearest = torch.stack([value[:, g].min(1).values for g in self.groups], 1).clamp(min=0).min(1).values
            self.touching = self.has & (nearest < self.gate)

    def rows(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor) -> Rows:
        assert self.touching is not None, "match first"
        a, b, (value, plane, q) = s.exp(), l.exp(), self.signed(R, t, s, l)
        normal, offset = self.planes[plane, :3], b * self.planes[plane, 3]
        tq = torch.einsum("nji,nj->ni", R, t)[:, None]  # R^T t
        Jsd = torch.cat([-a * normal, torch.cross(normal, a * q, dim=-1), (-a * ((normal * tq).sum(-1) - offset))[..., None],
                         (a * offset)[..., None]], -1)  # fmt: skip
        live = self.touching.float()[:, None]
        inside = (value < 0).float() * self.has.float()[:, None]
        out = [(self.penetration * inside * value, self.penetration * inside[..., None] * Jsd)]
        gap = torch.stack([value[:, g].min(1).values for g in self.groups], 1)  # each group's nearest [N, G]
        which = torch.stack([g[value[:, g].argmin(1)] for g in self.groups], 1)
        chosen = torch.zeros_like(gap).scatter(1, gap.clamp(min=0).argsort(1)[:, : self.touch], 1.0)
        on = chosen * (gap > 0).float() * live
        Jz = Jsd.gather(1, which[..., None].expand(-1, -1, 8))
        return [*out, (self.contact * on * gap, self.contact * on[..., None] * Jz)]


class PriorCost(ObjectCost):
    """Rotations held near `rotations` [N, 3, 3]; the log scale near `scale` and under `cap`; the log size near 0.

    Example:
        >>> term = PriorCost(torch.eye(3).expand(2, 3, 3), rotation=2.0)
        >>> r, J = term.rows(torch.eye(3).expand(2, 3, 3), torch.zeros(2, 3), torch.zeros(()), torch.zeros(()))[0]
        >>> tuple(r.shape), float(r.abs().sum())
        ((2, 3), 0.0)
    """

    def __init__(self, rotations: torch.Tensor, rotation: float = 0.0, scale_weight: float = 0.0, scale: float = 0.0,
                 cap: Optional[float] = None, size_weight: float = 0.0, scale_key: Optional[Enum] = None,
                 size_key: Optional[Enum] = None):  # fmt: skip
        """`rotation` weighs radians off `rotations`; `scale_weight` the log scale off `scale` (past `cap`: 1e3)."""
        super().__init__(scale_key, size_key)
        self.rotations, self.rotation, self.scale_weight = rotations, rotation, scale_weight
        self.scale, self.cap, self.size_weight = scale, cap, size_weight

    def rows(self, R: torch.Tensor, t: torch.Tensor, s: torch.Tensor, l: torch.Tensor) -> Rows:
        n, device = len(R), R.device
        J = torch.zeros(n, 3, 8, device=device)
        J[:, :, 3:6] = self.rotation * torch.eye(3, device=device)  # log(R0^T R)'s Jacobian taken as the identity
        out = [(self.rotation * matrix_to_axis_angle(self.rotations.transpose(1, 2) @ R), J)]
        first = torch.zeros(n, 3, device=device)
        first[0] = 1.0  # the shared variables' rows sit on the first frame
        over = 1e3 * float(self.cap is not None) * (s - (self.cap or 0.0) > 0).float()
        weights = torch.stack([s.new_tensor(self.scale_weight), over, s.new_tensor(self.size_weight)])
        r = first * weights * torch.stack([s - self.scale, s - (self.cap or 0.0), l])
        Js = torch.zeros(n, 3, 8, device=device)
        Js[:, :2, 6], Js[:, 2, 7] = (first * weights)[:, :2], (first * weights)[:, 2]
        return [*out, (r, Js)]
