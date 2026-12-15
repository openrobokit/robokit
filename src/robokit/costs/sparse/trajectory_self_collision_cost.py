# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportGeneralTypeIssues=false, reportCallIssue=false, reportReturnType=false
# pyright: reportOperatorIssue=false, reportAssignmentType=false
# pyright: reportUndefinedVariable=false
"""Sparse sphere self-collision over a trajectory."""

import zlib
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, Tuple, cast

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.self_collision_cost import compute_active_collision_pairs
from robokit.costs.robot_cost import RobotCost
from robokit.geom.sdf_kernels import sphere_distance_func
from robokit.lie.se3_kernels import se3_apply_func
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import Context, GradientCost, SparseCost, SparsityPattern, sparse_cost_and_gradient
from robokit.opt.var_values import VarValues
from robokit.robo.fused import joint_pose, link_points, link_points_done
from robokit.robo.robot_kernels import point_jacobian_column_func
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import block_argmax, block_shuffle, wp_device_type, wp_vec7


# --- term -------------------------------------------------------------------
class TrajectorySelfCollisionCost(RobotCost, SparseCost, GradientCost, FusedCost):
    """Penalize self-collisions between robot collision spheres at all frames."""

    compute_weighted_cost_and_gradient = sparse_cost_and_gradient
    precompute_collision_geometry = "sphere"  # pairs read world sphere centers, computed once

    def __init__(
        self,
        robot: Optional["Robot"] = None,
        num_frames: Optional[int] = None,
        weight: float = 10.0,
        margin: float = 0.02,
        penalty: Literal["squared", "max_linear"] = "squared",
        name: str = "",
    ):
        self.name = name
        self.robot = robot
        if num_frames is not None:
            self.num_frames = num_frames
        self.weight = float(weight)
        self.margin = margin
        # max_linear: per frame, only the deepest pair, with cost weight * penetration
        self.penalty = penalty
        self._argmax: Optional[wp.array] = None
        self._radii_wp: Optional[wp.array] = None
        if robot is None:  # an unbuilt stub: the trajectory optimizer builds the real term
            return
        if not robot.spec.has_collision_spheres:
            raise RuntimeError("Robot has no collision spheres. Load with load_collision_spheres=True.")
        self._sphere_revision = -1
        self._refresh_radii()  # (`_radii_np`)

        self._active_pairs_np = compute_active_collision_pairs(robot.spec)
        ignored = {(int(a), int(b)) for a, b in robot.spec.self_collision_ignored_pairs}
        if ignored and len(self._active_pairs_np) > 0:
            ignored_both = ignored | {(j, i) for i, j in ignored}
            geom_link = robot.spec.collision_spheres_link_indices
            keep = [(int(geom_link[i]), int(geom_link[j])) not in ignored_both for i, j in self._active_pairs_np]
            self._active_pairs_np = self._active_pairs_np[np.asarray(keep, dtype=bool)]
        # grouped by link pair, so a frame skips pairs of links far apart (few pairs keep their order: faster unculled)
        link = robot.spec.collision_spheres_link_indices
        pair_links = np.sort(link[self._active_pairs_np], axis=1).reshape(-1, 2)
        order = np.arange(len(pair_links))
        if len(pair_links) > _CULL_PAIRS:
            order = np.lexsort((pair_links[:, 1], pair_links[:, 0]))
        self._active_pairs_np, pair_links = self._active_pairs_np[order].reshape(-1, 2), pair_links[order]
        starts = np.flatnonzero(np.r_[True, (pair_links[1:] != pair_links[:-1]).any(1)]) if len(order) else []
        ends = np.r_[starts[1:], len(order)].astype(int)
        # chunks of at most _GROUP_PAIRS pairs, so the scan's lanes share the work evenly
        starts = np.concatenate([np.arange(a, z, _GROUP_PAIRS) for a, z in zip(starts, ends)] or [np.zeros(0, int)])
        self._group_start_np = np.r_[starts, len(order)].astype(np.int32)
        self._group_links_np = pair_links[starts].reshape(-1, 2).astype(np.int32)
        # each link's spheres (CSR, the first its anchor: the sphere whose bound is tightest, so fewer pairs look near)
        self._link_spheres_np = np.argsort(link, kind="stable").astype(np.int32)
        self._link_start_np = np.searchsorted(link[self._link_spheres_np], np.arange(link.max() + 2)).astype(np.int32)
        centers = robot.spec.local_collision_sphere_centers
        for a, z in zip(self._link_start_np[:-1], self._link_start_np[1:]):
            spheres = self._link_spheres_np[a:z].copy()
            reach = (
                np.linalg.norm(centers[spheres][:, None] - centers[spheres][None], axis=-1) + self._radii_np[spheres]
            )
            self._link_spheres_np[a:z] = np.roll(spheres, -int(np.argmin(reach.max(1)))) if z > a else spheres
        self.num_pairs = len(self._active_pairs_np)
        self._slots = 1 if penalty == "max_linear" else max(1, self.num_pairs)  # residuals per frame

        self.device: Optional[wp_device_type] = None
        self._active_pairs_wp: Optional[wp.array] = None
        self.sphere_mask: Optional[wp.array] = None  # (frames, spheres): 0 drops a sphere's pairs at a frame
        self.pair_mask: Optional[wp.array] = None  # (pairs,): 0 drops a pair

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Build from the robot and horizon of the trajectory `var_values` holds."""
        super().resolve(var_values, context)
        state = cast(RobotState, var_values.get(self.var_key))
        TrajectorySelfCollisionCost.__init__(
            self,
            state.robot,
            state.q.shape[1],
            weight=self.weight,
            margin=self.margin,
            penalty=self.penalty,
            name=self.name,
        )

    def init_buffers(self, device: wp_device_type):
        self.device = device
        self._radii_wp = wp.from_numpy(self._radii_np, dtype=wp.float32, device=device)
        self._no_argmax = wp.full((1, 1), -1, dtype=wp.int32, device=device)
        if self.sphere_mask is None:
            self.sphere_mask = wp.ones((self.num_frames, len(self._radii_np)), dtype=wp.int32, device=device)
        if self.pair_mask is None:
            self.pair_mask = wp.ones(max(1, self.num_pairs), dtype=wp.int32, device=device)
        if self.num_pairs > 0:
            self._active_pairs_wp = wp.from_numpy(self._active_pairs_np, dtype=wp.int32, device=device)
        else:
            self._active_pairs_wp = wp.zeros((1, 2), dtype=wp.int32, device=device)
        self._group_start_wp = wp.from_numpy(self._group_start_np, dtype=wp.int32, device=device)
        self._group_links_wp = wp.from_numpy(self._group_links_np.reshape(-1, 2), dtype=wp.int32, device=device)
        anchors = self._link_spheres_np[self._link_start_np[self._group_links_np.reshape(-1, 2)]]
        self._group_anchors_wp = wp.from_numpy(anchors.astype(np.int32), dtype=wp.int32, device=device)
        self._link_radius_wp = wp.from_numpy(self._link_radius(), dtype=wp.float32, device=device)

    def _refresh_radii(self):
        """Its radii taken anew once the spec's spheres moved: the spec's, inflated per link, and its links' bounds."""
        spec = self.robot.spec
        if self._sphere_revision == spec.sphere_revision:
            return
        self._sphere_revision = spec.sphere_revision
        buffers = spec.self_collision_link_buffers  # the robot asset's sphere inflation, for this check only
        self._radii_np = np.asarray(
            [
                radius + buffers.get(self.robot.link_names[link], 0.0)
                for radius, link in zip(spec.collision_sphere_radii, spec.collision_spheres_link_indices)
            ],
            dtype=np.float32,
        )
        if self._radii_wp is not None:
            self._radii_wp.assign(self._radii_np)
            self._link_radius_wp.assign(self._link_radius())

    def _link_radius(self) -> np.ndarray:
        """Each link's bounding sphere about its first sphere."""
        radius = np.full(len(self._link_start_np) - 1, -1.0e30, np.float32)
        centers = self.robot.spec.local_collision_sphere_centers
        for link, (a, z) in enumerate(zip(self._link_start_np[:-1], self._link_start_np[1:])):
            spheres = self._link_spheres_np[a:z]
            if len(spheres):
                reach = np.linalg.norm(centers[spheres] - centers[spheres[0]], axis=1) + self._radii_np[spheres]
                radius[link] = reach.max()
        return radius

    @property
    def residual_dim(self) -> int:
        return self.num_frames * self._slots

    def get_item_count(self, state: Any, width: int) -> int:
        """Its items: a frame's rounds of `width` pairs."""
        return -(-self.num_pairs // width)

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """A frame's posed spheres (its pairs' rows taken at once)."""
        spheres = len(state.spec.collision_spheres_link_indices)
        if self.penalty == "max_linear":
            return layout.shared_memory(spheres, 0)
        return layout.item_rows_memory(self.num_pairs, staged=spheres, per_block=True)

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Each sphere's joint, center on it and link, the pairs and masks; a frame a block."""
        if layout.blocks != self.num_frames or self.num_pairs == 0:
            return None
        if layout.accumulate == "gauss_newton" and state.has_floating_base:
            return None
        if self.device is None:
            self.init_buffers(state.device)
        self._refresh_radii()
        spec = state.spec
        links = np.asarray(spec.collision_spheres_link_indices)
        offset = spec.link_parent_actuated_joint_transforms_matrix[links]
        centers = np.einsum("nij,nj->ni", offset[:, :3, :3], np.asarray(spec.local_collision_sphere_centers))
        args = _FusedSelfArgs()
        args.sph_thread = wp.array(spec.link_parent_actuated_joint_indices[links], dtype=wp.int32, device=state.device)
        args.sph = wp.array(
            np.c_[centers + offset[:, :3, 3], self._radii_np].astype(np.float32), dtype=wp.vec4, device=state.device
        )
        args.sph_link = wp.array(links.astype(np.int32), dtype=wp.int32, device=state.device)
        args.pairs, args.pair_mask, args.sphere_mask = self._active_pairs_wp, self.pair_mask, self.sphere_mask
        args.frame_mask, args.use_mask = self._get_frame_mask(), int(self.use_mask)
        args.weight, args.margin = self.weight, float(self.margin)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """Its spheres, its pairs, and whether a frame's deepest pair alone counts."""
        return (len(state.spec.collision_spheres_link_indices), self.num_pairs, self.penalty == "max_linear")

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """A frame's posed spheres staged, its pairs scanned: a row each penetrating pair, or its deepest's alone."""
        NS, NP, MAX_LINEAR = static
        F, P = layout.blocks, layout.Points

        def setup(p: _FusedSelfArgs, k: Any) -> int:
            """1 where the frame's rows count: a frame of the chain, not a halo's, not masked."""
            live = k.block < F and k.own != 0
            if p.use_mask != 0:
                m = k.problem // F // wp.max(1, k.num_problems // F // p.frame_mask.shape[0])  # the batch's instance
                live = live and p.frame_mask[m, wp.min(k.block, F - 1)] != wp.uint8(0)
            return wp.where(live, 1, 0)

        def value(p: _FusedSelfArgs, k: Any, live: int, i: int) -> wp.vec4:
            """Sphere i's world center and radius."""
            T = joint_pose(k, p.sph_thread[i])
            c = p.sph[i]
            pw = se3_apply_func(T, wp.vec3(c[0], c[1], c[2]))
            return wp.vec4(pw[0], pw[1], pw[2], c[3])

        def depth(p: _FusedSelfArgs, k: Any, live: int, q: int, ci: wp.vec4, cj: wp.vec4) -> float:
            """Pair q's penetration past the margin (-1e30 where it doesn't count)."""
            pen = p.margin - (wp.length(wp.vec3(ci[0] - cj[0], ci[1] - cj[1], ci[2] - cj[2])) - ci[3] - cj[3])
            f = wp.min(k.block, F - 1)
            on = live != 0 and p.sphere_mask[f, p.pairs[q, 0]] * p.sphere_mask[f, p.pairs[q, 1]] * p.pair_mask[q] != 0
            return wp.where(on, pen, -1.0e30)

        def slope(p: _FusedSelfArgs, ci: wp.vec4, cj: wp.vec4) -> wp.vec4:
            """A pair's row w pen (max_linear: sqrt(2 w pen)) last, first its slope along the centers' difference."""
            d = wp.vec3(ci[0] - cj[0], ci[1] - cj[1], ci[2] - cj[2])
            dist = wp.length(d)
            pen = wp.max(p.margin - (dist - ci[3] - cj[3]), 0.0)
            r = p.weight * pen
            dr = -p.weight  # d r / d dist
            if wp.static(MAX_LINEAR):
                r = wp.sqrt(2.0 * p.weight * pen)
                dr = wp.where(pen > 0.0, -p.weight / wp.max(r, 1.0e-12), 0.0)
            g = d * (dr / wp.max(dist, 1.0e-12))
            return wp.vec4(g[0], g[1], g[2], r)

        def pair_row(p: _FusedSelfArgs, k: Any, q: int, ci: wp.vec4, cj: wp.vec4, rg: wp.vec4):
            """Pair q's row `rg`'s last and its derivative: its slope `rg` along the centers' difference's."""
            sa, sb = p.pairs[q, 0], p.pairs[q, 1]
            dc = link_points(k, P(), p.sph_link[sa], 1.0, wp.vec3(ci[0], ci[1], ci[2]))
            dc = link_points(k, dc, p.sph_link[sb], -1.0, wp.vec3(cj[0], cj[1], cj[2]))
            return rg[3], link_points_done(k, dc, wp.vec3(rg[0], rg[1], rg[2]))

        tag = zlib.crc32(repr((static, layout.key)).encode())  # (a build each)
        for f in (depth, slope, pair_row):
            f.__name__ = f.__qualname__ = f"_self_{f.__name__}_{tag:x}"
        depth, slope, pair_row = wp.func(depth), wp.func(slope), wp.func(pair_row)

        if MAX_LINEAR:

            def key(p: _FusedSelfArgs, k: Any, live: int, q: int, v: Any):
                """Pair q's key: its penetration negated, where it penetrates (1e9: none)."""
                pen = depth(p, k, live, q, v[p.pairs[q, 0]], v[p.pairs[q, 1]])
                return wp.where(pen > 0.0, -pen, 1.0e9), q

            def deepest(p: _FusedSelfArgs, k: Any, live: int, q: int, v: Any):
                ci, cj = v[p.pairs[q, 0]], v[p.pairs[q, 1]]
                r, dr = pair_row(p, k, q, ci, cj, slope(p, ci, cj))
                return r, dr, 0  # (its frame's one row)

            # the frame's deepest pair (the first of equals): a row
            return layout.least_rows(setup, key, deepest, NP, 1, _FusedSelfArgs, static, (value, NS))

        def scan(p: _FusedSelfArgs, k: Any, live: int, q: int, v: Any):
            """Pair q kept where it penetrates; its row and slope, its first sphere."""
            ci, cj = v[p.pairs[q, 0]], v[p.pairs[q, 1]]
            return depth(p, k, live, q, ci, cj) > 0.0, slope(p, ci, cj), ci

        def row(p: _FusedSelfArgs, k: Any, q: int, rg: wp.vec4, ci: wp.vec4, v: Any):
            return pair_row(p, k, q, ci, v[p.pairs[q, 1]], rg)

        # each penetrating pair of the frame: a row
        return layout.item_rows(setup, scan, row, NP, _FusedSelfArgs, static, stage=(value, NS), per_block=True)

    def _accumulate_max_residual(self, var_values: "VarValues", out: wp.array):
        """Accumulate positive residual maxima without storing every frame/pair residual."""
        state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(state.q.device)
        self._refresh_radii()
        if self.num_pairs == 0:
            return
        if self.use_mask:
            self._build_frame_mask(var_values.device, var_values.batch_size)
        if not state.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(state)
        wp.launch_tiled(
            _max_residual_kernel,
            dim=[state.q.shape[0] * self.num_frames],
            inputs=[
                state.collision_sphere_centers_world,
                self._radii_wp,
                self._active_pairs_wp,
                self.margin,
                self.num_frames,
                self.weight,
                self.use_mask,
                self._get_frame_mask(),
                self.sphere_mask,
                self.pair_mask,
                self.penalty == "max_linear",
            ],
            outputs=[out],
            block_dim=_PAIR_THREADS,
            device=out.device,
        )

    def compute_weighted_residual(
        self,
        var_values: "VarValues",
        *args: object,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
        out_jacobian: Optional[wp.array] = None,  # max_linear: also write the selected pairs' Jacobian values
        nnz_offset: int = 0,
        **kwargs: object,
    ) -> wp.array:
        robot_state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(robot_state.q.device)
        self._refresh_radii()

        if not robot_state.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(robot_state)

        kernel_device = out_residual.device if out_residual is not None else self.device

        if out_residual is None:
            out_residual = wp.zeros((robot_state.q.shape[0], self.residual_dim), dtype=wp.float32, device=kernel_device)
            row_offset = 0

        if self.num_pairs == 0:
            return out_residual

        if self.penalty == "max_linear":
            shape = (robot_state.q.shape[0], self.num_frames)
            if self._argmax is None or self._argmax.shape[0] < shape[0]:  # line searches alternate batch sizes
                self._argmax = wp.full(shape, -1, dtype=wp.int32, device=kernel_device)
            # keep each frame's deepest collision; with many pairs, by link pair, skipping links whose bounds are apart
            cull = self.num_pairs > _CULL_PAIRS
            groups = [self._group_start_wp, self._group_links_wp, self._group_anchors_wp, self._link_radius_wp]
            wp.launch_tiled(
                _culled_deepest_pair_kernel if cull else _deepest_pair_kernel,
                dim=[shape[0] * shape[1]],
                inputs=[robot_state.collision_sphere_centers_world, self._radii_wp, self._active_pairs_wp]
                + (groups if cull else [])
                + [self.margin, self.num_frames, self.weight, row_offset, self.use_mask, self._get_frame_mask()]
                + [self.sphere_mask, self.pair_mask],
                outputs=[out_residual, self._argmax],
                block_dim=_CULL_THREADS if cull else _PAIR_THREADS,
                device=kernel_device,
            )
            if out_jacobian is not None:
                self.compute_weighted_sparse_jacobian_values(
                    var_values, out_jacobian_values=out_jacobian, nnz_offset=nnz_offset
                )
            return out_residual
        wp.launch(
            kernel=compute_self_collision_residual_kernel,
            dim=(robot_state.q.shape[0], self.num_frames, self.num_pairs),
            inputs=[
                robot_state.collision_sphere_centers_world,
                self._radii_wp,
                self._active_pairs_wp,
                self.margin,
                self.weight,
                row_offset,
                self.num_pairs,
                self.use_mask,
                self._get_frame_mask(),
                self.sphere_mask,
                self.pair_mask,
            ],
            outputs=[out_residual],
            device=kernel_device,
        )

        return out_residual

    def compute_sparse_jacobian_pattern(
        self,
        var_values: "VarValues",
        *args: object,
        offset: int = 0,
        out_row_indices: Optional[wp.array] = None,
        out_col_indices: Optional[wp.array] = None,
        nnz_offset: int = 0,
        **kwargs: object,
    ) -> SparsityPattern:
        robot_state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(robot_state.q.device)

        kernel_device = robot_state.q.device
        num_actuated = self.robot.spec.num_actuated_joints
        base_dim = 6 if bool(robot_state.has_floating_base) else 0
        single_tangent_dim = base_dim + num_actuated

        effective_num_pairs = self._slots
        cols_per_residual = num_actuated + base_dim
        nnz = self.num_frames * effective_num_pairs * cols_per_residual

        row_indices = (
            wp.empty(nnz, dtype=wp.int32, device=kernel_device) if out_row_indices is None else out_row_indices
        )
        col_indices = (
            wp.empty(nnz, dtype=wp.int32, device=kernel_device) if out_col_indices is None else out_col_indices
        )

        wp.launch(
            kernel=compute_self_collision_jacobian_pattern_kernel,
            dim=(self.num_frames, effective_num_pairs, cols_per_residual),
            inputs=[
                effective_num_pairs,
                num_actuated,
                single_tangent_dim,
                base_dim,
                offset,
                nnz_offset,
            ],
            outputs=[row_indices, col_indices],
            device=kernel_device,
        )

        pattern = SparsityPattern()
        pattern.row_indices = row_indices
        pattern.col_indices = col_indices
        return pattern

    def compute_weighted_sparse_jacobian_values(
        self,
        var_values: "VarValues",
        *args: object,
        out_jacobian_values: Optional[wp.array] = None,
        offset: int = 0,
        nnz_offset: int = 0,
        **kwargs: object,
    ) -> wp.array:
        robot_state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(robot_state.q.device)
        self._refresh_radii()

        if not robot_state.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(robot_state)
        if not robot_state.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(robot_state)

        kernel_device = robot_state.q.device
        spec_tensors = robot_state.spec_tensors
        num_actuated = self.robot.spec.num_actuated_joints
        base_dim = 6 if bool(robot_state.has_floating_base) else 0
        effective_num_pairs = self._slots
        cols_per_residual = num_actuated + base_dim
        nnz = self.num_frames * effective_num_pairs * cols_per_residual

        if out_jacobian_values is None:
            out_jacobian_values = wp.zeros((robot_state.q.shape[0], nnz), dtype=wp.float32, device=kernel_device)

        if self.num_pairs == 0:
            return out_jacobian_values

        wp.launch(
            kernel=compute_self_collision_jacobian_values_kernel,
            dim=(robot_state.q.shape[0], self.num_frames, self._slots, cols_per_residual),
            inputs=[
                robot_state.S_world.reshape((-1, 6, robot_state.S_world.shape[-1])),
                robot_state.T_world_base.flatten(),
                robot_state.collision_sphere_centers_world,
                self._radii_wp,
                spec_tensors.collision_spheres_link_indices,
                spec_tensors.link_ancestor_joints_mask,
                spec_tensors.column_joint_starts,
                spec_tensors.column_joint_indices,
                spec_tensors.column_joint_weights,
                self._active_pairs_wp,
                self.margin,
                self.weight,
                self._slots,
                num_actuated,
                base_dim,
                nnz_offset,
                self.use_mask,
                self._get_frame_mask(),
                self.sphere_mask,
                self.pair_mask,
                self._argmax if self._argmax is not None else self._no_argmax,
                self.penalty == "max_linear",
            ],
            outputs=[out_jacobian_values],
            device=kernel_device,
        )

        return out_jacobian_values


# --- device code ------------------------------------------------------------
@wp.kernel
def compute_self_collision_residual_kernel(
    sphere_centers: wp.array3d(dtype=wp.vec3),  # [batch, frames, num_spheres], world
    collision_sphere_radii: wp.array1d(dtype=wp.float32),
    active_pairs: wp.array2d(dtype=wp.int32),  # [num_pairs, 2]
    margin: float,
    weight: float,
    row_offset: int,
    num_pairs: int,
    use_mask: wp.bool,
    frame_mask: wp.array2d(dtype=wp.uint8),
    sphere_mask: wp.array2d(dtype=wp.int32),
    pair_mask: wp.array1d(dtype=wp.int32),
    out_residual: wp.array2d(dtype=wp.float32),
):
    batch_idx, frame_idx, pair_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    sphere_i = active_pairs[pair_idx, 0]
    sphere_j = active_pairs[pair_idx, 1]

    surface_dist, _normal = sphere_distance_func(
        sphere_centers[batch_idx, frame_idx, sphere_i], collision_sphere_radii[sphere_i],
        sphere_centers[batch_idx, frame_idx, sphere_j], collision_sphere_radii[sphere_j],
    )  # fmt: skip
    penetration = wp.max(margin - surface_dist, 0.0)
    mask = wp.float32(sphere_mask[frame_idx, sphere_i] * sphere_mask[frame_idx, sphere_j] * pair_mask[pair_idx])
    if use_mask:
        m = batch_idx // wp.max(1, sphere_centers.shape[0] // frame_mask.shape[0])  # a repeated batch's instance
        mask *= wp.float32(frame_mask[m, frame_idx])

    residual_idx = frame_idx * num_pairs + pair_idx
    out_residual[batch_idx, row_offset + residual_idx] = weight * penetration * mask


_PAIR_THREADS = 256  # threads a frame scanning every pair
_CULL_THREADS, _CULL_PAIRS = 128, 2048  # threads a frame scanning culled groups, used past this many pairs (one Panda
# has 1150: most of its links are near each other, so culling costs more than it skips; two have 6001)
_GROUP_PAIRS = 8  # the most sphere pairs of one link pair a lane takes at once


@wp.kernel
def _deepest_pair_kernel(
    sphere_centers: wp.array3d(dtype=wp.vec3),
    collision_sphere_radii: wp.array1d(dtype=wp.float32),
    active_pairs: wp.array2d(dtype=wp.int32),
    margin: float,
    num_frames: int,
    weight: float,
    row_offset: int,
    use_mask: wp.bool,
    frame_mask: wp.array2d(dtype=wp.uint8),
    sphere_mask: wp.array2d(dtype=wp.int32),
    pair_mask: wp.array1d(dtype=wp.int32),
    out_residual: wp.array2d(dtype=wp.float32),
    argmax: wp.array2d(dtype=wp.int32),
):
    """Reduce each frame's deepest pair to sqrt(2 w p); threads scan strided pairs (one thread on CPU)."""
    row, lane = wp.tid()  # pyright: ignore[reportAssignmentType]
    batch_idx = row // num_frames
    frame_idx = row % num_frames
    deepest = float(-1.0e30)
    best = int(-1)
    for pair in range(lane, active_pairs.shape[0], wp.block_dim()):
        sphere_i = active_pairs[pair, 0]
        sphere_j = active_pairs[pair, 1]
        surface_dist, _normal = sphere_distance_func(
            sphere_centers[batch_idx, frame_idx, sphere_i], collision_sphere_radii[sphere_i],
            sphere_centers[batch_idx, frame_idx, sphere_j], collision_sphere_radii[sphere_j],
        )  # fmt: skip
        penetration = margin - surface_dist
        on = sphere_mask[frame_idx, sphere_i] * sphere_mask[frame_idx, sphere_j] * pair_mask[pair]
        if penetration > deepest and on != 0:
            deepest = penetration
            best = pair
    winner = block_argmax(deepest)
    best = block_shuffle(best, winner)
    deepest = block_shuffle(deepest, winner)
    if use_mask:  # Warp boolean expressions evaluate both operands; the unused mask may be only (1, 1).
        m = batch_idx // wp.max(1, sphere_centers.shape[0] // frame_mask.shape[0])  # a repeated batch's instance
        if frame_mask[m, frame_idx] == wp.uint8(0):
            deepest = 0.0
    if deepest <= 0.0:
        best = -1
        deepest = 0.0
    if lane == 0:
        argmax[batch_idx, frame_idx] = best
        out_residual[batch_idx, row_offset + frame_idx] = wp.sqrt(2.0 * weight * deepest)


@wp.kernel
def _culled_deepest_pair_kernel(
    sphere_centers: wp.array3d(dtype=wp.vec3),
    collision_sphere_radii: wp.array1d(dtype=wp.float32),
    active_pairs: wp.array2d(dtype=wp.int32),
    group_start: wp.array1d(dtype=wp.int32),  # the pairs of each link pair, in order
    group_links: wp.array2d(dtype=wp.int32),
    group_anchors: wp.array2d(dtype=wp.int32),  # each group's links' anchor spheres
    link_radius: wp.array1d(dtype=wp.float32),
    margin: float,
    num_frames: int,
    weight: float,
    row_offset: int,
    use_mask: wp.bool,
    frame_mask: wp.array2d(dtype=wp.uint8),
    sphere_mask: wp.array2d(dtype=wp.int32),
    pair_mask: wp.array1d(dtype=wp.int32),
    out_residual: wp.array2d(dtype=wp.float32),
    argmax: wp.array2d(dtype=wp.int32),
):
    """`_deepest_pair_kernel` over the link pairs' groups, each skipped when its links' bounds are apart."""
    row, lane = wp.tid()  # pyright: ignore[reportAssignmentType]
    batch_idx = row // num_frames
    frame_idx = row % num_frames
    deepest = float(-1.0e30)
    best = int(-1)
    for group in range(lane, group_links.shape[0], wp.block_dim()):
        # two links whose bounding spheres are farther apart than the margin: none of their pairs penetrates
        link_a, link_b = group_links[group, 0], group_links[group, 1]
        anchor_a = sphere_centers[batch_idx, frame_idx, group_anchors[group, 0]]
        anchor_b = sphere_centers[batch_idx, frame_idx, group_anchors[group, 1]]
        if wp.length(anchor_a - anchor_b) - link_radius[link_a] - link_radius[link_b] >= margin:
            continue
        for pair in range(group_start[group], group_start[group + 1]):
            sphere_i = active_pairs[pair, 0]
            sphere_j = active_pairs[pair, 1]
            diff = sphere_centers[batch_idx, frame_idx, sphere_i] - sphere_centers[batch_idx, frame_idx, sphere_j]
            gap = wp.length(diff) - collision_sphere_radii[sphere_i] - collision_sphere_radii[sphere_j]
            penetration = margin - gap
            on = sphere_mask[frame_idx, sphere_i] * sphere_mask[frame_idx, sphere_j] * pair_mask[pair]
            if penetration > deepest and on != 0:
                deepest = penetration
                best = pair
    lane_deepest = wp.tile(deepest)
    winner = wp.tile_extract(wp.tile_argmax(lane_deepest), 0)
    best = wp.tile_extract(wp.tile(best), winner)
    deepest = wp.tile_extract(lane_deepest, winner)
    if use_mask:  # Warp boolean expressions evaluate both operands; the unused mask may be only (1, 1).
        if frame_mask[batch_idx, frame_idx] == wp.uint8(0):
            deepest = 0.0
    if deepest <= 0.0:
        best = -1
        deepest = 0.0
    if lane == 0:
        argmax[batch_idx, frame_idx] = best
        out_residual[batch_idx, row_offset + frame_idx] = wp.sqrt(2.0 * weight * deepest)


@wp.kernel(enable_backward=False)
def _max_residual_kernel(
    sphere_centers: wp.array3d(dtype=wp.vec3),
    radii: wp.array1d(dtype=wp.float32),
    active_pairs: wp.array2d(dtype=wp.int32),
    margin: float,
    num_frames: int,
    weight: float,
    use_mask: wp.bool,
    frame_mask: wp.array2d(dtype=wp.uint8),
    sphere_mask: wp.array2d(dtype=wp.int32),
    pair_mask: wp.array1d(dtype=wp.int32),
    max_linear: wp.bool,
    out: wp.array1d(dtype=wp.float32),
):
    row, lane = wp.tid()  # pyright: ignore[reportAssignmentType]
    batch, frame = row // num_frames, row % num_frames
    mask = float(1.0)
    if use_mask:
        mask = wp.float32(frame_mask[batch // wp.max(1, sphere_centers.shape[0] // frame_mask.shape[0]), frame])
        if mask == 0.0:
            return
    deepest = float(-1.0e30)
    for pair in range(lane, active_pairs.shape[0], wp.block_dim()):
        i, j = active_pairs[pair, 0], active_pairs[pair, 1]
        surface_dist, _normal = sphere_distance_func(
            sphere_centers[batch, frame, i], radii[i], sphere_centers[batch, frame, j], radii[j]
        )
        penetration = margin - surface_dist
        if sphere_mask[frame, i] * sphere_mask[frame, j] * pair_mask[pair] != 0:
            deepest = wp.where(penetration > deepest, penetration, deepest)
    deepest = wp.max(0.0, wp.tile_extract(wp.tile_max(wp.tile(deepest)), 0))
    if lane == 0:
        value = weight * deepest * mask
        if max_linear:
            value = wp.sqrt(2.0 * weight * deepest)
        if value > 0.0:
            wp.atomic_max(out, batch, value)


@wp.kernel
def compute_self_collision_jacobian_pattern_kernel(
    num_pairs: int,
    num_actuated: int,
    single_tangent_dim: int,
    base_dim: int,
    row_offset: int,
    nnz_offset: int,
    row_indices: wp.array1d(dtype=wp.int32),
    col_indices: wp.array1d(dtype=wp.int32),
):
    frame_idx, pair_idx, col_local_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    residual_idx = row_offset + frame_idx * num_pairs + pair_idx
    cols_per_residual = num_actuated + base_dim
    nnz_idx = nnz_offset + (frame_idx * num_pairs + pair_idx) * cols_per_residual + col_local_idx

    row_indices[nnz_idx] = residual_idx

    if col_local_idx < num_actuated:
        col_indices[nnz_idx] = frame_idx * single_tangent_dim + base_dim + col_local_idx
    else:
        base_col = col_local_idx - num_actuated
        col_indices[nnz_idx] = frame_idx * single_tangent_dim + base_col


@wp.func
def _pair_jacobian_value_func(
    S_world: wp.array3d(dtype=wp.float32),  # [batch * frames, 6, joints]
    T_world_base: wp.array1d(dtype=wp_vec7),  # [batch * frames]
    sphere_centers: wp.array3d(dtype=wp.vec3),
    collision_sphere_radii: wp.array1d(dtype=wp.float32),
    collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    sphere_i: int,
    sphere_j: int,
    margin: float,
    weight: float,
    max_linear: wp.bool,
    batch_idx: int,
    frame_idx: int,
    col_local_idx: int,
    num_actuated: int,
) -> float:
    """One pair residual's derivative along one Jacobian column (the actuated columns first, then any base)."""
    link_i = collision_spheres_link_indices[sphere_i]
    link_j = collision_spheres_link_indices[sphere_j]
    world_center_i = sphere_centers[batch_idx, frame_idx, sphere_i]
    world_center_j = sphere_centers[batch_idx, frame_idx, sphere_j]

    surface_dist, normal = sphere_distance_func(
        world_center_i, collision_sphere_radii[sphere_i], world_center_j, collision_sphere_radii[sphere_j]
    )

    penetration = wp.max(margin - surface_dist, 0.0)
    dres_ddist = wp.where(surface_dist < margin, -weight, 0.0)  # d weight * max(margin - d, 0) / d distance
    if max_linear and penetration > 0.0:  # d sqrt(2 w p) / d distance = -w / sqrt(2 w p)
        dres_ddist = -weight / wp.max(wp.sqrt(2.0 * weight * penetration), 1.0e-12)

    instance = batch_idx * sphere_centers.shape[1] + frame_idx
    is_base = col_local_idx >= num_actuated
    col = wp.where(is_base, col_local_idx - num_actuated, col_local_idx)
    relative = point_jacobian_column_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        instance,
        link_i,
        col,
        is_base,
        world_center_i,
        link_j,
        world_center_j,
    )
    return -dres_ddist * wp.dot(normal, relative)


@wp.kernel
def compute_self_collision_jacobian_values_kernel(
    S_world: wp.array3d(dtype=wp.float32),  # [batch * frames, 6, num_joints]
    T_world_base: wp.array1d(dtype=wp_vec7),  # [batch * frames]
    sphere_centers: wp.array3d(dtype=wp.vec3),  # [batch, frames, num_spheres], world
    collision_sphere_radii: wp.array1d(dtype=wp.float32),
    collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    active_pairs: wp.array2d(dtype=wp.int32),
    margin: float,
    weight: float,
    num_pairs: int,
    num_actuated: int,
    base_dim: int,
    nnz_offset: int,
    use_mask: wp.bool,
    frame_mask: wp.array2d(dtype=wp.uint8),
    sphere_mask: wp.array2d(dtype=wp.int32),
    pair_mask: wp.array1d(dtype=wp.int32),
    argmax: wp.array2d(dtype=wp.int32),
    max_linear: wp.bool,
    values: wp.array2d(dtype=wp.float32),
):
    batch_idx, frame_idx, pair_idx, col_local_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    cols_per_residual = num_actuated + base_dim
    nnz_idx = nnz_offset + (frame_idx * num_pairs + pair_idx) * cols_per_residual + col_local_idx
    pair = pair_idx
    if max_linear:  # one residual per frame, differentiating its deepest pair
        pair = argmax[batch_idx, frame_idx]
        if pair < 0:
            values[batch_idx, nnz_idx] = 0.0
            return

    sphere_i = active_pairs[pair, 0]
    sphere_j = active_pairs[pair, 1]

    mask = wp.float32(sphere_mask[frame_idx, sphere_i] * sphere_mask[frame_idx, sphere_j] * pair_mask[pair])
    if use_mask:
        m = batch_idx // wp.max(1, sphere_centers.shape[0] // frame_mask.shape[0])  # a repeated batch's instance
        mask *= wp.float32(frame_mask[m, frame_idx])
    values[batch_idx, nnz_idx] = mask * _pair_jacobian_value_func(
        S_world,
        T_world_base,
        sphere_centers,
        collision_sphere_radii,
        collision_spheres_link_indices,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        sphere_i,
        sphere_j,
        margin,
        weight,
        max_linear,
        batch_idx,
        frame_idx,
        col_local_idx,
        num_actuated,
    )


if TYPE_CHECKING:
    from robokit.opt.var_values import VarValues
    from robokit.robo import Robot


# --- fused ------------------------------------------------------------------
@wp.struct
class _FusedSelfArgs:
    sph_thread: wp.array1d(dtype=wp.int32)  # each sphere's joint thread, -1 the base
    sph: wp.array1d(dtype=wp.vec4)  # its center on that joint's frame, its radius
    sph_link: wp.array1d(dtype=wp.int32)  # its link
    pairs: wp.array2d(dtype=wp.int32)
    pair_mask: wp.array1d(dtype=wp.int32)
    sphere_mask: wp.array2d(dtype=wp.int32)  # (frames, spheres)
    frame_mask: wp.array2d(dtype=wp.uint8)  # (batch, frames) with use_mask
    use_mask: int
    weight: float
    margin: float
