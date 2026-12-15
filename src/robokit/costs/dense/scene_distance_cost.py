# pyright: reportArgumentType=false
# pyright: reportOperatorIssue=false
# pyright: reportIndexIssue=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIncompatibleVariableOverride=false
# pyright: reportOptionalMemberAccess=false
"""Contact-point distance to scene geometry."""

from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.costs.robot_cost import RobotCost
from robokit.geom import MAX_DIST, SceneData, WarpScene
from robokit.geom.sdf_kernels import closest_point_normal_func, scene_closest_func, sphere_distance_func
from robokit.lie.se3_kernels import se3_apply_func
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import Context, GradientCost, Packed
from robokit.opt.var_values import VarValues
from robokit.robo.fused import link_points, link_points_done, link_pose
from robokit.robo.robot_kernels import point_jacobian_column_func
from robokit.utils.warp_utils import wp_device_type, wp_vec7


def _scene_offsets_for(task: "SceneDistanceCost", batch_size: int) -> wp.array:
    """Cache scene-major contact offsets by batch width, preserving ratios across prefixes and draws."""
    cache = task.__dict__.setdefault("_scene_offsets_by_batch", {})
    if batch_size not in cache:
        num_scenes = task.warp_meshes.num_scenes
        cache[batch_size] = wp.from_numpy(
            np.arange(num_scenes + 1, dtype=np.int32) * (batch_size // num_scenes) * task.num_contact_points,
            dtype=wp.int32,
            device=task._device,
        )
    return cache[batch_size]


if TYPE_CHECKING:
    from robokit.robo import Robot, RobotState


# --- device code ------------------------------------------------------------
@wp.kernel
def _transform_contact_points_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),
    local_contact_points: wp.array2d(dtype=wp.vec3),
    contact_link_indices: wp.array2d(dtype=wp.int32),
    world_contact_points: wp.array2d(dtype=wp.vec3),
):
    instance, contact_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    link_idx = contact_link_indices[instance, contact_idx]
    world_contact_points[instance, contact_idx] = se3_apply_func(
        T_world_link[instance, link_idx], local_contact_points[instance, contact_idx]
    )


@wp.kernel
def _compute_closest_point_normals_kernel(
    contact_points: wp.array2d(dtype=wp.vec3),
    closest_points: wp.array2d(dtype=wp.vec3),
    signed_dists: wp.array2d(dtype=wp.float32),
    normals: wp.array2d(dtype=wp.vec3),
):
    """Compute outward contact normals from closest surface points."""
    batch, c = wp.tid()  # pyright: ignore[reportAssignmentType]
    normals[batch, c] = closest_point_normal_func(
        contact_points[batch, c], closest_points[batch, c], signed_dists[batch, c], wp.vec3(0.0), 1.0e-10
    )


@wp.kernel
def compute_distance_energy_residual_kernel(
    contact_points: wp.array2d(dtype=wp.vec3),
    closest_points: wp.array2d(dtype=wp.vec3),
    residual_weight: wp.array1d(dtype=wp.float32),
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    """Compute each contact point's distance to its closest surface point."""
    instance, point_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    dist, _normal = sphere_distance_func(  # points are spheres of radius 0
        closest_points[instance, point_idx], 0.0, contact_points[instance, point_idx], 0.0
    )
    residual = dist
    if use_sqrt:
        residual = wp.sqrt(dist + eps)
    out_residual[instance, row_offset + point_idx] = residual_weight[point_idx] * residual


@wp.kernel
def compute_scene_distance_jacobian_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    contact_points_world: wp.array2d(dtype=wp.vec3),
    contact_points_link_indices: wp.array2d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    signed_dists: wp.array2d(dtype=wp.float32),
    normals: wp.array2d(dtype=wp.vec3),
    has_floating_base: wp.bool,
    residual_weight: wp.array1d(dtype=wp.float32),
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    """Compute the weighted contact-distance Jacobian."""
    instance, contact_idx, col_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    contact_point = contact_points_world[instance, contact_idx]
    signed_dist = signed_dists[instance, contact_idx]
    normal = normals[instance, contact_idx]

    sign = wp.sign(signed_dist)
    abs_dist = wp.abs(signed_dist)
    scale = wp.float32(1.0)
    if use_sqrt:
        scale = wp.float32(0.5) / wp.sqrt(abs_dist + eps)

    point_column = point_jacobian_column_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        instance,
        contact_points_link_indices[instance, contact_idx],
        col_idx,
        has_floating_base,
        contact_point,
        -1,
        wp.vec3(0.0),
    )

    jacobian_value = scale * sign * wp.dot(normal, point_column)

    out_jacobian[instance, row_offset + contact_idx, col_idx] = residual_weight[contact_idx] * jacobian_value


@wp.kernel
def _compute_distance_cost_and_gradient_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    contact_points_world: wp.array2d(dtype=wp.vec3),
    contact_points_link_indices: wp.array2d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    signed_dists: wp.array2d(dtype=wp.float32),
    normals: wp.array2d(dtype=wp.vec3),
    has_floating_base: wp.bool,
    residual_weight: wp.array1d(dtype=wp.float32),
    out_residual: wp.array2d(dtype=wp.float32),
    use_sqrt: wp.bool,
    eps: float,
    col_offset: int,
    out_cost: wp.array1d(dtype=wp.float32),
    out_gradient: wp.array2d(dtype=wp.float32),
):
    instance, contact_idx, col_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    contact_point = contact_points_world[instance, contact_idx]
    signed_dist = signed_dists[instance, contact_idx]
    normal = normals[instance, contact_idx]

    sign = wp.sign(signed_dist)
    abs_dist = wp.abs(signed_dist)
    scale = wp.float32(1.0)
    if use_sqrt:
        scale = wp.float32(0.5) / wp.sqrt(abs_dist + eps)

    point_column = point_jacobian_column_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        instance,
        contact_points_link_indices[instance, contact_idx],
        col_idx,
        has_floating_base,
        contact_point,
        -1,
        wp.vec3(0.0),
    )

    weighted_jac = residual_weight[contact_idx] * scale * sign * wp.dot(normal, point_column)
    r = out_residual[instance, contact_idx]
    contribution = weighted_jac * r
    if contribution != wp.float32(0.0):
        wp.atomic_add(out_gradient, instance, col_offset + col_idx, contribution)

    if col_idx == 0:
        wp.atomic_add(out_cost, instance, wp.float32(0.5) * r * r)


# --- term -------------------------------------------------------------------
class SceneDistanceCost(RobotCost, FusedCost, GradientCost):
    """Minimize hand contact-point distance to a scene surface."""

    warp_meshes = Packed(None, revised=True)  # (its scene: another, or an added obstacle, bumps its version)

    def __init__(
        self,
        robot: Optional["Robot"] = None,
        warp_meshes: Optional[Union[WarpScene, Context]] = None,
        num_contact_points: int = 0,
        weight: Optional[Union[float, Sequence[float]]] = None,
        residual_mode: Literal["abs", "sqrt_abs"] = "abs",
        residual_eps: float = 1e-6,
        points_var_key: Optional[Enum] = None,  # read the points from this variable instead of the stored array
        local_contact_points: Optional[wp.array] = None,
        contact_points_link_indices: Optional[wp.array] = None,
    ):
        self.robot = robot
        self.warp_meshes = warp_meshes
        self.num_contact_points = num_contact_points
        self.weight = weight
        self.residual_mode = residual_mode
        self.residual_eps = residual_eps
        self.points_var_key = points_var_key
        self.local_contact_points = local_contact_points
        self.contact_points_link_indices = contact_points_link_indices

        self._device: Optional[wp_device_type] = None
        self._cached_batch_size = 0
        self._residual_weight_np: Optional[np.ndarray] = None
        self.residual_weight: Optional[wp.array] = None
        self._direct_signed_dists: Optional[wp.array] = None
        self._direct_normals: Optional[wp.array] = None
        self.last_query: Optional[tuple] = None
        self._direct_residual_buf: Optional[wp.array] = None

        if self.warp_meshes is None or isinstance(self.warp_meshes, Context) or self.num_contact_points == 0:
            return  # config-time stub
        if not self.warp_meshes.key:
            raise ValueError("warp_meshes must contain at least one geom.")
        if self.residual_mode not in {"abs", "sqrt_abs"}:
            raise ValueError(f"Unsupported residual_mode: {self.residual_mode}")

        residual_weight = np.ones((self.num_contact_points,), dtype=np.float32)
        if self.weight is not None:
            if isinstance(self.weight, (float, int)):
                residual_weight[:] = float(self.weight)
            else:
                weight_arr = np.asarray(self.weight, dtype=np.float32)
                if weight_arr.shape != (self.num_contact_points,):
                    raise ValueError(f"Expected weight shape ({self.num_contact_points},), got {weight_arr.shape}.")
                residual_weight[:] = weight_arr
        self._residual_weight_np = residual_weight

    def set_robot(self, robot: "Robot"):
        """Build a config-time stub, once a helper has given it its scene."""
        SceneDistanceCost.__init__(
            self,
            robot,
            self.warp_meshes,
            self.num_contact_points,
            self.weight,
            self.residual_mode,
            self.residual_eps,
            self.points_var_key,
            self.local_contact_points,
            self.contact_points_link_indices,
        )

    def _ensure_allocation(self, var: "RobotState") -> None:
        """Allocate once at the first batch seen; smaller batches run as a prefix, larger ones raise."""
        if self._device is None:
            self._init_buffers(var.batch_size, var.q.device)
        elif var.batch_size > self._cached_batch_size:
            raise ValueError(
                f"batch size {var.batch_size} exceeds the {self._cached_batch_size} this term was built for"
            )

    def _init_buffers(self, batch_size: int, device: wp_device_type):
        self._device = device
        self._cached_batch_size = batch_size
        self.residual_weight = wp.from_numpy(self._residual_weight_np, dtype=wp.float32, device=device)
        self._contact_points_world_buf = wp.empty(
            (batch_size, self.num_contact_points), dtype=wp.vec3, device=device, requires_grad=True
        )
        self._closest_points_buf = wp.empty((batch_size, self.num_contact_points), dtype=wp.vec3, device=device)
        self._direct_signed_dists = wp.empty((batch_size, self.num_contact_points), dtype=wp.float32, device=device)
        self._direct_normals = wp.empty((batch_size, self.num_contact_points), dtype=wp.vec3, device=device)
        self._direct_residual_buf = wp.empty((batch_size, self.num_contact_points), dtype=wp.float32, device=device)

    @property
    def residual_dim(self) -> int:
        return self.num_contact_points

    def get_item_count(self, state: Any, width: int) -> int:
        """Its items: its contacts (rounds of `width`)."""
        return -(-self.num_contact_points // max(width, 1))

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """Its rows' staging (`item_rows`)."""
        return layout.item_rows_memory(self.num_contact_points)

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Each contact's point and link, the weights and the scene."""
        spec, scene = state.spec, self.warp_meshes
        points, links, values = self.local_contact_points, self.contact_points_link_indices, layout.var_values
        if self.points_var_key is not None:  # another variable's contacts, data the kernel reads
            contacts = values.get(self.points_var_key) if values is not None and self.points_var_key in values else None
            points, links = (contacts.points, contacts.link_indices) if contacts is not None else (None, None)
        if self.robot is None or self.robot.spec is not spec or points is None or links is None:
            return None
        if not isinstance(scene, WarpScene) or not scene.key or self.num_contact_points <= 0:
            return None
        if self._device is None:
            self._init_buffers(state.batch_size, state.device)
        self.last_query = None  # never refreshed here: a `ForceClosureCost` reading it queries for itself
        args = _DistanceArgs()
        args.points, args.links = points, links
        args.weight, args.eps = self.residual_weight, float(self.residual_eps)
        args.d, args.num_scenes = scene.data, int(scene.num_scenes)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """The contacts, the sqrt mode and the scene's groups (its closest-point query)."""
        return self.num_contact_points, self.residual_mode == "sqrt_abs", self.warp_meshes.key

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """Contact c's row at its world point x: w |x - closest|, or w sqrt(|x - closest| + eps), along x's motion."""
        NC, SQRT, GEO = static
        closest, P = scene_closest_func(GEO), layout.Points

        def setup(p: Any, k: Any) -> int:  # the problem's scene
            return wp.min(k.problem // wp.max(1, k.num_problems // p.num_scenes), p.num_scenes - 1)

        def scan(
            p: Any, k: Any, scene: int, c: int, v: Any
        ):  # contact c: its world point, row and the row's gradient there
            link = p.links[k.problem // wp.max(1, k.num_problems // p.links.shape[0]), c]
            T, _Jp, _Jr = link_pose(k, link)
            local = p.points[k.problem // wp.max(1, k.num_problems // p.points.shape[0]), c]
            x = se3_apply_func(T, local)
            hit = closest(p.d, x, wp.static(MAX_DIST), scene, True, False)  # its closest mesh point
            d = wp.vec3()
            if hit.index >= 0:
                d = x - hit.closest
            dist, w = wp.length(d), p.weight[c]
            res = w * dist
            g = wp.vec3()
            if dist > 1.0e-10:
                g = d * (w / dist)
            if wp.static(SQRT):
                res = w * wp.sqrt(dist + p.eps)
                g = g * (0.5 / wp.sqrt(dist + p.eps))
            return True, wp.vec4(x[0], x[1], x[2], res), wp.vec4(g[0], g[1], g[2], 0.0)

        def row(
            p: Any, k: Any, i: int, a: wp.vec4, b: wp.vec4, v: Any
        ):  # its residual, its derivative: the gradient along x's
            link = p.links[k.problem // wp.max(1, k.num_problems // p.links.shape[0]), i]  # (contact i's)
            d = link_points(k, P(), link, 1.0, wp.vec3(a[0], a[1], a[2]))
            return a[3], link_points_done(k, d, wp.vec3(b[0], b[1], b[2]))

        return layout.item_rows(setup, scan, row, NC, _DistanceArgs, static)

    def _transform_contact_points(
        self,
        var: "RobotState",
        local_contact_points: wp.array,
        contact_points_link_indices: wp.array,
    ) -> wp.array:
        batch_size = var.batch_size
        num_links = self.robot.spec.num_links
        device = var.q.device

        if self._device is not None and batch_size == self._cached_batch_size:
            contact_points_world = self._contact_points_world_buf
        else:
            contact_points_world = wp.empty(
                (batch_size, self.num_contact_points), dtype=wp.vec3, device=device, requires_grad=True
            )

        wp.launch(
            kernel=_transform_contact_points_kernel,
            dim=(batch_size, self.num_contact_points),
            inputs=[
                var.T_world_link.reshape((batch_size, num_links)),
                local_contact_points,
                contact_points_link_indices,
            ],
            outputs=[contact_points_world],
            device=device,
        )

        return contact_points_world

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        local_contact_points: Optional[wp.array] = None,
        contact_points_link_indices: Optional[wp.array] = None,
        scene_offsets: Optional[wp.array] = None,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        self._ensure_allocation(var)
        if not var.is_fk_computed:
            var = self.robot.forward_kinematics(var)

        if local_contact_points is not None and contact_points_link_indices is not None:
            contact_points_world = self._transform_contact_points(
                var, local_contact_points, contact_points_link_indices
            )
        elif self.points_var_key is not None:
            chosen = var_values.get(self.points_var_key)
            contact_points_world = self._transform_contact_points(var, chosen.points, chosen.link_indices)
        elif self.local_contact_points is not None and self.contact_points_link_indices is not None:
            contact_points_world = self._transform_contact_points(
                var, self.local_contact_points, self.contact_points_link_indices
            )
        else:
            raise ValueError(
                "Contact data not provided. Pass local_contact_points and contact_points_link_indices "
                "as arguments or set them on the term."
            )

        b = var.batch_size
        sdf_scene_offsets = scene_offsets if scene_offsets is not None else _scene_offsets_for(self, b)
        signed_dists, normals, closest_points = (
            cast(wp.array, a) if b == self._cached_batch_size else cast(wp.array, a)[:b]
            for a in (self._direct_signed_dists, self._direct_normals, self._closest_points_buf)
        )
        self.warp_meshes.query_sdf(
            contact_points_world,
            sdf_scene_offsets,
            out_signed_dists=signed_dists,
            out_normals=normals,
            out_closest_points=closest_points,
        )
        # A ForceClosureCost built with `distance_term=self` reads this query instead of repeating it.
        self.last_query = (var_values, contact_points_world, signed_dists, normals, closest_points)

        kernel_device = out_residual.device if out_residual is not None else self._device
        if out_residual is None:
            out_residual = wp.empty((var.batch_size, self.residual_dim), dtype=wp.float32, device=kernel_device)
            row_offset = 0

        use_sqrt = self.residual_mode == "sqrt_abs"
        wp.launch(
            kernel=compute_distance_energy_residual_kernel,
            dim=(var.batch_size, self.num_contact_points),
            inputs=[
                contact_points_world,
                closest_points,
                self.residual_weight,
                use_sqrt,
                self.residual_eps,
                row_offset,
                out_residual,
            ],
            device=kernel_device,
        )

        return out_residual

    def compute_weighted_cost_and_gradient(
        self,
        var_values: VarValues,
        out_cost: wp.array,
        out_gradient: Optional[wp.array] = None,
        local_contact_points: Optional[wp.array] = None,
        contact_points_link_indices: Optional[wp.array] = None,
        scene_offsets: Optional[wp.array] = None,
        precomputed_contact_points_world: Optional[wp.array] = None,
        precomputed_signed_dists: Optional[wp.array] = None,
        precomputed_closest_points: Optional[wp.array] = None,
        precomputed_normals: Optional[wp.array] = None,
    ):
        """Compute the cost and optional gradient `Jᵀr`, reusing any supplied world points and closest-point queries."""
        col_offset = var_values.tangent_offset(self.var_key)
        var = var_values.get(self.var_key)
        self._ensure_allocation(var)
        if not var.is_fk_computed:
            var = self.robot.forward_kinematics(var)
        if not var.is_motion_subspace_computed:
            var = self.robot.compute_motion_subspace(var)

        if precomputed_contact_points_world is not None:
            contact_points_world = precomputed_contact_points_world
            if contact_points_link_indices is not None:
                link_indices = contact_points_link_indices
            else:
                link_indices = self.contact_points_link_indices
        elif local_contact_points is not None and contact_points_link_indices is not None:
            contact_points_world = self._transform_contact_points(
                var, local_contact_points, contact_points_link_indices
            )
            link_indices = contact_points_link_indices
        elif self.points_var_key is not None:
            chosen = var_values.get(self.points_var_key)
            contact_points_world = self._transform_contact_points(var, chosen.points, chosen.link_indices)
            link_indices = chosen.link_indices
        else:
            contact_points_world = self._transform_contact_points(
                var, self.local_contact_points, self.contact_points_link_indices
            )
            link_indices = self.contact_points_link_indices

        batch_size = var.batch_size
        if (
            precomputed_signed_dists is not None
            and precomputed_closest_points is not None
            and precomputed_normals is not None
        ):
            signed_dists = precomputed_signed_dists
            closest_points = precomputed_closest_points
            normals = precomputed_normals
        else:
            sdf_scene_offsets = scene_offsets if scene_offsets is not None else _scene_offsets_for(self, var.batch_size)
            self.warp_meshes.query_sdf(
                contact_points_world,
                sdf_scene_offsets,
                out_signed_dists=self._direct_signed_dists,
                out_normals=self._direct_normals,
                out_closest_points=self._closest_points_buf,
            )
            wp.launch(
                kernel=_compute_closest_point_normals_kernel,
                dim=(batch_size, self.num_contact_points),
                inputs=[contact_points_world, self._closest_points_buf, self._direct_signed_dists],
                outputs=[self._direct_normals],
                device=self._device,
            )
            signed_dists = self._direct_signed_dists
            closest_points = self._closest_points_buf
            normals = self._direct_normals

        use_sqrt = self.residual_mode == "sqrt_abs"
        wp.launch(
            kernel=compute_distance_energy_residual_kernel,
            dim=(batch_size, self.num_contact_points),
            inputs=[
                contact_points_world,
                closest_points,
                self.residual_weight,
                use_sqrt,
                self.residual_eps,
                0,
                self._direct_residual_buf,
            ],
            device=self._device,
        )

        spec_tensors = var.spec_tensors
        wp.launch(
            kernel=_compute_distance_cost_and_gradient_kernel,
            dim=(batch_size, self.num_contact_points, var.tangent_dim),
            inputs=[
                var.S_world,
                var.T_world_base.flatten(),
                contact_points_world,
                link_indices,
                spec_tensors.link_ancestor_joints_mask,
                spec_tensors.column_joint_starts,
                spec_tensors.column_joint_indices,
                spec_tensors.column_joint_weights,
                signed_dists,
                normals,
                var.has_floating_base,
                self.residual_weight,
                self._direct_residual_buf,
                use_sqrt,
                self.residual_eps,
                col_offset,
            ],
            outputs=[out_cost, out_gradient],
            device=self._device,
        )

    def compute_weighted_jacobian_analytic(
        self,
        var_values: VarValues,
        local_contact_points: Optional[wp.array] = None,
        contact_points_link_indices: Optional[wp.array] = None,
        scene_offsets: Optional[wp.array] = None,
        out_jacobian: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        assert var_values.tangent_offset(self.var_key) == 0
        self._ensure_allocation(var)

        if not var.is_fk_computed:
            var = self.robot.forward_kinematics(var)
        if not var.is_motion_subspace_computed:
            var = self.robot.compute_motion_subspace(var)

        batch_size = var.batch_size

        if local_contact_points is not None and contact_points_link_indices is not None:
            contact_points_world = self._transform_contact_points(
                var, local_contact_points, contact_points_link_indices
            )
        elif self.points_var_key is not None:
            chosen = var_values.get(self.points_var_key)
            contact_points_world = self._transform_contact_points(var, chosen.points, chosen.link_indices)
            contact_points_link_indices = chosen.link_indices
        elif self.local_contact_points is not None and self.contact_points_link_indices is not None:
            contact_points_world = self._transform_contact_points(
                var,
                self.local_contact_points,
                self.contact_points_link_indices,
            )
            contact_points_link_indices = self.contact_points_link_indices
        else:
            raise ValueError(
                "Contact data not provided. Pass local_contact_points and contact_points_link_indices "
                "as arguments or set them on the term."
            )

        total_dofs = var.tangent_dim
        kernel_device = out_jacobian.device if out_jacobian is not None else self._device

        if out_jacobian is None:
            out_jacobian = wp.zeros(
                (batch_size, self.residual_dim, total_dofs),
                dtype=wp.float32,
                device=kernel_device,
            )
            row_offset = 0

        sdf_scene_offsets = scene_offsets if scene_offsets is not None else _scene_offsets_for(self, var.batch_size)
        signed_dists = wp.empty((batch_size, self.num_contact_points), dtype=wp.float32, device=kernel_device)
        closest_points = wp.empty((batch_size, self.num_contact_points), dtype=wp.vec3, device=kernel_device)
        self.warp_meshes.query_sdf(
            contact_points_world,
            sdf_scene_offsets,
            out_signed_dists=signed_dists,
            out_closest_points=closest_points,
        )

        normals = wp.empty((batch_size, self.num_contact_points), dtype=wp.vec3, device=kernel_device)
        wp.launch(
            kernel=_compute_closest_point_normals_kernel,
            dim=(batch_size, self.num_contact_points),
            inputs=[contact_points_world, closest_points, signed_dists],
            outputs=[normals],
            device=kernel_device,
        )

        spec_tensors = var.spec_tensors

        use_sqrt = self.residual_mode == "sqrt_abs"
        wp.launch(
            kernel=compute_scene_distance_jacobian_kernel,
            dim=(batch_size, self.num_contact_points, total_dofs),
            inputs=[
                var.S_world,
                var.T_world_base.flatten(),
                contact_points_world,
                contact_points_link_indices,
                spec_tensors.link_ancestor_joints_mask,
                spec_tensors.column_joint_starts,
                spec_tensors.column_joint_indices,
                spec_tensors.column_joint_weights,
                signed_dists,
                normals,
                var.has_floating_base,
                self.residual_weight,
                use_sqrt,
                self.residual_eps,
                row_offset,
                out_jacobian,
            ],
            device=kernel_device,
        )

        return out_jacobian


@wp.struct
class _DistanceArgs:
    points: wp.array2d(dtype=wp.vec3)  # each problem's contacts: points on their links
    links: wp.array2d(dtype=wp.int32)
    weight: wp.array1d(dtype=wp.float32)
    eps: float
    d: SceneData
    num_scenes: int


__all__ = ["SceneDistanceCost"]
