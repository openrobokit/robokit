# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIncompatibleVariableOverride=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportReturnType=false
# pyright: reportAssignmentType=false
# pyright: reportCallIssue=false
"""Net contact-wrench residual for grasp optimization."""

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple, Union

import numpy as np
import warp as wp

from robokit.costs.dense.scene_distance_cost import (
    SceneDistanceCost,
    _scene_offsets_for,
    _transform_contact_points_kernel,
)
from robokit.costs.robot_cost import RobotCost
from robokit.geom import MAX_DIST, SceneData, WarpScene
from robokit.geom.sdf_kernels import closest_point_normal_func, scene_closest_func
from robokit.lie.se3_kernels import se3_apply_func
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import Context, GradientCost
from robokit.opt.var_values import VarValues
from robokit.robo.fused import link_points, link_points_done, link_pose
from robokit.robo.robot_kernels import point_jacobian_column_func
from robokit.utils.warp_utils import wp_device_type, wp_vec7


if TYPE_CHECKING:
    from robokit.robo import Robot, RobotState


@wp.kernel
def _stabilize_contact_normals_kernel(
    contact_points: wp.array2d(dtype=wp.vec3),
    query_normals: wp.array2d(dtype=wp.vec3),
    closest_points: wp.array2d(dtype=wp.vec3),
    signed_dists: wp.array2d(dtype=wp.float32),
    use_closest_point_fallback: wp.bool,
    out_normals: wp.array2d(dtype=wp.vec3),
):
    batch, c = wp.tid()
    query_normal = query_normals[batch, c]
    normal_len = wp.length(query_normal)
    if normal_len > 1.0e-10:
        out_normals[batch, c] = query_normal / normal_len
    elif use_closest_point_fallback:
        out_normals[batch, c] = closest_point_normal_func(
            contact_points[batch, c], closest_points[batch, c], signed_dists[batch, c], wp.vec3(0.0), 1.0e-10
        )
    else:
        out_normals[batch, c] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def compute_force_closure_residual_kernel(
    contact_points: wp.array2d(dtype=wp.vec3),
    contact_normals: wp.array2d(dtype=wp.vec3),
    contact_force_weights: wp.array1d(dtype=wp.float32),
    residual_weight: wp.array1d(dtype=wp.float32),
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    instance = wp.tid()
    num_contacts = contact_points.shape[1]

    wrench_force = wp.vec3(0.0, 0.0, 0.0)
    wrench_torque = wp.vec3(0.0, 0.0, 0.0)

    for contact_idx in range(num_contacts):
        position = contact_points[instance, contact_idx]
        normal = contact_normals[instance, contact_idx] * contact_force_weights[contact_idx]

        wrench_force = wrench_force + normal
        wrench_torque = wrench_torque + wp.cross(position, normal)

    out_residual[instance, row_offset + 0] = residual_weight[0] * wrench_force[0]
    out_residual[instance, row_offset + 1] = residual_weight[1] * wrench_force[1]
    out_residual[instance, row_offset + 2] = residual_weight[2] * wrench_force[2]
    out_residual[instance, row_offset + 3] = residual_weight[3] * wrench_torque[0]
    out_residual[instance, row_offset + 4] = residual_weight[4] * wrench_torque[1]
    out_residual[instance, row_offset + 5] = residual_weight[5] * wrench_torque[2]


@wp.kernel
def _compute_force_closure_cost_kernel(
    residual: wp.array2d(dtype=wp.float32),
    out_cost: wp.array1d(dtype=wp.float32),
):
    instance = wp.tid()
    cost = wp.float32(0.0)
    for residual_idx in range(6):
        value = residual[instance, residual_idx]
        cost = cost + wp.float32(0.5) * value * value
    wp.atomic_add(out_cost, instance, cost)


@wp.kernel
def _compute_force_closure_cost_and_gradient_kernel(
    contact_points: wp.array2d(dtype=wp.vec3),
    contact_normals: wp.array2d(dtype=wp.vec3),
    contact_normal_jacobians: wp.array2d(dtype=wp.mat33),
    contact_force_weights: wp.array1d(dtype=wp.float32),
    contact_points_link_indices: wp.array2d(dtype=wp.int32),
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    residual_weight: wp.array1d(dtype=wp.float32),
    out_residual: wp.array2d(dtype=wp.float32),
    col_offset: int,
    out_cost: wp.array1d(dtype=wp.float32),
    out_gradient: wp.array2d(dtype=wp.float32),
):
    instance, col_idx = wp.tid()
    num_contacts = contact_points.shape[1]
    grad_value = wp.float32(0.0)
    for contact_idx in range(num_contacts):
        position = contact_points[instance, contact_idx]
        force_weight = contact_force_weights[contact_idx]
        normal = contact_normals[instance, contact_idx] * force_weight

        point_vel = point_jacobian_column_func(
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
            position,
            -1,
            wp.vec3(0.0),
        )
        normal_vel = (contact_normal_jacobians[instance, contact_idx] * point_vel) * force_weight
        torque_vel = wp.cross(point_vel, normal) + wp.cross(position, normal_vel)

        for residual_idx in range(3):
            grad_value = (
                grad_value
                + residual_weight[residual_idx] * normal_vel[residual_idx] * out_residual[instance, residual_idx]
            )
            grad_value = (
                grad_value
                + residual_weight[residual_idx + 3]
                * torque_vel[residual_idx]
                * out_residual[instance, residual_idx + 3]
            )

    if grad_value != wp.float32(0.0):
        wp.atomic_add(out_gradient, instance, col_offset + col_idx, grad_value)

    if col_idx == 0:
        r0 = out_residual[instance, 0]
        r1 = out_residual[instance, 1]
        r2 = out_residual[instance, 2]
        r3 = out_residual[instance, 3]
        r4 = out_residual[instance, 4]
        r5 = out_residual[instance, 5]
        cost = wp.float32(0.5) * (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5)
        wp.atomic_add(out_cost, instance, cost)


@wp.kernel
def _compute_force_closure_task_weighted_jacobian_kernel(
    contact_points: wp.array2d(dtype=wp.vec3),
    contact_normals: wp.array2d(dtype=wp.vec3),
    contact_normal_jacobians: wp.array2d(dtype=wp.mat33),
    contact_force_weights: wp.array1d(dtype=wp.float32),
    contact_points_link_indices: wp.array2d(dtype=wp.int32),
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    residual_weight: wp.array1d(dtype=wp.float32),
    row_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    instance, residual_idx, col_idx = wp.tid()
    num_contacts = contact_points.shape[1]
    jacobian_value = wp.float32(0.0)
    for contact_idx in range(num_contacts):
        position = contact_points[instance, contact_idx]
        force_weight = contact_force_weights[contact_idx]
        normal = contact_normals[instance, contact_idx] * force_weight

        point_vel = point_jacobian_column_func(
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
            position,
            -1,
            wp.vec3(0.0),
        )
        normal_vel = (contact_normal_jacobians[instance, contact_idx] * point_vel) * force_weight

        if residual_idx < 3:
            jacobian_value = jacobian_value + normal_vel[residual_idx]
        else:
            torque_vel = wp.cross(point_vel, normal) + wp.cross(position, normal_vel)
            jacobian_value = jacobian_value + torque_vel[residual_idx - 3]

    out_jacobian[instance, row_offset + residual_idx, col_idx] = residual_weight[residual_idx] * jacobian_value


@dataclass
class ForceClosureCost(RobotCost, FusedCost, GradientCost):
    """Force closure term: contacts from var.contact_point_centers_world, normals from the SDF of warp_meshes."""

    robot: Optional["Robot"] = None
    num_contact_points: int = 0
    warp_meshes: Optional[Union[WarpScene, Context]] = None
    weight: Optional[Union[float, Sequence[float]]] = None
    contact_force_weights: Optional[Sequence[float]] = None
    local_contact_points: Optional[wp.array] = None
    contact_points_link_indices: Optional[wp.array] = None
    points_var_key: Optional[Enum] = None
    """Read the contact points from this variable instead of the stored array."""
    distance_term: Optional["SceneDistanceCost"] = None
    """A `SceneDistanceCost` on the same contacts, listed before this term: its scene query serves both."""

    @property
    def parallel_safe(self) -> bool:
        return self.distance_term is None  # it reads the distance term's query, so that term must run first

    def __post_init__(self):
        self._device = None  # (its buffers: `_init_buffers`, on the first batch)
        residual_weight = np.ones(6, dtype=np.float32)
        if self.weight is not None:
            if isinstance(self.weight, (float, int)):
                residual_weight[:] = float(self.weight)
            else:
                weight_arr = np.asarray(self.weight, dtype=np.float32)
                residual_weight[:] = weight_arr
        self._residual_weight_np = residual_weight
        contact_force_weights = np.ones(self.num_contact_points, dtype=np.float32)
        if self.contact_force_weights is not None:
            contact_force_weights = np.asarray(self.contact_force_weights, dtype=np.float32)
            if contact_force_weights.shape != (self.num_contact_points,):
                raise ValueError(
                    f"Expected contact_force_weights shape ({self.num_contact_points},), "
                    f"got {contact_force_weights.shape}."
                )
        self._contact_force_weights_np = contact_force_weights

    def set_robot(self, robot: "Robot"):
        self.robot = robot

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
        self.contact_force_weights_wp = wp.from_numpy(
            self._contact_force_weights_np,
            dtype=wp.float32,
            device=device,
        )
        self._signed_dists = wp.empty((batch_size, self.num_contact_points), dtype=wp.float32, device=device)
        self._sdf_query_normals = wp.empty((batch_size, self.num_contact_points), dtype=wp.vec3, device=device)
        self._sdf_normals = wp.empty((batch_size, self.num_contact_points), dtype=wp.vec3, device=device)
        self._sdf_closest_points = wp.empty((batch_size, self.num_contact_points), dtype=wp.vec3, device=device)
        self._normal_jacobians = wp.empty((batch_size, self.num_contact_points), dtype=wp.mat33, device=device)
        self._contact_points_world = wp.empty(
            (batch_size, self.num_contact_points), dtype=wp.vec3, device=device, requires_grad=True
        )
        self._direct_residual_buf = wp.empty((batch_size, self.residual_dim), dtype=wp.float32, device=device)

    @property
    def residual_dim(self) -> int:
        return 6

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """Its contacts' staged queries: four vec4s a contact (`stage`)."""
        return layout.shared_memory(4 * self.num_contact_points, 0)

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Each contact's point and link, its force, the rows' weights and the scene."""
        points, links = self.local_contact_points, self.contact_points_link_indices
        values = layout.var_values
        if self.points_var_key is not None:  # another variable's contacts, data the kernel reads
            contacts = values.get(self.points_var_key) if values is not None and self.points_var_key in values else None
            points, links = (contacts.points, contacts.link_indices) if contacts is not None else (None, None)
        if points is None or links is None or self.robot is None:
            return None
        scene = self.warp_meshes
        if not isinstance(scene, WarpScene) or not scene.key or scene.device != state.device:
            return None
        if self.robot.spec is not state.spec:
            return None
        self._ensure_allocation(state)
        args = _ClosureArgs()
        args.points, args.links = points, links
        args.force, args.weight = self.contact_force_weights_wp, self.residual_weight
        args.scenes, args.d = scene.num_scenes, scene.data
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """The contacts and the scene's groups (its closest-point query)."""
        return self.num_contact_points, self.warp_meshes.key

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """The net wrench's six rows: each contact's force along the scene's unit normal at its world point."""
        C, groups = static
        closest, add, P, GRAD = scene_closest_func(groups), layout.add(), layout.Points, layout.accumulate != "cost"
        M3, M44 = wp.types.matrix((3, layout.columns), wp.float32), wp.types.matrix((4, 4), wp.float32)

        def value(p: Any, k: Any, scene: int, c: int) -> M44:  # contact c's unit normal, its derivative, world point
            b = k.problem // wp.max(1, k.num_problems // p.points.shape[0])
            T, _Jp, _Jr = link_pose(k, p.links[b, c])
            x = se3_apply_func(T, p.points[b, c])
            h = closest(p.d, x, wp.static(MAX_DIST), scene, True, True)  # the scene's normal (or closest direction)
            n = wp.vec3()
            if wp.length(h.normal) > 1.0e-10:
                n = wp.normalize(h.normal)
            elif wp.length(x - h.closest) > 1.0e-10:
                n = wp.normalize(x - h.closest) * wp.where(h.dist < 0.0, -1.0, 1.0)
            U = h.normal_jacobian
            return M44(
                n[0], n[1], n[2], U[0, 0], U[0, 1], U[0, 2], U[1, 0], U[1, 1], U[1, 2], U[2, 0], U[2, 1], U[2, 2],
                x[0], x[1], x[2], 0.0
            )  # fmt: skip

        stage, get = layout.stage(value, C, _ClosureArgs, static, width=4)

        def residuals(
            p: _ClosureArgs, k: Any, s: layout.Sums, shared_vec4: layout.shared_vec4, shared_int: layout.shared_int
        ) -> layout.Sums:
            b = k.problem // wp.max(1, k.num_problems // p.points.shape[0])
            scene = wp.min(k.problem // wp.max(1, k.num_problems // p.scenes), p.scenes - 1)
            stage(p, k, scene, shared_vec4)
            F, tau, JF, JT = wp.vec3(), wp.vec3(), M3(), M3()  # the net force and torque, their derivatives
            for c in range(C):
                a0 = get(p, k, scene, shared_vec4, 4 * c)
                a3 = get(p, k, scene, shared_vec4, 4 * c + 3)
                x = wp.vec3(a3[0], a3[1], a3[2])
                f = wp.vec3(a0[0], a0[1], a0[2]) * p.force[c]
                F += f
                tau += wp.cross(x, f)
                if wp.static(GRAD):  # d cross(x, f) = cross(dx, f) + cross(x, df)
                    a1 = get(p, k, scene, shared_vec4, 4 * c + 1)
                    a2 = get(p, k, scene, shared_vec4, 4 * c + 2)
                    U = wp.mat33(a0[3], a1[0], a1[1], a1[2], a1[3], a2[0], a2[1], a2[2], a2[3])
                    J = link_points_done(k, link_points(k, P(), p.links[b, c], 1.0, x))  # the point's derivative
                    df = (U * p.force[c]) * J
                    JF += df
                    JT += wp.skew(x) * df - wp.skew(f) * J
            wf, wt = wp.vec3(p.weight[0], p.weight[1], p.weight[2]), wp.vec3(p.weight[3], p.weight[4], p.weight[5])
            s = add(s, k, wp.cw_mul(wf, F), wp.diag(wf) * JF)
            return add(s, k, wp.cw_mul(wt, tau), wp.diag(wt) * JT, -1, 3)  # (logical rows 3-5)

        return residuals

    def _transform_contact_points(
        self,
        var: "RobotState",
        local_contact_points: wp.array,
        contact_points_link_indices: wp.array,
    ) -> wp.array:
        batch_size = var.batch_size
        num_links = self.robot.spec.num_links
        device = var.q.device

        wp.launch(
            kernel=_transform_contact_points_kernel,
            dim=(batch_size, self.num_contact_points),
            inputs=[
                var.T_world_link.reshape((batch_size, num_links)),
                local_contact_points,
                contact_points_link_indices,
            ],
            outputs=[self._contact_points_world],
            device=device,
        )

        return self._contact_points_world

    def _compute_contact_normals(
        self, contact_points_world: wp.array, scene_offsets: wp.array, query: Optional[tuple] = None
    ) -> wp.array:
        """Get unit contact normals; reuse a supplied (distance, normal, closest-point) `query`."""
        if query is None:
            self.warp_meshes.query_sdf(
                contact_points_world,
                scene_offsets,
                out_signed_dists=self._signed_dists,
                out_normals=self._sdf_query_normals,
                out_closest_points=self._sdf_closest_points,
            )
            query = (self._signed_dists, self._sdf_query_normals, self._sdf_closest_points)
        signed_dists, query_normals, closest_points = query
        wp.launch(
            kernel=_stabilize_contact_normals_kernel,
            dim=(contact_points_world.shape[0], self.num_contact_points),
            inputs=[contact_points_world, query_normals, closest_points, signed_dists, True],
            outputs=[self._sdf_normals],
            device=contact_points_world.device,
        )
        return self._sdf_normals

    def _compute_normal_jacobians(self, contact_points_world: wp.array, scene_offsets: wp.array) -> wp.array:
        self.warp_meshes.query_sdf(
            contact_points_world,
            scene_offsets,
            out_signed_dists=self._signed_dists,
            out_normals=self._sdf_query_normals,
            out_closest_points=self._sdf_closest_points,
            out_normal_jacobians=self._normal_jacobians,
        )
        return self._normal_jacobians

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

        shared = self.distance_term.last_query if self.distance_term is not None else None
        if shared is not None and shared[0] is var_values:  # the distance term queried these contacts just before
            _, contact_points_world, signed_dists, query_normals, closest_points = shared
            query = (signed_dists, query_normals, closest_points)
        else:
            query = None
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

        sdf_scene_offsets = scene_offsets if scene_offsets is not None else _scene_offsets_for(self, var.batch_size)
        normals = self._compute_contact_normals(contact_points_world, sdf_scene_offsets, query)

        kernel_device = out_residual.device if out_residual is not None else self._device
        if out_residual is None:
            out_residual = wp.empty((var.batch_size, self.residual_dim), dtype=wp.float32, device=kernel_device)
            row_offset = 0

        wp.launch(
            kernel=compute_force_closure_residual_kernel,
            dim=var.batch_size,
            inputs=[
                contact_points_world,
                normals,
                self.contact_force_weights_wp,
                self.residual_weight,
                row_offset,
            ],
            outputs=[out_residual],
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
    ):
        col_offset = var_values.tangent_offset(self.var_key)
        var = var_values.get(self.var_key)
        self._ensure_allocation(var)
        if not var.is_motion_subspace_computed:
            var = self.robot.compute_motion_subspace(var)

        self.compute_weighted_residual(
            var_values,
            local_contact_points=local_contact_points,
            contact_points_link_indices=contact_points_link_indices,
            scene_offsets=scene_offsets,
            out_residual=self._direct_residual_buf,
        )

        if out_gradient is None:
            wp.launch(
                kernel=_compute_force_closure_cost_kernel,
                dim=var.batch_size,
                inputs=[self._direct_residual_buf],
                outputs=[out_cost],
                device=self._device,
            )
            return

        shared = self.distance_term.last_query if self.distance_term is not None else None
        contact_points_world = (
            shared[1] if shared is not None and shared[0] is var_values else self._contact_points_world
        )
        normals = self._sdf_normals
        sdf_scene_offsets = scene_offsets if scene_offsets is not None else _scene_offsets_for(self, var.batch_size)
        normal_jacobians = self._compute_normal_jacobians(
            contact_points_world,
            sdf_scene_offsets,
        )

        if contact_points_link_indices is not None:
            link_indices = contact_points_link_indices
        elif self.points_var_key is not None:
            link_indices = var_values.get(self.points_var_key).link_indices
        else:
            link_indices = self.contact_points_link_indices

        spec_tensors = var.spec_tensors
        wp.launch(
            kernel=_compute_force_closure_cost_and_gradient_kernel,
            dim=(var.batch_size, var.tangent_dim),
            inputs=[
                contact_points_world,
                normals,
                normal_jacobians,
                self.contact_force_weights_wp,
                link_indices,
                var.S_world,
                var.T_world_base.flatten(),
                spec_tensors.link_ancestor_joints_mask,
                spec_tensors.column_joint_starts,
                spec_tensors.column_joint_indices,
                spec_tensors.column_joint_weights,
                var.has_floating_base,
                self.residual_weight,
                self._direct_residual_buf,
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
                var, self.local_contact_points, self.contact_points_link_indices
            )
            contact_points_link_indices = self.contact_points_link_indices
        else:
            raise ValueError(
                "Contact data not provided. Pass local_contact_points and contact_points_link_indices "
                "as arguments or set them on the term."
            )

        sdf_scene_offsets = scene_offsets if scene_offsets is not None else _scene_offsets_for(self, var.batch_size)
        normals = self._compute_contact_normals(contact_points_world, sdf_scene_offsets)
        normal_jacobians = self._compute_normal_jacobians(
            contact_points_world,
            sdf_scene_offsets,
        )

        link_indices = contact_points_link_indices
        total_dofs = var.tangent_dim
        kernel_device = out_jacobian.device if out_jacobian is not None else self._device
        if out_jacobian is None:
            out_jacobian = wp.zeros(
                (var.batch_size, self.residual_dim, total_dofs),
                dtype=wp.float32,
                device=kernel_device,
            )
            row_offset = 0

        spec_tensors = var.spec_tensors
        wp.launch(
            kernel=_compute_force_closure_task_weighted_jacobian_kernel,
            dim=(var.batch_size, self.residual_dim, total_dofs),
            inputs=[
                self._contact_points_world,
                normals,
                normal_jacobians,
                self.contact_force_weights_wp,
                link_indices,
                var.S_world,
                var.T_world_base.flatten(),
                spec_tensors.link_ancestor_joints_mask,
                spec_tensors.column_joint_starts,
                spec_tensors.column_joint_indices,
                spec_tensors.column_joint_weights,
                var.has_floating_base,
                self.residual_weight,
                row_offset,
            ],
            outputs=[out_jacobian],
            device=kernel_device,
        )
        return out_jacobian


@wp.struct
class _ClosureArgs:
    points: wp.array2d(dtype=wp.vec3)  # each problem's contacts: on their links' frames, the links
    links: wp.array2d(dtype=wp.int32)
    force: wp.array1d(dtype=wp.float32)  # each contact's force along its normal
    weight: wp.array1d(dtype=wp.float32)
    scenes: int
    d: SceneData


__all__ = ["ForceClosureCost"]
