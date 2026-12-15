# pyright: reportCallIssue=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import warp as wp

from robokit.costs.robot_cost import RobotCost
from robokit.lie.se3_kernels import se3_adjoint_func
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.var_values import VarValues
from robokit.robo.fused import fused_robot, joint_pose, link_points, link_points_done
from robokit.robo.robot import Robot
from robokit.robo.robot_kernels import compute_body_com_world_func, compute_link_com_world_func
from robokit.utils.warp_utils import vector_constant, wp_device_type, wp_vec6, wp_vec7


# --- term -------------------------------------------------------------------
class ComPositionCost(RobotCost, FusedCost):
    """Penalize world-frame CoM target error using mass-weighted link CoM positions and their analytic Jacobians.

    Example:
        >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
        >>> from robokit.robo.robot import Robot
        >>> robot = Robot.load(load_robot_description("g1_description"))
        >>> task = ComPositionCost(robot=robot, target_com_position=np.zeros(3), weight=1.0)
        >>> task.residual_dim
        3
    """

    def __init__(
        self,
        robot: Optional[Robot] = None,
        target_com_position: Optional[np.ndarray] = None,
        weight: Union[float, Sequence[float]] = 1.0,
    ):
        self.robot: Optional[Robot] = None
        self.device = None
        self.set_target(np.zeros(3, dtype=np.float32) if target_com_position is None else target_com_position)
        self.set_weight(weight)
        if robot is not None:
            self.set_robot(robot)

    def set_target(self, target: np.ndarray):
        """Update CoM targets while retaining allocated buffers and captured graphs.

        Example:
            >>> task = ComPositionCost(target_com_position=np.zeros(3))
            >>> task.set_target(np.array([0.1, 0.0, 0.8]))
            >>> task.target_com_position.shape
            (3,)
        """
        target = np.asarray(target, dtype=np.float32)
        if target.ndim not in (1, 2) or target.shape[-1] != 3 or target.size == 0 or not np.isfinite(target).all():
            raise ValueError("CoM targets must be finite with shape (3,) or (batch, 3)")
        if self.device is not None and target.shape != self._target_com_np.shape:
            raise ValueError("CoM target shape cannot change after buffers are allocated")
        self.target_com_position = target.copy()
        self._target_com_np = self.target_com_position
        if self.device is not None:
            self.target_com.assign(self._target_com_np.reshape(-1, 3))

    def set_weight(self, weight: Union[float, Sequence[float]]):
        """Update the three CoM residual weights in place.

        Example:
            >>> task = ComPositionCost(target_com_position=np.zeros(3))
            >>> task.set_weight([1.0, 1.0, 0.0])
            >>> task.weight
            [1.0, 1.0, 0.0]
        """
        weights = np.full(3, weight, dtype=np.float32) if np.isscalar(weight) else np.asarray(weight, dtype=np.float32)
        if weights.shape != (3,) or not np.isfinite(weights).all():
            raise ValueError("CoM weights must be a finite scalar or three values")
        self.weight: Union[float, Sequence[float]] = weight
        self._weight_np = weights.copy()
        if self.device is not None:
            self.residual_weight.assign(self._weight_np)

    def set_robot(self, robot: Robot):
        self.robot = robot
        self._total_mass_inv = 1.0 / robot.spec.total_mass if robot.spec.total_mass > 0 else 0.0

    def _init_buffers(self, device: wp_device_type):
        self.device = device
        # (batch, 3); one row: every instance's
        self.target_com = wp.from_numpy(self._target_com_np.reshape(-1, 3), dtype=wp.float32, device=device)
        self.residual_weight = wp.from_numpy(self._weight_np, dtype=wp.float32, device=device)

    @property
    def residual_dim(self) -> int:
        return 3

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Each actuated joint's links as one body, its CoM on the joint's frame (the base's last)."""
        spec = state.spec
        if self.robot is None or self.robot.spec is not spec or spec.has_mimic_joints:  # (bodies on actuated joints)
            return None
        if self.device is None:
            self._init_buffers(state.device)
        args = _ComArgs()
        args.com = wp.array(self._bodies(spec)[0][:, :3].astype(np.float32), dtype=wp.vec3, device=state.device)
        args.target, args.weight, args.mass_inv = self.target_com, self.residual_weight, float(self._total_mass_inv)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """The joints moving the CoM (its Jacobian's only columns), each body's link and mass (the base's last)."""
        spec, (body, _, subtree_mass) = state.spec, self._bodies(state.spec)
        joint = spec.link_parent_actuated_joint_indices
        links = tuple(int(np.flatnonzero(joint == j)[0]) for j in (*range(spec.num_actuated_joints), -1))
        masses = tuple(float(m) for m in body[:, 3])
        return tuple(int(j) for j in np.flatnonzero(subtree_mass > 0)), links, masses

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """Three rows, r = W (target - c), J = -W dc, c = Σ m x / M over the bodies."""
        columns, links, masses = static
        NQ, LINK, MASS = len(links) - 1, vector_constant(links), vector_constant(masses, wp.float32)
        add, D, P = layout.add(columns=columns), layout.columns, layout.Points
        prepare, read = fused_robot(layout).joint_values(layout, _body_com)  # each body's CoM in the world

        def residuals(p: _ComArgs, k: Any, s: layout.Sums) -> layout.Sums:
            x = compute_link_com_world_func(joint_pose(k, -1), p.com[NQ])  # the base's body
            c = wp.vec3()  # Σ m x and its derivative's sums
            c += MASS[NQ] * x
            d = link_points(k, P(), LINK[NQ], MASS[NQ], x)
            own = prepare(p, k)
            for t in range(wp.static(NQ)):
                x = read(p, k, own, t)
                c += MASS[t] * x
                d = link_points(k, d, LINK[t], MASS[t], x)
            J = link_points_done(k, d)
            row = k.problem // wp.max(1, k.num_problems // p.target.shape[0])
            r = wp.vec3()
            for i in range(3):
                r[i] = p.weight[i] * (p.target[row, i] - c[i] * p.mass_inv)
                for col in range(wp.static(D)):
                    J[i, col] = -p.weight[i] * p.mass_inv * J[i, col]
            return add(s, k, r, J)

        return residuals

    @staticmethod
    def _bodies(spec: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each actuated joint's links as one body (CoM on its frame, mass; the base's last), its subtree, its mass."""
        nq, parent = spec.num_actuated_joints, spec.parent_actuated_joint_indices
        offset = spec.link_parent_actuated_joint_transforms_matrix
        mass = np.maximum(spec.link_masses, 0.0)
        com = np.einsum("lij,lj->li", offset[:, :3, :3], spec.link_local_com_positions) + offset[:, :3, 3]
        body = np.zeros((nq + 1, 4))
        np.add.at(body, spec.link_parent_actuated_joint_indices, np.c_[mass[:, None] * com, mass])
        body[:, :3] /= np.maximum(body[:, 3:], 1e-12)
        below = np.zeros((nq, nq), bool)  # each joint's subtree: itself and the joints below it
        for i in range(nq):
            j = i
            while j >= 0:
                below[j, i] = True
                j = parent[j]
        subtree_mass = below.astype(np.float64) @ body[:nq, 3]
        return body, below, subtree_mass

    def compute_weighted_residual(
        self, var_values: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        var = var_values.get(self.var_key)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)
        if self.device is None:
            self._init_buffers(var.q.device)
        batch_size = var.batch_size
        kernel_device = out_residual.device if out_residual is not None else self.device
        if out_residual is None:
            out_residual = wp.empty((batch_size, self.residual_dim), dtype=wp.float32, device=kernel_device)
            row_offset = 0

        spec_tensor = var.spec_tensors
        wp.launch(
            kernel=_com_position_residual_kernel,
            dim=batch_size,
            inputs=[
                var.T_world_link,
                spec_tensor.link_masses,
                spec_tensor.link_local_com_positions,
                self.target_com,
                self.residual_weight,
                wp.float32(self._total_mass_inv),
                row_offset,
            ],
            outputs=[out_residual],
            device=kernel_device,
        )
        return out_residual

    def compute_weighted_jacobian_analytic(
        self,
        var_values: VarValues,
        out_jacobian: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        col_offset = var_values.tangent_offset(self.var_key)
        if not var.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(var)
        if self.device is None:
            self._init_buffers(var.q.device)
        spec_tensor = var.spec_tensors
        kernel_device = out_jacobian.device if out_jacobian is not None else self.device
        batch_size = var.batch_size
        if out_jacobian is None:
            out_jacobian = wp.zeros(
                (batch_size, self.residual_dim, var.tangent_dim), dtype=wp.float32, device=kernel_device
            )
            row_offset = 0
        num_actuated = spec_tensor.joints_to_actuated_mapping.shape[1]

        wp.launch(
            kernel=_com_position_jacobian_kernel,
            dim=(batch_size, num_actuated),
            inputs=[
                var.S_world,
                var.T_world_link,
                var.T_world_base,
                spec_tensor.link_masses,
                spec_tensor.link_local_com_positions,
                spec_tensor.link_ancestor_joints_mask,
                spec_tensor.joints_to_actuated_mapping,
                var.has_floating_base,
                self.residual_weight,
                wp.float32(self._total_mass_inv),
                row_offset,
                col_offset,
            ],
            outputs=[out_jacobian],
            device=kernel_device,
        )
        return out_jacobian


# --- kernels ----------------------------------------------------------------
@wp.kernel
def _com_position_residual_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),
    link_masses: wp.array1d(dtype=wp.float32),
    link_local_com: wp.array1d(dtype=wp.vec3),
    target_com: wp.array2d(dtype=wp.float32),
    weight: wp.array1d(dtype=wp.float32),
    total_mass_inv: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    idx = wp.tid()
    com = compute_body_com_world_func(T_world_link, link_masses, link_local_com, total_mass_inv, idx)
    n_repeat = wp.max(1, T_world_link.shape[0] // target_com.shape[0])
    target_idx = idx // n_repeat
    target = wp.vec3(target_com[target_idx, 0], target_com[target_idx, 1], target_com[target_idx, 2])
    error = target - com

    for i in range(3):
        out_residual[idx, row_offset + i] = weight[i] * error[i]


@wp.kernel
def _com_position_jacobian_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_link: wp.array2d(dtype=wp_vec7),
    T_world_base: wp.array1d(dtype=wp_vec7),
    link_masses: wp.array1d(dtype=wp.float32),
    link_local_com: wp.array1d(dtype=wp.vec3),
    ancestor_mask: wp.array2d(dtype=wp.bool),
    joints_to_actuated: wp.array2d(dtype=wp.float32),
    has_floating_base: wp.bool,
    weight: wp.array1d(dtype=wp.float32),
    total_mass_inv: float,
    row_offset: int,
    col_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    instance, actuated_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]

    num_joints = S_world.shape[2]
    num_links = T_world_link.shape[1]
    base_col_offset = 6 if has_floating_base else 0

    # Visit descendant links only for joints mapped to this actuated column.
    j_col = wp.vec3(0.0, 0.0, 0.0)
    for joint_idx in range(num_joints):
        w = joints_to_actuated[joint_idx, actuated_idx]
        if w != 0.0:
            spatial_col = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for r in range(6):
                spatial_col[r] = S_world[instance, r, joint_idx] * w
            v = wp.vec3(spatial_col[0], spatial_col[1], spatial_col[2])
            omega = wp.vec3(spatial_col[3], spatial_col[4], spatial_col[5])
            for link_idx in range(num_links):
                m = link_masses[link_idx]
                if m > 0.0 and ancestor_mask[link_idx, joint_idx]:
                    com_world = compute_link_com_world_func(T_world_link[instance, link_idx], link_local_com[link_idx])
                    j_col += m * (v + wp.cross(omega, com_world))

    j_col = j_col * total_mass_inv

    col = col_offset + base_col_offset + actuated_idx
    for row in range(3):
        out_jacobian[instance, row_offset + row, col] = -weight[row] * j_col[row]

    # floating base columns
    if has_floating_base and actuated_idx < 6:
        unit_vec = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        unit_vec[actuated_idx] = 1.0
        spatial_twist = se3_adjoint_func(T_world_base[instance]) * unit_vec

        j_col_fb = wp.vec3(0.0, 0.0, 0.0)
        for link_idx in range(num_links):
            m = link_masses[link_idx]
            if m > 0.0:
                com_world = compute_link_com_world_func(T_world_link[instance, link_idx], link_local_com[link_idx])

                v_fb = wp.vec3(spatial_twist[0], spatial_twist[1], spatial_twist[2])
                omega_fb = wp.vec3(spatial_twist[3], spatial_twist[4], spatial_twist[5])
                v_com_fb = v_fb + wp.cross(omega_fb, com_world)
                j_col_fb += m * v_com_fb

        j_col_fb = j_col_fb * total_mass_inv

        fb_col = col_offset + actuated_idx
        for row in range(3):
            out_jacobian[instance, row_offset + row, fb_col] = -weight[row] * j_col_fb[row]


@wp.struct
class _ComArgs:
    com: wp.array1d(dtype=wp.vec3)  # each joint's links as one body: its CoM on the joint's frame; the base's last
    target: wp.array2d(dtype=wp.float32)
    weight: wp.array1d(dtype=wp.float32)
    mass_inv: float


def _body_com(p: _ComArgs, x: Any, j: int) -> wp.vec3:
    """Joint j's body's CoM in the world."""
    return compute_link_com_world_func(joint_pose(x, j), p.com[j])
