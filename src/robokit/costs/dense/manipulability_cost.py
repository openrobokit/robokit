# pyright: reportCallIssue=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
"""Single-frame Yoshikawa manipulability term."""

from typing import Any, Optional, Union

import numpy as np
import warp as wp

from robokit.costs.robot_cost import RobotCost
from robokit.opt.fused import FusedCost, FusedLayout, entry
from robokit.opt.optimizer import Context
from robokit.opt.var_values import VarValues
from robokit.robo.fused import fused_robot, joint_pose, link_pose
from robokit.robo.robot import Robot
from robokit.utils.warp_utils import vector_constant, wp_device_type, wp_vec6, wp_vec7
from robokit.xform.warp.rotation_conversions import quaternion_apply_func


# --- term -------------------------------------------------------------------
class ManipulabilityCost(RobotCost, FusedCost):
    """Maximize Yoshikawa `sqrt(det(J @ J.T))` of the translational Jacobian at `frame_index`; base columns stay zero.

    Example:
        >>> import numpy as np
        >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
        >>> from robokit.costs.cost import VarKey
        >>> from robokit.opt.var_values import VarValues
        >>> from robokit.robo.robot import Robot
        >>> robot = Robot.load(load_robot_description("ur10_description"))
        >>> frame_index = robot.spec.link_names.index("ee_link")
        >>> random_q = wp.from_numpy(np.array([[-0.5, 0.3, -0.2, 0.4, -0.1, 0.25]], dtype=np.float32), dtype=wp.float32)
        >>> state = robot.state(q=random_q)
        >>> task = ManipulabilityCost(robot, frame_index, weight=0.01)
        >>> task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy().shape[1] == 1
        True
        >>> task.compute_weighted_jacobian(VarValues({VarKey.ROBOT: state})).numpy().shape[1] == 1
        True
    """

    def __init__(
        self,
        robot: Optional[Robot] = None,
        frame_index: Optional[Union[int, Context]] = None,
        weight: float = 0.01,
        epsilon: float = 1e-6,
    ):
        self.weight = float(weight)
        self.epsilon = float(epsilon)
        self.robot: Optional[Robot] = robot
        self.frame_index = frame_index
        self.device = None
        # keep weight on the device so graph replay can use updates
        self.weight_wp: Optional[wp.array] = None

    def set_weight(self, weight: float):
        """Update the manipulability weight in-place (live-tunable, CUDA-graph safe)."""
        self.weight = float(weight)
        if self.weight_wp is not None:
            self.weight_wp.assign([self.weight])

    def _weight_array(self, device: wp_device_type) -> wp.array:
        if self.weight_wp is None:
            self.weight_wp = wp.array([self.weight], dtype=wp.float32, device=device)
        return self.weight_wp

    @property
    def residual_dim(self) -> int:
        return 1

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Each joint's axis, the weight and epsilon (None: another robot, not one link, or a mimic's)."""
        spec = state.spec
        if self.robot is None or self.robot.spec is not spec or not isinstance(self.frame_index, (int, np.integer)):
            return None
        link = int(self.frame_index)
        chain = tuple(np.flatnonzero(spec.link_ancestor_actuated_joints_mask[link]).tolist())
        if chain and chain[-1] >= spec.num_actuated_joints:  # a mimic joint moves it: its column is not folded here
            return None
        args = _ManipulabilityArgs()
        args.axis = wp.array(spec.actuated_joint_axes.astype(np.float32), dtype=wp.vec3, device=state.device)
        args.weight, args.epsilon = self._weight_array(state.device), self.epsilon
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """The link, its chain (the joints moving it, root first) and each one's kind (1: prismatic)."""
        spec, link = state.spec, int(self.frame_index)
        chain, j = [], int(spec.link_parent_actuated_joint_indices[link])
        while j >= 0:  # (up from the link, then reversed: not the joints' index order)
            chain.append(j)
            j = int(spec.parent_actuated_joint_indices[j])
        chain = tuple(reversed(chain))
        return link, chain, tuple(int(spec.actuated_joint_types[j] == 1) for j in chain)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """One row every thread alike, r = w / (sqrt(det(J Jᵀ)) + eps), J the link's position Jacobian (its chain's)."""
        link, chain, kinds = static
        NC, CHAIN, PRISMATIC = len(chain), vector_constant(chain), vector_constant(kinds)
        add = layout.add(columns=chain)
        MC, VC = wp.types.matrix((max(NC, 1), 3), wp.float32), wp.types.vector(max(NC, 1), wp.float32)
        # each joint's world origin and axis
        prepare, read = fused_robot(layout).joint_values(layout, _joint_origin_axis)

        def residuals(p: _ManipulabilityArgs, k: Any, s: layout.Sums) -> layout.Sums:
            T, _Jp, _Jr = link_pose(k, link)
            x = wp.vec3(T[0], T[1], T[2])
            # J's column i: a_i = w_i x (x - o_i) (prismatic: w_i), w_i and o_i joint i's world axis and origin
            a, w = MC(), MC()
            A, own = wp_vec6(), prepare(p, k)  # A: J Jᵀ's upper triangle
            for i in range(wp.static(NC)):
                ow = read(p, k, own, CHAIN[i])
                o, wi = wp.vec3(ow[0], ow[1], ow[2]), wp.vec3(ow[3], ow[4], ow[5])
                ai = wi
                if PRISMATIC[i] == 0:
                    ai = wp.cross(wi, x - o)
                A += wp_vec6(ai[0] * ai[0], ai[0] * ai[1], ai[0] * ai[2], ai[1] * ai[1], ai[1] * ai[2], ai[2] * ai[2])
                for r in range(3):
                    a[i, r] = ai[r]
                    w[i, r] = wi[r]
            det = _compute_det_3x3_func(A[0], A[1], A[2], A[1], A[3], A[4], A[2], A[4], A[5])
            manip = wp.sqrt(wp.max(0.0, det))
            adj = wp.mat33(
                A[3] * A[5] - A[4] * A[4], A[2] * A[4] - A[1] * A[5], A[1] * A[4] - A[2] * A[3],
                A[2] * A[4] - A[1] * A[5], A[0] * A[5] - A[2] * A[2], A[1] * A[2] - A[0] * A[4],
                A[1] * A[4] - A[2] * A[3], A[1] * A[2] - A[0] * A[4], A[0] * A[3] - A[1] * A[1],
            )  # fmt: skip
            # d det(A) / 2 dq_c = a_c · Σ_{i<c} g_i x w_i - w_c · Σ_{i<c} a_i x g_i (g_i = adj(A) a_i; prismatic: no w)
            P, Q, dd = wp.vec3(), wp.vec3(), VC()  # Σ_{i<c} g_i x w_i, Σ_{i<c} a_i x g_i, each column's d det(A) / 2
            for c in range(wp.static(NC)):
                ac, wc = wp.vec3(a[c, 0], a[c, 1], a[c, 2]), wp.vec3(w[c, 0], w[c, 1], w[c, 2])
                gc = adj * ac
                dd[c] = wp.dot(ac, P)
                if PRISMATIC[c] == 0:
                    dd[c] -= wp.dot(wc, Q)
                    P += wp.cross(gc, wc)
                Q += wp.cross(ac, gc)
            gs = float(0.0)  # dr / (d det(A) / 2)
            if det > 0.0:
                gs = -p.weight[0] / ((manip + p.epsilon) * (manip + p.epsilon)) / manip
            _q, dr = entry(k, CHAIN[0])  # (the derivative along each chain joint's entry)
            dr = dr * (gs * dd[0])
            for c in range(1, wp.static(NC)):
                _q, e = entry(k, CHAIN[c])
                dr += e * (gs * dd[c])
            return add(s, k, p.weight[0] / (manip + p.epsilon), dr)

        return residuals

    def compute_weighted_residual(
        self, var_values: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        var = var_values.get(self.var_key)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)
        if not var.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(var)
        kernel_device = out_residual.device if out_residual is not None else var.q.device
        batch_size = var.batch_size
        if out_residual is None:
            out_residual = wp.zeros((batch_size, self.residual_dim), dtype=wp.float32, device=kernel_device)
            row_offset = 0

        wp.launch(
            kernel=compute_manipulability_residual_kernel,
            dim=batch_size,
            inputs=[
                var.S_world,
                var.T_world_link,
                var.spec_tensors.link_ancestor_joints_mask,
                var.spec_tensors.joints_to_actuated_mapping,
                self.frame_index,
                self.robot.spec.num_actuated_joints,
                self.epsilon,
                self._weight_array(kernel_device),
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
        kernel_device = out_jacobian.device if out_jacobian is not None else var.q.device
        batch_size = var.batch_size
        if out_jacobian is None:
            out_jacobian = wp.zeros(
                (batch_size, self.residual_dim, var.tangent_dim), dtype=wp.float32, device=kernel_device
            )
            row_offset = 0
        num_actuated = self.robot.spec.num_actuated_joints
        base_dim = 6 if bool(var.has_floating_base) else 0

        wp.launch(
            kernel=compute_manipulability_jacobian_kernel,
            dim=(batch_size, num_actuated),
            inputs=[
                var.S_world,
                var.T_world_link,
                var.spec_tensors.link_ancestor_joints_mask,
                var.spec_tensors.joints_to_actuated_mapping,
                var.spec_tensors.parent_joint_indices,
                self.frame_index,
                num_actuated,
                base_dim,
                self.epsilon,
                self._weight_array(kernel_device),
                row_offset,
                col_offset,
            ],
            outputs=[out_jacobian],
            device=kernel_device,
        )
        return out_jacobian


# --- device code ------------------------------------------------------------
@wp.func
def _compute_det_3x3_func(
    a00: float,
    a01: float,
    a02: float,
    a10: float,
    a11: float,
    a12: float,
    a20: float,
    a21: float,
    a22: float,
) -> float:
    """Compute determinant of 3x3 matrix."""
    return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)


@wp.func
def _compute_end_effector_jacobian_column_func(
    S_world: wp.array3d(dtype=wp.float32),
    joints_to_actuated: wp.array2d(dtype=wp.float32),
    ancestor_mask: wp.array2d(dtype=wp.bool),
    batch_idx: int,
    link_idx: int,
    act_idx: int,
    p: wp.vec3,
) -> wp.vec3:
    """End-effector translational Jacobian column for actuated DOF `act_idx`: v + w x p."""
    num_joints = S_world.shape[2]
    v = wp.vec3(0.0, 0.0, 0.0)
    w = wp.vec3(0.0, 0.0, 0.0)
    for joint_idx in range(num_joints):
        if ancestor_mask[link_idx, joint_idx]:
            jw = joints_to_actuated[joint_idx, act_idx]
            if jw != 0.0:
                v = (
                    v
                    + wp.vec3(
                        S_world[batch_idx, 0, joint_idx],
                        S_world[batch_idx, 1, joint_idx],
                        S_world[batch_idx, 2, joint_idx],
                    )
                    * jw
                )
                w = (
                    w
                    + wp.vec3(
                        S_world[batch_idx, 3, joint_idx],
                        S_world[batch_idx, 4, joint_idx],
                        S_world[batch_idx, 5, joint_idx],
                    )
                    * jw
                )
    return v + wp.cross(w, p)


@wp.kernel
def compute_manipulability_residual_kernel(
    S_world: wp.array3d(dtype=wp.float32),  # [batch, 6, num_joints]
    T_world_link: wp.array2d(dtype=wp_vec7),  # [batch, num_links]
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    joints_to_actuated: wp.array2d(dtype=wp.float32),
    target_link_index: int,
    num_actuated: int,
    epsilon: float,
    weight: wp.array1d(dtype=wp.float32),
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    T = T_world_link[batch_idx, target_link_index]
    p = wp.vec3(T[0], T[1], T[2])

    jjt_00 = float(0.0)
    jjt_01 = float(0.0)
    jjt_02 = float(0.0)
    jjt_11 = float(0.0)
    jjt_12 = float(0.0)
    jjt_22 = float(0.0)

    for act_idx in range(num_actuated):
        a = _compute_end_effector_jacobian_column_func(
            S_world, joints_to_actuated, link_ancestor_joints_mask, batch_idx, target_link_index, act_idx, p
        )
        jjt_00 = jjt_00 + a[0] * a[0]
        jjt_01 = jjt_01 + a[0] * a[1]
        jjt_02 = jjt_02 + a[0] * a[2]
        jjt_11 = jjt_11 + a[1] * a[1]
        jjt_12 = jjt_12 + a[1] * a[2]
        jjt_22 = jjt_22 + a[2] * a[2]

    det_jjt = _compute_det_3x3_func(jjt_00, jjt_01, jjt_02, jjt_01, jjt_11, jjt_12, jjt_02, jjt_12, jjt_22)
    manip = wp.sqrt(wp.max(0.0, det_jjt))
    out_residual[batch_idx, row_offset] = weight[0] / (manip + epsilon)


@wp.kernel
def compute_manipulability_jacobian_kernel(
    S_world: wp.array3d(dtype=wp.float32),  # [batch, 6, num_joints]
    T_world_link: wp.array2d(dtype=wp_vec7),  # [batch, num_links]
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    joints_to_actuated: wp.array2d(dtype=wp.float32),
    parent_joint_indices: wp.array1d(dtype=wp.int32),
    target_link_index: int,
    num_actuated: int,
    base_dim: int,
    epsilon: float,
    weight: wp.array1d(dtype=wp.float32),
    row_offset: int,
    col_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),  # [batch, residual_dim, total_dofs]
):
    batch_idx, dq_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]  # derivative w.r.t. actuated DOF dq_idx
    num_joints = S_world.shape[2]

    T = T_world_link[batch_idx, target_link_index]
    p = wp.vec3(T[0], T[1], T[2])
    # d(link position)/dq_dq_idx = end-effector Jacobian column dq_idx
    dp = _compute_end_effector_jacobian_column_func(
        S_world, joints_to_actuated, link_ancestor_joints_mask, batch_idx, target_link_index, dq_idx, p
    )

    jjt_00 = float(0.0)
    jjt_01 = float(0.0)
    jjt_02 = float(0.0)
    jjt_11 = float(0.0)
    jjt_12 = float(0.0)
    jjt_22 = float(0.0)

    dA_00 = float(0.0)
    dA_01 = float(0.0)
    dA_02 = float(0.0)
    dA_11 = float(0.0)
    dA_12 = float(0.0)
    dA_22 = float(0.0)

    for act_idx in range(num_actuated):
        v_k = wp.vec3(0.0, 0.0, 0.0)
        w_k = wp.vec3(0.0, 0.0, 0.0)
        dv_k = wp.vec3(0.0, 0.0, 0.0)  # d(v_k)/dq_dq_idx
        dw_k = wp.vec3(0.0, 0.0, 0.0)  # d(w_k)/dq_dq_idx

        for joint_idx in range(num_joints):
            if link_ancestor_joints_mask[target_link_index, joint_idx]:
                jw = joints_to_actuated[joint_idx, act_idx]
                if jw != 0.0:
                    v_j = wp.vec3(
                        S_world[batch_idx, 0, joint_idx],
                        S_world[batch_idx, 1, joint_idx],
                        S_world[batch_idx, 2, joint_idx],
                    )
                    w_j = wp.vec3(
                        S_world[batch_idx, 3, joint_idx],
                        S_world[batch_idx, 4, joint_idx],
                        S_world[batch_idx, 5, joint_idx],
                    )
                    v_k = v_k + v_j * jw
                    w_k = w_k + w_j * jw

                    # d(S_joint)/dq = sum over ancestors of joint mapped to dq_idx of ad_{S_ancestor} S_joint
                    dvj = wp.vec3(0.0, 0.0, 0.0)
                    dwj = wp.vec3(0.0, 0.0, 0.0)
                    ancestor = parent_joint_indices[joint_idx]
                    while ancestor >= 0:
                        aw = joints_to_actuated[ancestor, dq_idx]
                        if aw != 0.0:
                            v_a = wp.vec3(
                                S_world[batch_idx, 0, ancestor],
                                S_world[batch_idx, 1, ancestor],
                                S_world[batch_idx, 2, ancestor],
                            )
                            w_a = wp.vec3(
                                S_world[batch_idx, 3, ancestor],
                                S_world[batch_idx, 4, ancestor],
                                S_world[batch_idx, 5, ancestor],
                            )
                            dvj = dvj + (wp.cross(w_a, v_j) + wp.cross(v_a, w_j)) * aw
                            dwj = dwj + wp.cross(w_a, w_j) * aw
                        ancestor = parent_joint_indices[ancestor]
                    dv_k = dv_k + dvj * jw
                    dw_k = dw_k + dwj * jw

        a = v_k + wp.cross(w_k, p)
        # d(a_k)/dq = d(v_k) + d(w_k) x p + w_k x d(p)
        da = dv_k + wp.cross(dw_k, p) + wp.cross(w_k, dp)

        jjt_00 = jjt_00 + a[0] * a[0]
        jjt_01 = jjt_01 + a[0] * a[1]
        jjt_02 = jjt_02 + a[0] * a[2]
        jjt_11 = jjt_11 + a[1] * a[1]
        jjt_12 = jjt_12 + a[1] * a[2]
        jjt_22 = jjt_22 + a[2] * a[2]

        dA_00 = dA_00 + 2.0 * a[0] * da[0]
        dA_11 = dA_11 + 2.0 * a[1] * da[1]
        dA_22 = dA_22 + 2.0 * a[2] * da[2]
        dA_01 = dA_01 + da[0] * a[1] + a[0] * da[1]
        dA_02 = dA_02 + da[0] * a[2] + a[0] * da[2]
        dA_12 = dA_12 + da[1] * a[2] + a[1] * da[2]

    det_jjt = _compute_det_3x3_func(jjt_00, jjt_01, jjt_02, jjt_01, jjt_11, jjt_12, jjt_02, jjt_12, jjt_22)
    if det_jjt <= 0.0:
        return

    manip = wp.sqrt(det_jjt)
    dres_dmanip = -weight[0] / ((manip + epsilon) * (manip + epsilon))
    dmanip_ddet = 0.5 / manip

    ddet_00 = jjt_11 * jjt_22 - jjt_12 * jjt_12
    ddet_11 = jjt_00 * jjt_22 - jjt_02 * jjt_02
    ddet_22 = jjt_00 * jjt_11 - jjt_01 * jjt_01
    ddet_01 = -2.0 * (jjt_01 * jjt_22 - jjt_12 * jjt_02)
    ddet_02 = 2.0 * (jjt_01 * jjt_12 - jjt_11 * jjt_02)
    ddet_12 = -2.0 * (jjt_00 * jjt_12 - jjt_01 * jjt_02)

    ddet_dq = ddet_00 * dA_00 + ddet_11 * dA_11 + ddet_22 * dA_22 + ddet_01 * dA_01 + ddet_02 * dA_02 + ddet_12 * dA_12

    col = col_offset + base_dim + dq_idx
    out_jacobian[batch_idx, row_offset, col] = dres_dmanip * dmanip_ddet * ddet_dq


@wp.struct
class _ManipulabilityArgs:
    axis: wp.array1d(dtype=wp.vec3)  # each joint's axis
    weight: wp.array1d(dtype=wp.float32)
    epsilon: float


def _joint_origin_axis(p: _ManipulabilityArgs, x: Any, j: int) -> wp_vec6:
    """Joint j's world origin, then its world axis."""
    T = joint_pose(x, j)
    w = quaternion_apply_func(wp.vec4(T[3], T[4], T[5], T[6]), p.axis[j])
    return wp_vec6(T[0], T[1], T[2], w[0], w[1], w[2])
