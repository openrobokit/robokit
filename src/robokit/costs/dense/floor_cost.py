# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportCallIssue=false
# pyright: reportAssignmentType=false
from typing import Any, Dict, Mapping, Optional, Union, cast

import numpy as np
import warp as wp

from robokit.costs.robot_cost import RobotCost
from robokit.lie.se3_kernels import se3_adjoint_func, se3_apply_func
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import Context, Packed
from robokit.opt.var_values import VarValues
from robokit.robo.fused import joint_pose, link_pose
from robokit.robo.robot import Robot
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import (
    resolve_device,
    wp_device_type,
    wp_vec6,
    wp_vec7,
)
from robokit.xform.warp.rotation_conversions import quaternion_apply_func


class FloorCost(RobotCost, FusedCost):
    """Keep the links' points above `z = height`: a row per body, `weight` times its deepest point's depth (4 deepest).

    Args:
        robot: The robot; None takes the state's at `resolve`.
        points: Each link's points in its frame, `{link name: (n, 3)}` (e.g. its mesh hull), or a `Context`.
        weight: The rows' weight.
        height: The floor's height.
        hold_weight: The weight holding each foot's joint where it landed (`anchor`), with contacts.
        name: The term's name.
        device: Its arrays' device; `resolve` takes the state's.

    Example:
        >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
        >>> from robokit.costs.cost import VarKey
        >>> robot = Robot.load(load_robot_description("ur10_description"))
        >>> term = FloorCost(robot, {"ee_link": np.zeros((1, 3))}, weight=10.0, height=2.0, device="cpu")
        >>> state = robot.state(q=wp.zeros((1, 6), dtype=wp.float32, device="cpu"))
        >>> residual = term.compute_weighted_residual(VarValues({VarKey.ROBOT: state}))
        >>> residual.numpy().round(3)  # 10 (2 - z): the link at z = 0.012 m
        array([[19.884]], dtype=float32)
    """

    row_bounds = True  # (a score's bounds: its rows' logical ones)
    height = Packed(0.0)  # (the floor's z)
    weight = Packed(1.0)
    hold_weight = Packed(0.0)
    contact = Packed(None, static=True)  # (its contact arrays: another bumps its version; its rows, its kernels)
    contact_of = Packed(None, static=True)
    contact_rows = Packed(None, static=True)
    anchor = Packed(None, static=True)
    foot_link = Packed(None, static=True)

    def __init__(
        self,
        robot: Optional[Robot] = None,
        points: Optional[Union[Mapping[str, np.ndarray], Context]] = None,
        weight: float = 1000.0,
        height: float = 0.0,
        hold_weight: float = 0.0,
        name: str = "",
        device: Optional[wp_device_type] = None,
    ):
        self.name, self.weight, self.height, self.points, self.hold_weight = name, weight, height, points, hold_weight
        self.robot, self.device, self.num_groups = None, device, 0  # (resolved once grouped: templates deep-copy)
        # a foot down (`contact`) puts its lowest body point on z = 0, its joint (`foot_link`'s origin) held at `anchor`
        self.contact = None
        self.contact_of = None
        self.contact_rows = None
        self.anchor = None
        self.foot_link = None  # each foot's link at its joint
        if robot is not None and points is not None and not isinstance(points, Context):
            self.set_robot(robot)

    def set_robot(self, robot: Robot):
        """Group the points by the joint moving them: one row each, the points on its frame and their links' too."""
        self.robot, spec = robot, robot.spec
        thread, offset = spec.link_parent_actuated_joint_indices, spec.link_parent_actuated_joint_transforms_matrix
        rows: Dict[int, list] = {}  # thread -> (link, point in the link's frame, point on the joint's)
        for name, pts in cast(Mapping[str, np.ndarray], self.points).items():
            if name in spec.link_names and len(pts):
                link, pts = spec.link_names.index(name), np.asarray(pts, np.float64).reshape(-1, 3)
                on_joint = pts @ offset[link, :3, :3].T + offset[link, :3, 3]
                rows.setdefault(int(thread[link]), []).extend((link, p, j) for p, j in zip(pts, on_joint))
        groups = sorted(rows)
        flat = [entry for g in groups for entry in rows[g]]
        self.num_groups = len(groups)
        if not flat:  # (inactive)
            return
        dev = self.device = resolve_device(self.device)
        self.thread = wp.array(np.array(groups, np.int32), dtype=wp.int32, device=dev)
        self.start = wp.array(
            np.cumsum([0] + [len(rows[g]) for g in groups]).astype(np.int32), dtype=wp.int32, device=dev
        )
        self.link = wp.array(np.array([e[0] for e in flat], np.int32), dtype=wp.int32, device=dev)
        body = np.repeat(np.arange(len(groups), dtype=np.int32), [len(rows[g]) for g in groups])  # each point's
        self.body = wp.array(body, dtype=wp.int32, device=dev)
        self.local = wp.array(np.array([e[1] for e in flat], np.float32), dtype=wp.vec3, device=dev)
        self.on_joint = wp.array(np.array([e[2] for e in flat], np.float32), dtype=wp.vec3, device=dev)
        box = np.array([[np.min([e[2] for e in rows[g]], 0), np.max([e[2] for e in rows[g]], 0)] for g in groups])
        self.centre = wp.array((box[:, 0] + box[:, 1]).astype(np.float32) / 2, dtype=wp.vec3, device=dev)
        self.half = wp.array((box[:, 1] - box[:, 0]).astype(np.float32) / 2, dtype=wp.vec3, device=dev)

    @property
    def active(self) -> bool:
        """Weighted (or holding feet on contacts), with points on the robot's links once it has one."""
        held = self.contact is not None and bool(self.hold_weight)
        return (bool(self.weight) or held) and (self.robot is None or self.num_groups > 0)

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Swap the points placeholder, then group them on the state's robot and device."""
        self.device = cast(RobotState, var_values.get(self.var_key)).device
        super().resolve(var_values, context)

    @property
    def residual_dim(self) -> int:
        return self.num_groups + (3 * self.foot_link.shape[0] if self.contact is not None else 0)

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Its bodies' points and boxes, its feet's contacts and anchors (None: no bodies, or on another device)."""
        if self.num_groups == 0 or self.thread.device != state.device:
            return None
        dev = state.device
        args = _FloorArgs()
        args.thread, args.start, args.point = self.thread, self.start, self.on_joint
        args.centre, args.half = self.centre, self.half
        args.weight, args.height = float(self.weight), float(self.height)
        args.has_contact = int(self.contact is not None)
        args.contact = self.contact if self.contact is not None else wp.zeros((1, 1), dtype=wp.int32, device=dev)
        args.contact_of = self.contact_of if self.contact_of is not None else wp.zeros(1, dtype=wp.int32, device=dev)
        args.rows = self.contact_rows if self.contact_rows is not None else wp.zeros(1, dtype=wp.int32, device=dev)
        args.anchor = self.anchor if self.anchor is not None else wp.zeros((1, 1), dtype=wp.vec3, device=dev)
        args.hold_weight = float(self.hold_weight)
        args.link, args.local, args.body = self.link, self.local, self.body
        args.foot_link = self.foot_link if self.foot_link is not None else wp.zeros(0, dtype=wp.int32, device=dev)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """Its bodies' count."""
        return (self.num_groups,)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """The 4 deepest bodies' lowest points (off a foot down), a row each; each foot's rows (contacts)."""
        D, K = layout.columns, layout.thread_type
        VD = wp.types.vector(D, wp.float32)
        add, (NB,) = layout.add(), static

        def lowest(p: _FloorArgs, Tj: wp_vec7, g: int, culled: bool):
            """Body `g`'s lowest point's height and index at joint pose `Tj` (1e9 if `culled` and its box stays up)."""
            zrow = wp.vec3(  # its rotation's last row
                2.0 * (Tj[4] * Tj[6] - Tj[3] * Tj[5]),
                2.0 * (Tj[5] * Tj[6] + Tj[3] * Tj[4]),
                1.0 - 2.0 * (Tj[4] * Tj[4] + Tj[5] * Tj[5]),
            )
            reach = wp.vec3(wp.abs(zrow[0]), wp.abs(zrow[1]), wp.abs(zrow[2]))
            z = float(1e9)
            best = int(-1)
            if not culled or Tj[2] + wp.dot(zrow, p.centre[g]) - wp.dot(reach, p.half[g]) < p.height:
                for i in range(p.start[g], p.start[g + 1]):
                    zi = Tj[2] + wp.dot(zrow, p.point[i])
                    if zi < z:
                        z = zi
                        best = i
            return z, best

        def point(p: _FloorArgs, k: K, i: int, axis: int):
            """Point `i` in the world and its `axis` coordinate's derivative: its link's origin's, moved to it."""
            T, Jp, Jr = link_pose(k, p.link[i])
            o = wp.vec3(T[0], T[1], T[2])
            pw = se3_apply_func(T, p.local[i])
            d = pw - o
            a1 = (axis + 1) % 3
            a2 = (axis + 2) % 3
            dz = VD()
            for c in range(D):  # cross(ω, d)[axis]
                dz[c] = Jp[axis, c] + Jr[a1, c] * d[a2] - Jr[a2, c] * d[a1]
            return pw, dz

        for f in (lowest, point):
            f.__name__ = f.__qualname__ = f"_floor_{f.__name__}_{K.key}_{D}"
        lowest, point = wp.func(lowest), wp.func(point)

        def setup(p: _FloorArgs, k: Any) -> int:  # the problem's contact row
            row = int(0)
            if p.has_contact != 0:
                row = p.rows[k.problem // wp.max(1, k.num_problems // p.rows.shape[0])]
            return row

        def scan(p: _FloorArgs, k: Any, row: int, g: int):  # body g's lowest point under the floor (1e9: none, up)
            down = False
            if p.has_contact != 0 and p.contact_of[g] >= 0:
                down = p.contact[row, p.contact_of[g]] != 0
            Tj = joint_pose(k, p.thread[g])
            z, best = float(1e9), int(-1)
            if not down:
                z, best = lowest(p, Tj, g, True)
            return wp.where(z < p.height, z, 1e9), best

        def deep(p: _FloorArgs, k: Any, row: int, i: int):  # point i's depth under the floor, its derivative, its body
            pw, dz = point(p, k, i, 2)
            return p.weight * wp.max(p.height - pw[2], 0.0), -p.weight * dz, p.body[i]  # (logical row: its body's)

        deepest = layout.least_rows(setup, scan, deep, NB, 4, _FloorArgs, static)  # the 4 deepest bodies, a row each

        def residuals(
            p: _FloorArgs, k: Any, s: layout.Sums, shared_vec4: layout.shared_vec4, shared_int: layout.shared_int
        ) -> layout.Sums:
            s = deepest(p, k, s, shared_vec4, shared_int)
            row = int(0)
            if p.has_contact != 0:
                row = p.rows[k.problem // wp.max(1, k.num_problems // p.rows.shape[0])]
            if p.has_contact != 0:  # each foot down: its bodies' lowest point on z = 0, its joint held where it landed
                inst = k.problem // wp.max(1, k.num_problems // p.anchor.shape[0])
                for f in range(p.foot_link.shape[0]):
                    lo = float(1e9)
                    bi = int(-1)
                    for g in range(p.start.shape[0] - 1):
                        if p.contact_of[g] == f:
                            z, best = lowest(p, joint_pose(k, p.thread[g]), g, False)
                            if z < lo:
                                lo = z
                                bi = best
                    pw, dz = point(p, k, wp.max(bi, 0), 2)  # every thread alike (its shuffles), 0 if it is up
                    w = p.weight * wp.where(p.contact[row, f] != 0 and bi >= 0, 1.0, 0.0)
                    s = add(s, k, -w * pw[2], -w * dz, -1, NB + 3 * f)  # (logical rows: after the bodies')
                    held = p.anchor[inst, f]
                    hw = p.hold_weight * held[2]
                    T, Jp, _Jr = link_pose(k, p.foot_link[f])
                    for axis in range(2):
                        d = VD()
                        for c in range(D):
                            d[c] = hw * Jp[axis, c]
                        s = add(s, k, hw * (T[axis] - held[axis]), d, -1, NB + 3 * f + 1 + axis)
            return s

        return residuals

    def compute_weighted_residual(
        self, var_values: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        return self._launch(var_values, out_residual, row_offset, False)

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        return self._launch(var_values, out_jacobian, row_offset, True)

    def _launch(self, var_values: VarValues, out: Optional[wp.array], row_offset: int, jacobian: bool) -> wp.array:
        var = var_values.get(self.var_key)
        robot = cast(Robot, self.robot)
        if not var.is_fk_computed:
            robot.forward_kinematics(var)
        if jacobian and not var.is_motion_subspace_computed:
            robot.compute_motion_subspace(var)
        device = out.device if out is not None else self.thread.device
        shape = (var.batch_size, self.residual_dim) + ((var.tangent_dim,) if jacobian else ())
        if out is None:
            out, row_offset = wp.zeros(shape, dtype=wp.float32, device=device), 0
        held = self.contact is not None  # (else no foot down: no body on one, no foot rows)
        contact_of = self.contact_of if held else wp.full(self.num_groups, -1, dtype=wp.int32, device=device)
        inputs = [
            var.T_world_link,
            self.start,
            self.link,
            self.local,
            float(self.weight),
            float(self.height),
            self.contact if held else wp.zeros((1, 1), dtype=wp.int32, device=device),
            contact_of,
            self.contact_rows if held else wp.zeros(1, dtype=wp.int32, device=device),
            self.anchor if held else wp.zeros((1, 1), dtype=wp.vec3, device=device),
            self.foot_link if held else wp.zeros(1, dtype=wp.int32, device=device),
            float(self.hold_weight),
            row_offset,
        ]
        if not jacobian:
            wp.launch(_floor_residual_kernel, dim=(var.batch_size, self.residual_dim), inputs=inputs, outputs=[out],
                      device=device)  # fmt: skip
            return out
        spec = var.spec_tensors
        inputs += [var.S_world, var.T_world_base, spec.link_ancestor_joints_mask, spec.joints_to_actuated_mapping,
                   var.has_floating_base, var_values.tangent_offset(self.var_key)]  # fmt: skip
        dim = (var.batch_size, self.residual_dim, spec.joints_to_actuated_mapping.shape[1])
        wp.launch(_floor_jacobian_kernel, dim=dim, inputs=inputs, outputs=[out], device=device)
        return out


@wp.func
def _down_func(contact: wp.array2d(dtype=wp.int32), contact_of: wp.array1d(dtype=wp.int32), row: int, g: int):
    """Whether body `g` is on a foot that is down in contact row `row`."""
    return contact_of[g] >= 0 and contact[row, wp.max(contact_of[g], 0)] != 0


@wp.func
def _deepest_func(
    T_world_link: wp.array2d(dtype=wp_vec7),
    instance: int,
    start: wp.array1d(dtype=wp.int32),
    link: wp.array1d(dtype=wp.int32),
    local: wp.array1d(dtype=wp.vec3),
    contact: wp.array2d(dtype=wp.int32),
    contact_of: wp.array1d(dtype=wp.int32),
    row: int,
    g: int,
):
    """Body `g`'s lowest point in the world and its link; its link -1 if on a foot down or 4 bodies reach lower."""
    best = int(start[g])
    low = float(1e9)
    for i in range(start[g], start[g + 1]):
        T = T_world_link[instance, link[i]]
        z = T[2] + quaternion_apply_func(wp.vec4(T[3], T[4], T[5], T[6]), local[i])[2]
        if z < low:
            best = i
            low = z
    deeper = int(0)
    for h in range(start.shape[0] - 1):
        if _down_func(contact, contact_of, row, h):
            continue
        z = float(1e9)
        for i in range(start[h], start[h + 1]):
            T = T_world_link[instance, link[i]]
            z = wp.min(z, T[2] + quaternion_apply_func(wp.vec4(T[3], T[4], T[5], T[6]), local[i])[2])
        if z < low or (z == low and h < g):
            deeper += 1
    T = T_world_link[instance, link[best]]
    p = quaternion_apply_func(wp.vec4(T[3], T[4], T[5], T[6]), local[best]) + wp.vec3(T[0], T[1], T[2])
    return p, wp.where(deeper < 4 and not _down_func(contact, contact_of, row, g), link[best], -1)


@wp.func
def _row_func(
    T_world_link: wp.array2d(dtype=wp_vec7),
    instance: int,
    start: wp.array1d(dtype=wp.int32),
    link: wp.array1d(dtype=wp.int32),
    local: wp.array1d(dtype=wp.vec3),
    weight: float,
    height: float,
    contact: wp.array2d(dtype=wp.int32),
    contact_of: wp.array1d(dtype=wp.int32),
    rows: wp.array1d(dtype=wp.int32),
    anchor: wp.array2d(dtype=wp.vec3),
    foot_link: wp.array1d(dtype=wp.int32),
    hold_weight: float,
    r: int,
):
    """Row `r`'s residual, its Jacobian's scale, point, link and axis: a body's floor row, else a foot's 3 rows."""
    G = start.shape[0] - 1
    row = rows[instance // wp.max(1, T_world_link.shape[0] // rows.shape[0])]
    if r < G:
        p, frame = _deepest_func(T_world_link, instance, start, link, local, contact, contact_of, row, r)
        depth = wp.where(frame >= 0, wp.max(height - p[2], 0.0), 0.0)
        return weight * depth, wp.where(depth > 0.0, -weight, 0.0), p, wp.max(frame, 0), 2
    f = (r - G) // 3
    if (r - G) % 3 == 0:  # down: its bodies' lowest point on z = 0
        p = wp.vec3(0.0, 0.0, 1e9)
        frame = int(-1)
        for g in range(G):
            if contact_of[g] == f:
                for i in range(start[g], start[g + 1]):
                    T = T_world_link[instance, link[i]]
                    pi = quaternion_apply_func(wp.vec4(T[3], T[4], T[5], T[6]), local[i]) + wp.vec3(T[0], T[1], T[2])
                    if pi[2] < p[2]:
                        p = pi
                        frame = link[i]
        w = wp.where(contact[row, f] != 0 and frame >= 0, weight, 0.0)
        return -w * p[2], -w, p, wp.max(frame, 0), 2
    axis = (r - G) % 3 - 1  # its joint's x, y held where it landed
    T = T_world_link[instance, foot_link[f]]
    a = anchor[instance // wp.max(1, T_world_link.shape[0] // anchor.shape[0]), f]
    hw = hold_weight * a[2]
    return hw * (T[axis] - a[axis]), hw, wp.vec3(T[0], T[1], T[2]), foot_link[f], axis


@wp.kernel
def _floor_residual_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),
    start: wp.array1d(dtype=wp.int32),
    link: wp.array1d(dtype=wp.int32),
    local: wp.array1d(dtype=wp.vec3),
    weight: float,
    height: float,
    contact: wp.array2d(dtype=wp.int32),
    contact_of: wp.array1d(dtype=wp.int32),
    rows: wp.array1d(dtype=wp.int32),
    anchor: wp.array2d(dtype=wp.vec3),
    foot_link: wp.array1d(dtype=wp.int32),
    hold_weight: float,
    row_offset: int,
    residual: wp.array2d(dtype=wp.float32),
):
    instance, r = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    value, _w, _p, _frame, _axis = _row_func(T_world_link, instance, start, link, local, weight, height, contact, contact_of,
                                             rows, anchor, foot_link, hold_weight, r)  # fmt: skip
    residual[instance, row_offset + r] = value


@wp.kernel
def _floor_jacobian_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),
    start: wp.array1d(dtype=wp.int32),
    link: wp.array1d(dtype=wp.int32),
    local: wp.array1d(dtype=wp.vec3),
    weight: float,
    height: float,
    contact: wp.array2d(dtype=wp.int32),
    contact_of: wp.array1d(dtype=wp.int32),
    rows: wp.array1d(dtype=wp.int32),
    anchor: wp.array2d(dtype=wp.vec3),
    foot_link: wp.array1d(dtype=wp.int32),
    hold_weight: float,
    row_offset: int,
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    ancestor_mask: wp.array2d(dtype=wp.bool),
    joints_to_actuated: wp.array2d(dtype=wp.float32),
    has_floating_base: wp.bool,
    col_offset: int,
    jacobian: wp.array3d(dtype=wp.float32),
):
    instance, r, actuated = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    _value, w, p, frame, axis = _row_func(T_world_link, instance, start, link, local, weight, height, contact, contact_of,
                                          rows, anchor, foot_link, hold_weight, r)  # fmt: skip
    column = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for j in range(S_world.shape[2]):
        if ancestor_mask[frame, j] and joints_to_actuated[j, actuated] != 0.0:
            for k in range(6):
                column[k] += S_world[instance, k, j] * joints_to_actuated[j, actuated]
    base = 6 if has_floating_base else 0
    for k in range(2):
        if k == 1 and not (has_floating_base and actuated < 6):
            continue
        if k == 1:  # the floating base's twist about the same column
            unit = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            unit[actuated] = 1.0
            column = se3_adjoint_func(T_world_base[instance]) * unit
        v = wp.vec3(column[0], column[1], column[2]) + wp.cross(wp.vec3(column[3], column[4], column[5]), p)
        jacobian[instance, row_offset + r, col_offset + wp.where(k == 1, actuated, base + actuated)] = w * v[axis]


@wp.struct
class _FloorArgs:
    thread: wp.array1d(dtype=wp.int32)  # each body's joint (its thread; -1 the base)
    start: wp.array1d(dtype=wp.int32)  # its points: start[g] to start[g + 1]
    point: wp.array1d(dtype=wp.vec3)  # on its joint's frame
    centre: wp.array1d(dtype=wp.vec3)  # their box on the joint's frame: its centre and half sizes
    half: wp.array1d(dtype=wp.vec3)
    weight: float
    height: float
    has_contact: int
    contact: wp.array2d(dtype=wp.int32)  # (rows, feet): each foot down
    contact_of: wp.array1d(dtype=wp.int32)  # each body's foot, -1 none
    rows: wp.array1d(dtype=wp.int32)  # each instance's row
    anchor: wp.array2d(dtype=wp.vec3)  # (instances, feet): where its joint is held, z its share of `hold_weight`
    hold_weight: float
    link: wp.array1d(dtype=wp.int32)  # each point's link, the point on its frame, its body, and each foot's link
    local: wp.array1d(dtype=wp.vec3)
    body: wp.array1d(dtype=wp.int32)
    foot_link: wp.array1d(dtype=wp.int32)
