# pyright: reportArgumentType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportCallIssue=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportRedeclaration=false
import math
from functools import cached_property
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Tuple, cast

import numpy as np
import warp as wp

from robokit.lie.se3 import se3_identity
from robokit.lie.se3_kernels import se3_adjoint_func, se3_multiply_func
from robokit.opt.fused.cost import _INLINE
from robokit.opt.var_values import Var
from robokit.robo.fused import CPUFusedRobot, RobotThreadState
from robokit.robo.robot_kernels import (
    JointMove,
    accept_state_forward_kinematics_kernel,
    base_step,
    clamp_joint_positions_kernel,
    compute_link_jacobian_kernel,
    integrate_floating_base_kernel,
    integrate_joint_positions_kernel,
    joint_step,
)
from robokit.robo.robot_spec import RobotSpec
from robokit.types import ArrayLike
from robokit.utils.warp_utils import gather as warp_gather
from robokit.utils.warp_utils import (
    group_shuffle,
    wp_device_type,
    wp_vec6,
    wp_vec7,
)
from robokit.xform.warp.rotation_conversions import quaternion_apply_func


# lazily allocated buffers, copied in clone()/gather() only when materialized
_GATHER_BUFFERS = (
    "T_world_joint",
    "T_world_link",
    "S_world",
    "collision_sphere_centers_world",
    "link_bounding_sphere_centers_world",
    "link_capsule_endpoint_a_world",
    "link_capsule_endpoint_b_world",
)
_CLONE_BUFFERS = (*_GATHER_BUFFERS, "com_world")
_FUNC_CACHE: Dict[tuple, Any] = {}  # the device functions and their struct types
wp_vec8 = wp.types.vector(length=8, dtype=wp.float32)  # a thread's value: its joint value, then the base pose


@wp.struct
class RobotThreadArgs:
    """The device functions' arrays: the state they move and each thread's chain."""

    q: wp.array2d(dtype=wp.float32)  # the joint values the kernels read and write back
    T_world_base: wp.array1d(dtype=wp_vec7)
    parent_actuated_joint_indices: wp.array1d(dtype=wp.int32)  # each thread's parent thread, -1 the base
    parent_actuated_joint_transforms: wp.array1d(dtype=wp_vec7)  # its joint frame on its parent's
    actuated_joint_axes: wp.array1d(dtype=wp.vec3)  # each thread's joint's
    actuated_joint_types: wp.array1d(dtype=wp.int32)  # `JointType`
    thread_actuated_joints: wp.array1d(dtype=wp.int32)  # the actuated joint driving each thread's
    thread_mimic: wp.array1d(dtype=wp.vec2)  # its value on that joint's: multiplier, offset
    rounds: int  # pointer-jumping rounds reaching the deepest chain (the functions specialize to it)
    max_joint_step: float  # > 0: each step moves a joint at most this far
    base_step_scale: float  # the base step's exp-map epsilon
    repeats: int  # each batch element's copies in a row (`Var.repeats`)
    link_joint: wp.array1d(dtype=wp.int32)
    link_offset: wp.array1d(dtype=wp_vec7)
    link_moves: wp.array2d(dtype=wp.int32)
    frames: wp.array2d(dtype=wp_vec7)  # (CPU) each problem's joint frames, two rows a problem (current, proposed)


if TYPE_CHECKING:
    from robokit.robo.robot import Robot


class RobotState(Var):
    Fused = RobotThreadState  # one thread's view of a state, as fused terms' device functions take it
    term_max_width = 32  # its terms shuffle within a warp (`Var.term_max_width`)
    spec: RobotSpec
    q: wp.array  # [batch_size, num_dofs] or [batch_size, num_frames, num_dofs]
    T_world_base: wp.array  # wp_vec7

    has_floating_base: bool
    is_fk_computed: bool
    is_motion_subspace_computed: bool
    is_capsules_computed: bool
    is_com_computed: bool

    def __init__(self, robot: "Robot", q: wp.array, T_world_base: Optional[wp.array] = None):
        self.robot = robot
        self.spec = robot.spec
        self.q = self._validate_q_shape(q).contiguous()
        requires_grad = self.q.requires_grad
        self.base_step_scale = 1e-4
        self.clamp_q_on_integrate = False  # clamp q to the joint limits after every integrate
        self.max_joint_step = 0.0  # > 0: every integrate moves each joint at most this far
        self.spec_tensors = robot.spec.get_tensors(str(self.q.device))
        self.clamp_q_limits = self.spec_tensors.actuated_joint_limits  # (dofs, 2) bounds clamp_q uses

        if T_world_base is None:
            self.T_world_base = se3_identity(shape=self.shape, device=self.device, requires_grad=requires_grad)
            self.has_floating_base = False
        else:
            self.T_world_base = T_world_base.contiguous()
            self.has_floating_base = True

        self.invalidate()

    def __repr__(self) -> str:
        return f"RobotState(q={self.q.numpy()}, T_world_base={self.T_world_base}, is_fk_computed={self.is_fk_computed})"

    # --- lazily allocated buffers (safe with CUDA graphs: capture sites warm up first) ---
    @cached_property
    def T_world_joint(self) -> wp.array:
        source = self.__dict__.get("_view_source")
        if source is not None:
            return source.T_world_joint.reshape((source.num_elements, self.spec.num_joints))[
                : self.num_elements
            ].reshape((*self.shape, self.spec.num_joints))
        return se3_identity(
            shape=(*self.shape, self.spec.num_joints), device=self.device, requires_grad=self.q.requires_grad
        )

    @cached_property
    def T_world_link(self) -> wp.array:
        source = self.__dict__.get("_view_source")
        if source is not None:
            return source.T_world_link.reshape((source.num_elements, self.spec.num_links))[: self.num_elements].reshape(
                (*self.shape, self.spec.num_links)
            )
        return se3_identity(
            shape=(*self.shape, self.spec.num_links), device=self.device, requires_grad=self.q.requires_grad
        )

    @cached_property
    def X_local(self) -> wp.array:
        return wp.zeros(shape=(*self.shape, self.spec.num_joints), dtype=wp_vec7, device=self.device)

    @cached_property
    def S_world(self) -> wp.array:
        return wp.zeros(
            shape=(*self.shape, 6, self.spec.num_joints),
            dtype=wp.float32,
            device=self.device,
            requires_grad=self.q.requires_grad,
        )

    @cached_property
    def com_world(self) -> wp.array:
        return wp.zeros(shape=(self.num_elements,), dtype=wp.vec3, device=self.device)

    @cached_property
    def collision_sphere_centers_world(self) -> wp.array:
        num_spheres = len(self.spec.local_collision_sphere_centers) if self.spec.has_collision_spheres else 0
        return wp.zeros(
            shape=(*self.shape, num_spheres), dtype=wp.vec3, device=self.device, requires_grad=self.q.requires_grad
        )

    @cached_property
    def link_bounding_sphere_centers_world(self) -> wp.array:
        num_bounding = self.spec.num_links if self.spec.has_collision_spheres else 0
        return wp.zeros(
            shape=(*self.shape, num_bounding), dtype=wp.vec3, device=self.device, requires_grad=self.q.requires_grad
        )

    @cached_property
    def link_capsule_endpoint_a_world(self) -> wp.array:
        return wp.zeros(
            shape=(*self.shape, self.spec.num_links),
            dtype=wp.vec3,
            device=self.device,
            requires_grad=self.q.requires_grad,
        )

    @cached_property
    def link_capsule_endpoint_b_world(self) -> wp.array:
        return wp.zeros(
            shape=(*self.shape, self.spec.num_links),
            dtype=wp.vec3,
            device=self.device,
            requires_grad=self.q.requires_grad,
        )

    @property
    def is_collision_spheres_computed(self) -> bool:
        """Its world spheres are posed, from the spec's spheres as they are now (a move bumps `sphere_revision`)."""
        return self._spheres_revision == self.spec.sphere_revision

    @is_collision_spheres_computed.setter
    def is_collision_spheres_computed(self, computed: bool):
        self._spheres_revision = self.spec.sphere_revision if computed else -1

    # --- shape and device properties ---
    def _validate_q_shape(self, q: wp.array) -> wp.array:
        if q.ndim == 1:
            q = q.reshape((1, q.shape[0]))
        elif q.ndim in {2, 3}:
            if q.shape[-1] != self.spec.num_actuated_joints:
                raise ValueError(f"Expected q to have {self.spec.num_actuated_joints} DOFs, but got {q.shape[1]}")
        else:
            raise ValueError(f"Expected q to have 1, 2, or 3 dimensions, but got {q.ndim}")
        return q

    @property
    def is_trajectory(self) -> bool:
        return self.q.ndim == 3  # [batch_size, num_frames, num_dofs]

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.q.shape[:-1]

    @property
    def batch_size(self) -> int:
        return self.shape[0]

    @property
    def num_elements(self) -> int:
        return math.prod(self.shape)

    @property
    def device(self) -> wp_device_type:
        return cast(wp_device_type, self.q.device)

    @property
    def tangent_dim(self) -> int:
        single_tangent_dim = (6 if self.has_floating_base else 0) + self.spec.num_actuated_joints
        return single_tangent_dim * self.shape[1] if self.is_trajectory else single_tangent_dim

    # --- computed results access ---
    def get_T_world_link(self, link_index: int) -> wp.array:
        if not self.is_fk_computed:
            raise RuntimeError("Forward kinematics has not been computed. Call robot.forward_kinematics() first.")
        xyz_wxyz = self.T_world_link
        index = tuple([slice(None)] * (xyz_wxyz.ndim - 1) + [link_index])
        # slicing out one link yields a strided view; downstream se3_* kernels flatten
        return cast(wp.array, xyz_wxyz[index]).contiguous()

    def get_link_jacobian(self, link_index: int, reference_frame: Literal["body", "spatial"] = "body") -> wp.array:
        if not self.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(self)

        wp.init()
        device = self.S_world.device
        requires_grad = self.S_world.requires_grad
        num_actuated = self.spec.num_actuated_joints
        ne = self.num_elements

        total_dofs = (6 if self.has_floating_base else 0) + num_actuated
        J_out = wp.zeros((*self.shape, 6, total_dofs), dtype=wp.float32, device=device, requires_grad=requires_grad)
        spec_t = self.spec.get_tensors(str(device))
        reference_frame_int = 1 if reference_frame == "body" else 0

        wp.launch(
            kernel=compute_link_jacobian_kernel,
            dim=(ne, total_dofs),
            inputs=[
                self.S_world.reshape((ne, 6, self.spec.num_joints)),
                self.T_world_link.reshape((ne, self.spec.num_links)),
                self.T_world_base.flatten(),
                spec_t.link_ancestor_joints_mask[link_index],
                spec_t.joints_to_actuated_mapping,
                reference_frame_int,
                self.has_floating_base,
                link_index,
                J_out.reshape((ne, 6, total_dofs)),
            ],
            device=device,
        )

        return J_out

    # --- solver interface (Var) ---
    def invalidate(self):
        self.is_fk_computed = False
        self.is_motion_subspace_computed = False
        self.is_collision_spheres_computed = False
        self.is_capsules_computed = False
        self.is_com_computed = False

    def precompute(self):
        if not self.is_fk_computed:
            self.robot.forward_kinematics(self)

    def clamp_limits(self, fused: bool = False) -> Optional[Tuple[wp.array, wp.array]]:
        """The joints each step clamps and their limits (`clamp_q_limits`); None if none (or unfused, a trajectory)."""
        if not self.clamp_q_on_integrate or (self.is_trajectory and not fused):
            return None
        return self.q, self.clamp_q_limits

    def _frames(self) -> Tuple[int, int]:
        """A trajectory's frames (0: one pose) and a frame's threads (a power of 2 holding its joints and mimics)."""
        return (self.shape[1] if self.is_trajectory else 0), 1 << max(self.spec.num_nonfixed_joints - 1, 0).bit_length()

    def fused_layout(self) -> Dict[str, Any]:
        """Its fused entries (`Var.fused_layout`), as `FusedLayout` takes them.

        Returns:
            num_entries, shared_dim: Its joints, a thread each, and a floating base's six.
            order: Fused entry i (joints, then base) as tangent entry ``order[i]``; a trajectory's by slot (k * T + t).
            fold_into: Each mimic joint's actuated joint (its thread after theirs).
            blocks, width, threads: A trajectory's frames F (its blocks), W lanes a frame, T a copy's lanes.

        Example:
            >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
            >>> from robokit.robo import Robot
            >>> robot = Robot.load(load_robot_description("panda_description"))
            >>> robot.state().fused_layout()
            {'num_entries': 8, 'shared_dim': 0, 'order': (0, 1, 2, 3, 4, 5, 6, 7), 'fold_into': (7,)}
            >>> layout = robot.state(q=np.zeros((1, 2, 8), np.float32)).fused_layout()  # two frames
            >>> layout["blocks"], layout["width"], layout["threads"]
            (2, 16, 32)
        """
        spec = self.spec
        nq, shared = spec.num_actuated_joints, 6 if self.has_floating_base else 0
        layout = {
            "num_entries": nq,
            "shared_dim": shared,
            "order": tuple(range(shared, shared + nq)) + tuple(range(shared)),
        }
        if spec.has_mimic_joints:
            masters = spec.mimic_actuated_joint_indices[spec.thread_joint_indices[nq:]]
            layout["fold_into"] = tuple(int(a) for a in masters)
        if self.is_trajectory:  # frame f's entry e (a pose's order) at its position e: tangent f * D + order[e]
            (F, W), D = self._frames(), nq + shared
            unit = 32 if F * W <= 1024 else 1024  # whole warps, or past a block whole blocks
            threads = 1 << (F * W - 1).bit_length() if F * W <= 32 else -(-F * W // unit) * unit
            order, e, f = np.full((-(-D // W), threads), -1), np.arange(D), np.arange(F)[:, None]
            order[e // W, f * W + e % W] = f * D + np.asarray(layout["order"])
            layout.update(order=tuple(int(i) for i in order.ravel()), blocks=F, width=W, threads=threads)
        return layout

    def load_func(self) -> Optional[Tuple[Any, Any]]:
        """`(func, args)`: one thread's value (`q`, `T_world_base`): its joint's (0 past the joints) then the base."""
        fk = self.precompute_func()
        if fk is None:
            return None
        NQ, NT, F, W = self.spec.num_actuated_joints, self.spec.num_nonfixed_joints, *self._frames()
        key = ("load", NQ, NT, F)
        if key not in _FUNC_CACHE:
            A = fk[1]._cls  # the args' struct type

            def load(args: A, problem: int, thread: int) -> wp_vec8:
                if wp.static(F > 0):  # a trajectory: frame f's thread f * W + t, its row problem * F + f
                    f = thread // W
                    problem = problem * F + wp.min(f, F - 1)
                    thread = thread - f * W
                q = wp.where(thread < NQ, args.q[problem, wp.min(thread, NQ - 1)], 0.0)
                if wp.static(NT > NQ):  # a mimic joint's thread: its actuated joint's value, scaled and offset
                    lt = wp.min(thread, NT - 1)
                    m = args.thread_mimic[lt]
                    q = wp.where(thread < NT, m[0] * args.q[problem, args.thread_actuated_joints[lt]] + m[1], 0.0)
                T = args.T_world_base[problem]
                return wp_vec8(q, T[0], T[1], T[2], T[3], T[4], T[5], T[6])

            load.__name__ = load.__qualname__ = f"_robot_load_{NQ}_{NT}" + (f"_f{F}" if F else "")
            _FUNC_CACHE[key] = wp.func(load, **_INLINE)
        return _FUNC_CACHE[key], fk[1]

    def store_func(self) -> Optional[Tuple[Any, Any]]:
        """`(func, args)`: one thread's value written back, its joint to `q` and (thread 0) the base pose."""
        fk = self.precompute_func()
        if fk is None:
            return None
        NQ, (F, W) = self.spec.num_actuated_joints, self._frames()
        key = ("store", NQ, F, W)
        if key not in _FUNC_CACHE:
            A = fk[1]._cls  # the args' struct type

            def store(args: A, problem: int, thread: int, value: wp_vec8):
                if wp.static(F > 0):  # a trajectory's frame f, as `load`; the frames past F store nothing
                    f = thread // W
                    problem = problem * F + wp.min(f, F - 1)
                    thread = wp.where(f < F, thread - f * W, W)
                if thread < NQ:
                    args.q[problem, thread] = value[0]
                if thread == 0:
                    args.T_world_base[problem] = wp_vec7(
                        value[1], value[2], value[3], value[4], value[5], value[6], value[7]
                    )

            store.__name__ = store.__qualname__ = f"_robot_store_{NQ}" + (f"_f{F}_{W}" if F else "")
            _FUNC_CACHE[key] = wp.func(store, **_INLINE)
        return _FUNC_CACHE[key], fk[1]

    def precompute_func(self, evaluate_jacobians: bool = False) -> Optional[Tuple[Any, Any]]:
        """`(func, args)`: one thread's FK (its joint's world pose); `evaluate_jacobians`: the terms' state there."""
        nq, nt, (F, W) = self.spec.num_actuated_joints, self.spec.num_nonfixed_joints, self._frames()
        if not 1 <= nq <= nt <= (32 if F else 1024):  # a joint a thread (actuated, then mimic)
            return None
        state = (self.q, self.T_world_base, float(self.max_joint_step), float(self.base_step_scale), int(self.repeats))
        cached = self.__dict__.get("_thread_args")  # the same struct while nothing changed
        if cached is None or not all(x is y or x == y for x, y in zip(cached[1:], state)):
            parent, depth = self.spec.parent_actuated_joint_indices, 0
            p = parent
            while np.any(p >= 0):  # the deepest chain: the pointer-jumping rounds
                p, depth = np.where(p >= 0, parent[p], -1), depth + 1
            tensors, args = self.spec_tensors, RobotThreadArgs()
            args.parent_actuated_joint_indices = tensors.parent_actuated_joint_indices
            args.parent_actuated_joint_transforms = tensors.parent_actuated_joint_transforms
            args.actuated_joint_axes, args.actuated_joint_types = (
                tensors.actuated_joint_axes,
                tensors.actuated_joint_types,
            )
            args.thread_actuated_joints, args.thread_mimic = tensors.thread_actuated_joints, tensors.thread_mimic
            args.link_joint, args.link_offset = (
                tensors.link_parent_actuated_joint_indices,
                tensors.link_parent_actuated_joint_poses,
            )
            args.link_moves = tensors.link_ancestor_actuated_joint_words
            args.rounds = max(1, depth.bit_length())
            args.max_joint_step, args.base_step_scale, args.repeats = state[2:]
            args.q, args.T_world_base = (self.q.reshape((-1, nq)), self.T_world_base.flatten()) if F else state[:2]
            cached = self._thread_args = (args, *state)
        args = cached[0]
        NQ, NT, FLOATING_BASE, ROUNDS = nq, nt, bool(self.has_floating_base), int(args.rounds)
        DS = NQ + (6 if FLOATING_BASE else 0)  # a frame's tangent
        key = ("precompute", NQ, NT, FLOATING_BASE, ROUNDS, evaluate_jacobians, F)
        if key in _FUNC_CACHE:
            return _FUNC_CACHE[key], args
        A, K, shuffle = args._cls, RobotThreadState, group_shuffle(W)  # the struct types, a frame's shuffle

        def jacobians(
            args: A,
            problem: int,
            num_problems: int,
            thread: int,
            first_thread: int,
            mask: wp.array1d(dtype=wp.float32),
            has_mask: int,
            value: wp_vec8,
            T_world_joint: wp_vec7,
        ) -> K:
            # what the terms read at this pose (no FK again): the joint's world twist (linear at the origin, angular)
            frame, offset = int(0), int(0)  # a trajectory's frame and its tangent entries' offset
            if wp.static(F > 0):  # its frame as a pose of the frames' batch, its threads from first_thread + f * W
                frame = thread // W
                first_thread = first_thread + frame * W
                thread = thread - frame * W
                problem = problem * F + wp.min(frame, F - 1)
                num_problems = num_problems * F
                offset = wp.min(frame, F - 1) * DS
            lp = wp.min(thread, NQ - 1)
            lt = wp.min(thread, NT - 1)
            joint, q = lp, value[0]
            T_world_base = wp_vec7(value[1], value[2], value[3], value[4], value[5], value[6], value[7])
            joint_mask = float(1.0)
            base_mask = wp_vec6(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            if has_mask != 0:  # the tangent's entries: the base's six (floating), then the joints
                if thread < NQ:
                    joint_mask = mask[offset + wp.static(6 if FLOATING_BASE else 0) + lp]
                if wp.static(NT > NQ):  # a mimic joint's: its actuated joint's
                    if thread >= NQ and thread < NT:
                        joint_mask = mask[
                            offset + wp.static(6 if FLOATING_BASE else 0) + args.thread_actuated_joints[lt]
                        ]
                if wp.static(FLOATING_BASE):
                    for c in range(6):
                        base_mask[c] = mask[offset + c]
            axis = wp.where(thread < NT, args.actuated_joint_axes[lt], wp.vec3())
            wa = quaternion_apply_func(
                wp.vec4(T_world_joint[3], T_world_joint[4], T_world_joint[5], T_world_joint[6]), axis
            )
            twist = wp_vec6(wa[0], wa[1], wa[2], 0.0, 0.0, 0.0)
            if args.actuated_joint_types[lt] != 1:  # not prismatic
                v = wp.cross(wp.vec3(T_world_joint[0], T_world_joint[1], T_world_joint[2]), wa)
                twist = wp_vec6(v[0], v[1], v[2], wa[0], wa[1], wa[2])
            if wp.static(NT > NQ):  # a mimic joint's: times its multiplier, on its actuated joint's column
                twist = twist * args.thread_mimic[lt][0]
            k = K()  # (not `e`: unbuilt, Warp hashes `e.x` as warp.e, the hash then changing as it builds)
            k.problem = problem
            k.num_problems = num_problems
            k.thread = thread
            k.first_thread = first_thread
            k.joint = joint
            k.block = frame
            k.own = 1
            k.repeats = args.repeats
            k.q = q
            k.mask = joint_mask
            k.T_world_joint = T_world_joint
            k.T_world_base = T_world_base
            k.base_mask = base_mask
            k.twist = twist * joint_mask
            if wp.static(FLOATING_BASE):
                k.Ad_base = se3_adjoint_func(T_world_base)
            k.wide = wp.static(int(W > 32))
            k.link_joint = args.link_joint
            k.link_offset = args.link_offset
            k.link_moves = args.link_moves
            return k

        if evaluate_jacobians:
            jacobians.__name__ = jacobians.__qualname__ = (
                f"_robot_jacobians_{NQ}_{NT}_{int(FLOATING_BASE)}_{ROUNDS}" + (f"_f{F}" if F else "")
            )
            _FUNC_CACHE[key] = wp.func(jacobians)
            return _FUNC_CACHE[key], args

        def precompute(args: A, thread: int, first_thread: int, value: wp_vec8) -> wp_vec7:
            # this thread's joint frame by pointer jumping up its chain (a trajectory's: its frame's)
            if wp.static(F > 0):
                f = thread // W
                first_thread = first_thread + f * W
                thread = thread - f * W
            lp = wp.min(thread, NT - 1)
            q = value[0]
            T_world_base = wp_vec7(value[1], value[2], value[3], value[4], value[5], value[6], value[7])
            axis = args.actuated_joint_axes[lp]
            X = wp_vec7(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
            if args.actuated_joint_types[lp] == 1:  # prismatic
                X = wp_vec7(axis[0] * q, axis[1] * q, axis[2] * q, 1.0, 0.0, 0.0, 0.0)
            else:
                sh = wp.sin(0.5 * q)
                X = wp_vec7(0.0, 0.0, 0.0, wp.cos(0.5 * q), axis[0] * sh, axis[1] * sh, axis[2] * sh)
            acc = se3_multiply_func(args.parent_actuated_joint_transforms[lp], X)
            ptr = wp.where(thread < NT, args.parent_actuated_joint_indices[lp], -1)
            for _r in range(wp.static(ROUNDS)):
                above = shuffle(acc, first_thread + wp.max(ptr, 0))
                nptr = shuffle(ptr, first_thread + wp.max(ptr, 0))
                if ptr >= 0:
                    acc = se3_multiply_func(above, acc)
                    ptr = nptr
            return se3_multiply_func(T_world_base, acc)  # pyright: ignore[reportReturnType]  # (Warp 1.10's stubs)

        precompute.__name__ = precompute.__qualname__ = f"_robot_precompute_{NQ}_{NT}_{int(FLOATING_BASE)}_{ROUNDS}" + (
            f"_f{F}" if F else ""
        )
        _FUNC_CACHE[key] = wp.func(precompute)
        return _FUNC_CACHE[key], args

    def integrate_func(self, width: int) -> Optional[Tuple[Any, Any]]:
        """`(func, args)`: a thread's value moved a step (fused entry i on thread i % `width`), and the step it took."""
        fk = self.precompute_func()
        if fk is None:
            return None
        args = fk[1]
        NQ, FLOATING_BASE, CAP = self.spec.num_actuated_joints, bool(self.has_floating_base), args.max_joint_step > 0.0
        NT, SHARED, (F, W) = self.spec.num_nonfixed_joints, 6 if FLOATING_BASE else 0, self._frames()
        W = W if F else int(width)  # a trajectory: its frames' width (the problem's: F frames of it)
        S = -(-(NQ + SHARED) // W)  # a thread's entries
        key = ("integrate", NQ, NT, FLOATING_BASE, bool(CAP), W, F)
        if key in _FUNC_CACHE:
            return _FUNC_CACHE[key], args
        A, Step, shuffle = args._cls, wp.types.vector(length=S, dtype=wp.float32), group_shuffle(W)

        def integrate(
            args: A,
            value: wp_vec8,
            step: Step,
            mask: wp.array1d(dtype=wp.float32),
            has_mask: int,
            clamp: int,
            clamp_lims: wp.array2d(dtype=wp.float32),
            thread: int,
            first_thread: int,
        ) -> Tuple[wp_vec8, Step]:
            # this thread's joint step (fused entry `thread`), the base's (entries NQ to NQ + 5) from their threads
            offset = int(0)  # a trajectory's: its frame's entries, the frame's tangent entries' offset
            if wp.static(F > 0):
                f = thread // W
                first_thread = first_thread + f * W
                thread = thread - f * W
                offset = wp.min(f, F - 1) * (NQ + SHARED)
            dq = wp.where(thread < NQ, step[0], 0.0)
            dbase = wp_vec6()
            if wp.static(FLOATING_BASE):
                for c in range(6):
                    dbase[c] = shuffle(step[(NQ + c) // W], first_thread + (NQ + c) % W)
            joint = wp.min(thread, NQ - 1)
            joint_mask = float(1.0)
            base_mask = wp_vec6(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            if has_mask != 0:
                if thread < NQ:
                    joint_mask = mask[offset + SHARED + joint]
                if wp.static(FLOATING_BASE):
                    for c in range(6):
                        base_mask[c] = mask[offset + c]
            # the joint moved by its masked step (capped, clamped), the base by its twist
            max_step = float(0.0)
            if wp.static(CAP):
                max_step = args.max_joint_step
            q = value[0]
            qn = joint_step(q, joint_mask * dq, max_step)
            if clamp != 0 and thread < NQ:
                qn = wp.clamp(qn, clamp_lims[joint, 0], clamp_lims[joint, 1])
            if wp.static(NT > NQ):  # a mimic joint follows its actuated joint's new value
                lt = wp.min(thread, NT - 1)
                m = args.thread_mimic[lt]
                qa = shuffle(qn, first_thread + args.thread_actuated_joints[lt])
                if thread >= NQ and thread < NT:
                    qn = m[0] * qa + m[1]
            Tn = wp_vec7(value[1], value[2], value[3], value[4], value[5], value[6], value[7])
            if wp.static(FLOATING_BASE):
                Tn = base_step(Tn, dbase, base_mask, wp.float32(args.base_step_scale))
            # the step taken, as `step` holds it: the joints' as they moved, the base's masked
            taken = Step()
            taken[0] = wp.where(thread < NQ, qn - q, 0.0)
            if wp.static(FLOATING_BASE):
                for c in range(6):
                    if thread == (NQ + c) % W:
                        taken[(NQ + c) // W] = step[(NQ + c) // W] * base_mask[c]
            return wp_vec8(qn, Tn[0], Tn[1], Tn[2], Tn[3], Tn[4], Tn[5], Tn[6]), taken

        integrate.__name__ = integrate.__qualname__ = (
            f"_robot_integrate_{NQ}_{NT}_{int(FLOATING_BASE)}_{int(CAP)}_{W}" + (f"_f{F}" if F else "")
        )
        _FUNC_CACHE[key] = wp.func(integrate)
        return _FUNC_CACHE[key], args

    def fused_cpu_funcs(self) -> Optional[Tuple[Tuple[Any, ...], Any]]:
        """`((Thread, load, precompute, integrate, store, link_pose), args)`: a problem a thread (CPU); None: none.

        Returns:
            Thread: the terms' `x`: its joints' values, its tangent mask and its frames (``link_pose``).
            load: ``load(args, problem, num_problems, mask, has_mask) -> x``, before `precompute`.
            precompute: ``precompute(args, x) -> x``: its frames, FK.
            integrate: ``integrate(args, x, step, clamp, clamp_lims) -> x``: moved by a tangent step, its frames not.
            store: ``store(args, x)``: its values written back.
            link_pose: ``link_pose(x, link) -> (T, J_position, J_rotation)``: a link's pose, its world twist's rows.
        """
        spec, (F, _) = self.spec, self._frames()
        NQ, NT, FLOATING_BASE = spec.num_actuated_joints, spec.num_nonfixed_joints, bool(self.has_floating_base)
        parent = spec.parent_actuated_joint_indices
        pre = self.precompute_func()
        # (a joint's frame after its parent's)
        if F or pre is None or not 1 <= NQ <= NT or np.any(parent >= np.arange(NT)):
            return None
        args, CAP = pre[1], self.max_joint_step > 0.0
        if args.frames is None or args.frames.shape[0] != 2 * self.q.shape[0]:  # (each problem's frames, in memory)
            args.frames = wp.empty((2 * self.q.shape[0], NT), dtype=wp_vec7, device=self.q.device)
        return CPUFusedRobot.problem(args._cls, NQ, NT, FLOATING_BASE, bool(CAP)), args

    def integrate(
        self,
        velocity: ArrayLike,
        out: Optional["RobotState"] = None,
        tangent_mask: Optional[wp.array] = None,
        weight_decay: float = 0.0,
        out_velocity: Optional[ArrayLike] = None,
    ) -> "RobotState":
        """Integrate the state by a tangent-space velocity, optionally reporting the move the limits let through."""
        if velocity.shape != (self.batch_size, self.tangent_dim):
            raise ValueError(f"Expected velocity shape {(self.batch_size, self.tangent_dim)}, but got {velocity.shape}")

        requires_grad = velocity.requires_grad or self.q.requires_grad
        if out is None:
            out = type(self)(
                robot=self.robot,
                q=wp.empty_like(self.q, requires_grad=requires_grad),
                T_world_base=wp.empty_like(self.T_world_base, requires_grad=requires_grad)
                if self.has_floating_base
                else None,
            )
            out.repeats = self.repeats  # (a given `out` keeps its own: L-BFGS's trials)

        ne = self.num_elements
        na = self.spec.num_actuated_joints
        num_frames = self.shape[1] if self.is_trajectory else 1
        single_tangent_dim = (6 if self.has_floating_base else 0) + na
        velocity_offset = 0
        if self.has_floating_base:
            wp.launch(
                kernel=integrate_floating_base_kernel,
                dim=ne,
                inputs=[
                    self.T_world_base.flatten(),
                    velocity,
                    tangent_mask,
                    tangent_mask is not None,
                    num_frames,
                    single_tangent_dim,
                    wp.float32(self.base_step_scale),
                ],
                outputs=[out.T_world_base.flatten()],
                device=self.device,
            )
            velocity_offset = 6
        # a fixed base's poses come along in the joints' launch (one pose an element), else in a copy of their own
        copy_base = not self.has_floating_base and out.T_world_base.ptr != self.T_world_base.ptr
        bases = (self.T_world_base, out.T_world_base)
        fold_base = copy_base and na > 0 and not requires_grad and all(b.size == ne and b.is_contiguous for b in bases)
        if copy_base and not fold_base:
            wp.copy(out.T_world_base, self.T_world_base)

        # the projection onto the limits is not part of the gradient: differentiable inputs keep it off any tape
        clamp = self.clamp_q_on_integrate and not requires_grad
        args = [self.q.reshape((ne, na)), velocity, velocity_offset, num_frames, single_tangent_dim, tangent_mask]
        args += [
            tangent_mask is not None,
            weight_decay,
            float(self.max_joint_step),
            self.clamp_q_limits if clamp else None,
        ]
        args += [clamp, out_velocity is not None, self.T_world_base.flatten() if fold_base else None]
        # a trial (reporting its move) into a state keeping forward kinematics, on CUDA warps: FK moves the joints first
        fuse = out_velocity is not None and out is not self and "T_world_link" in out.__dict__ and not requires_grad
        fuse = fuse and fold_base == copy_base and self.device.is_cuda and self.spec.num_joints <= 32 and na > 0
        if fuse:
            move = JointMove()
            (move.q, move.velocity, move.velocity_offset, move.num_frames, move.single_tangent_dim) = args[:5]
            (move.tangent_mask, move.has_tangent_mask, move.weight_decay, move.max_step) = args[5:9]
            (move.clamp_limits, move.clamp, move.write_applied, move.base) = args[9:]
            move.out_velocity = out_velocity
        else:
            wp.launch(
                kernel=integrate_joint_positions_kernel,
                dim=(ne, na),
                inputs=args,
                outputs=[out.q.reshape((ne, na)), out_velocity, out.T_world_base.flatten() if fold_base else None],
                device=self.device,
            )

        out.base_step_scale, out.clamp_q_on_integrate = self.base_step_scale, self.clamp_q_on_integrate
        out.clamp_q_limits, out.max_joint_step = self.clamp_q_limits, self.max_joint_step
        out.invalidate()
        if fuse:
            out.__dict__["_move"] = move
            self.robot.forward_kinematics(out)
        if self.clamp_q_on_integrate and not clamp:
            out.clamp_q(record_tape=False)  # as benchmarked: the projection ignores the tangent mask
        return out

    def clamp_q(self, tangent_mask: Optional[wp.array] = None, record_tape: bool = True) -> "RobotState":
        """Clamp joints while preserving masked coordinates; `record_tape=False` excludes projection from tape."""
        ne, na = self.num_elements, self.spec.num_actuated_joints
        wp.launch(
            clamp_joint_positions_kernel,
            dim=(ne, na),
            inputs=[
                self.q.reshape((ne, na)),
                self.clamp_q_limits,
                self.shape[1] if self.is_trajectory else 1,
                self.spec.num_actuated_joints + (6 if self.has_floating_base else 0),
                6 if self.has_floating_base else 0,
                tangent_mask,
                tangent_mask is not None,
            ],
            device=self.device,
            record_tape=record_tape,
        )
        self.invalidate()
        return self

    def copy_settings(self, other: "RobotState"):
        super().copy_settings(other)
        self.base_step_scale, self.clamp_q_on_integrate = other.base_step_scale, other.clamp_q_on_integrate
        self.clamp_q_limits, self.max_joint_step = other.clamp_q_limits, other.max_joint_step

    def settings_key(self) -> tuple:
        lims = None if self.clamp_q_limits is None else (self.clamp_q_limits.ptr, self.clamp_q_limits.shape)
        return (*super().settings_key(), self.base_step_scale, self.clamp_q_on_integrate, lims, self.max_joint_step)

    def clone(self) -> "RobotState":
        state = object.__new__(type(self))
        state.spec = self.spec
        state.q = wp.clone(self.q)
        state.T_world_base = wp.clone(self.T_world_base)
        for name in _CLONE_BUFFERS:
            if name in self.__dict__:
                setattr(state, name, wp.clone(self.__dict__[name]))
        state.has_floating_base, state.repeats = self.has_floating_base, self.repeats
        state.is_fk_computed = self.is_fk_computed
        state.is_motion_subspace_computed = self.is_motion_subspace_computed
        state.is_collision_spheres_computed = self.is_collision_spheres_computed
        state.is_capsules_computed = self.is_capsules_computed
        state.is_com_computed = self.is_com_computed
        state.base_step_scale = self.base_step_scale
        state.clamp_q_on_integrate = self.clamp_q_on_integrate
        state.clamp_q_limits, state.max_joint_step = self.clamp_q_limits, self.max_joint_step
        state.robot = self.robot
        state.spec_tensors = self.spec_tensors
        return state

    def view(self, batch_size: int, offset: int = 0) -> "RobotState":
        """Elements `offset` to `offset + batch_size` of every buffer, sharing storage."""
        state = object.__new__(type(self))
        state.spec = self.spec
        state.q = self.q[offset : offset + batch_size]
        state.T_world_base = self.T_world_base[offset : offset + batch_size]
        state._view_source = self
        for name in _CLONE_BUFFERS:
            if name in self.__dict__:
                buf = self.__dict__[name]  # com_world is already flat; everything else leads with the batch
                k = buf.shape[0] // self.batch_size
                setattr(state, name, buf[offset * k : (offset + batch_size) * k])
        state.has_floating_base, state.repeats = self.has_floating_base, self.repeats
        state.is_fk_computed = self.is_fk_computed
        state.is_motion_subspace_computed = self.is_motion_subspace_computed
        state.is_collision_spheres_computed = self.is_collision_spheres_computed
        state.is_capsules_computed = self.is_capsules_computed
        state.is_com_computed = self.is_com_computed
        state.base_step_scale = self.base_step_scale
        state.clamp_q_on_integrate = self.clamp_q_on_integrate
        state.clamp_q_limits, state.max_joint_step = self.clamp_q_limits, self.max_joint_step
        state.robot = self.robot
        state.spec_tensors = self.spec_tensors
        return state

    def flatten(self) -> "RobotState":
        """Zero-copy view folding the frame axis into the batch axis so per-pose kernels run unchanged."""
        if not self.is_trajectory:
            return self
        ne = self.num_elements
        state = object.__new__(type(self))
        state.spec = self.spec
        state.q = self.q.reshape((ne, self.q.shape[-1]))
        state.T_world_base = self.T_world_base.flatten()
        state._view_source = self
        for name in (*_CLONE_BUFFERS, "X_local"):
            buf = self.__dict__.get(name)
            if buf is not None:
                # com_world is already flat; everything else leads with (batch, frames)
                shape = (ne, *tuple(buf.shape[2:]))
                setattr(state, name, buf.reshape(shape) if tuple(buf.shape[:2]) == self.shape else buf)
        state.has_floating_base = self.has_floating_base
        state.is_fk_computed = self.is_fk_computed
        state.is_motion_subspace_computed = self.is_motion_subspace_computed
        state.is_collision_spheres_computed = self.is_collision_spheres_computed
        state.is_capsules_computed = self.is_capsules_computed
        state.is_com_computed = self.is_com_computed
        state.base_step_scale = self.base_step_scale
        state.clamp_q_on_integrate = self.clamp_q_on_integrate
        state.clamp_q_limits, state.max_joint_step = self.clamp_q_limits, self.max_joint_step
        state.robot = self.robot
        state.spec_tensors = self.spec_tensors
        return state

    def gather(self, indices: ArrayLike, out: Optional["RobotState"] = None, q_only: bool = True) -> "RobotState":
        num_gather = indices.shape[0]
        device = self.q.device
        requires_grad = self.q.requires_grad

        if out is None:
            new_shape = (num_gather, *self.q.shape[1:])
            q_placeholder = wp.empty(new_shape, dtype=wp.float32, device=device, requires_grad=requires_grad)
            if self.has_floating_base:
                T_world_base_placeholder = wp.empty(
                    new_shape[:-1], dtype=wp_vec7, device=device, requires_grad=requires_grad
                )
            else:
                T_world_base_placeholder = None
            out = type(self)(robot=self.robot, q=q_placeholder, T_world_base=T_world_base_placeholder)

        warp_gather(self.q, indices, out.q)
        warp_gather(self.T_world_base, indices, out.T_world_base)  # a fixed base, not optimized, travels too
        if not q_only:
            for name in _GATHER_BUFFERS:
                if name in ("T_world_joint", "T_world_link") or name in self.__dict__:
                    warp_gather(getattr(self, name), indices, getattr(out, name))

        out.has_floating_base = self.has_floating_base
        out.is_fk_computed = False if q_only else self.is_fk_computed
        out.is_motion_subspace_computed = False if q_only else self.is_motion_subspace_computed
        out.is_collision_spheres_computed = False if q_only else self.is_collision_spheres_computed
        out.is_capsules_computed = False if q_only else self.is_capsules_computed
        out.is_com_computed = False  # com_world is never gathered
        out.base_step_scale, out.clamp_q_on_integrate = self.base_step_scale, self.clamp_q_on_integrate
        out.clamp_q_limits, out.max_joint_step = self.clamp_q_limits, self.max_joint_step
        out.robot = self.robot
        out.spec_tensors = self.spec_tensors
        return out

    def accept(self, accept_mask: ArrayLike, proposed: "RobotState") -> "RobotState":
        """Optimized accept: copies q, and the forward kinematics this state already had (1 kernel)."""
        ne = self.num_elements
        na, nj, nl = self.spec.num_actuated_joints, self.spec.num_joints, self.spec.num_links
        epb = ne // self.batch_size
        floating = self.has_floating_base
        fk = self.is_fk_computed  # a stale state has none to keep fresh, so the copy is q (and a floating base)
        wp.launch(
            accept_state_forward_kinematics_kernel,
            dim=(ne, max(na, nj, nl) if fk else max(na, 1)),
            inputs=[
                accept_mask,
                proposed.q.reshape((ne, na)),
                self.q.reshape((ne, na)),
                proposed.T_world_base.flatten() if floating else None,
                self.T_world_base.flatten() if floating else None,
                proposed.T_world_joint.reshape((ne, nj)) if fk else None,
                self.T_world_joint.reshape((ne, nj)) if fk else None,
                proposed.T_world_link.reshape((ne, nl)) if fk else None,
                self.T_world_link.reshape((ne, nl)) if fk else None,
                epb,
            ],
            device=self.device,
        )
        self.is_motion_subspace_computed = False
        self.is_collision_spheres_computed = False
        self.is_capsules_computed = False
        self.is_com_computed = False
        return self


RobotCollisionState = RobotState
