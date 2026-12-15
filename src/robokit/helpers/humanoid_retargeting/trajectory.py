"""Whole-trajectory humanoid retargeting: one sparse LM solve over every frame of every clip at once."""

import copy
from typing import Any, Dict, Optional, Tuple, cast

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting._kernels import (
    compute_targets_kernel,
    pad_kernel,
    post_kernel,
    target_inputs,
    to_own_root,
)
from robokit.helpers.humanoid_retargeting.config import (
    HumanoidContext,
    HumanoidTrajectoryConfig,
    _resolve,
    _solve_robot,
)
from robokit.helpers.ik import IKSolver
from robokit.lie.se3 import se3_identity
from robokit.opt.optimizer import Context
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import resolve_device, wp_device_type, wp_vec7


class HumanoidTrajectoryRetargeter:
    """`HumanoidRetargeterOffline`'s problem with all frames coupled in one solve; call `warmup` once, then `solve`."""

    def __init__(
        self,
        config: HumanoidTrajectoryConfig,
        robot: Optional[Robot] = None,
        device: Optional[wp_device_type] = None,
        scene: Optional[WarpScene] = None,
    ) -> None:
        self.robot = robot if robot is not None else config.load_robot()
        self.config = config = _resolve(config, self.robot)
        self._robot, self._root = _solve_robot(config, self.robot)  # outputs move back to `robot`'s own root
        self._root_state: Optional[RobotState] = None
        self._wp_device = resolve_device(device)
        self._scene = scene  # what a `HumanoidContext.SCENE` term collides with, e.g. the floor
        needs = set().union(*(term.needs() for term in config.terms if term.active))
        self._hulls = config.hulls(self.robot) if HumanoidContext.HULLS in needs else None  # (the floor term's points)
        self._shape = None

        self.human_joint_names = config.human_joint_names
        self._targets = config.target_arrays(self.human_joint_names)
        self._num_targets = len(self._targets.joint_indices)

    def warmup(self, batch_size: int, num_frames: int, valid_lengths: Optional[np.ndarray] = None):
        """Build and cache all state for `(batch_size, num_frames)`; `valid_lengths` become the default lengths."""
        if batch_size < 1 or num_frames < 1:
            raise ValueError("batch_size and num_frames must be positive")
        shape = (batch_size, num_frames)
        if self._shape != shape:
            self._build(batch_size, num_frames)
        lengths = np.full(batch_size, num_frames) if valid_lengths is None else np.asarray(valid_lengths)
        self._default_valid_lengths_wp.assign(lengths.astype(np.int32))

    def _build(self, batch_size: int, num_frames: int):
        """Allocate the buffers, warm-start IK and trajectory solver of one shape."""
        self._shape = None
        robot, config = self._robot, self.config
        links = list(config.link_mapping)
        link_indices = [robot.spec.link_names.index(name) for name in links]
        flat = batch_size * num_frames
        dev = self._wp_device

        none = [wp.zeros(1, dtype=t, device=dev) for t in (wp.int32, wp.int32, wp.float32, wp.float32)]
        self._target_arrays_wp = [*target_inputs(self._targets, dev), *none]  # (no correspondence vectors)
        # float32 position slices for the position term, a wp_vec7 view of the same memory for the rest and IK
        self._target_buf_wp = wp.zeros((batch_size, num_frames, len(links), 7), dtype=wp.float32, device=dev)
        self._T_world_target_wp = wp.array(
            ptr=self._target_buf_wp.ptr, shape=(flat, len(links)), dtype=wp_vec7, device=dev, copy=False
        )
        # orientation terms follow the mapped targets; `target_overrides` move the positions and the warm start
        self._T_world_mapped_wp = wp.empty_like(self._T_world_target_wp)
        self._T_world_base_target_wp = wp.from_numpy(np.empty((flat, 7), np.float32), dtype=wp_vec7, device=dev)
        self._unused_vectors_wp = wp.zeros((flat, 1, 3), dtype=wp.float32, device=dev)
        lengths, heights = (
            np.full(batch_size, num_frames, np.int32),
            np.full(batch_size, config.human_height_assumption),
        )
        self._default_valid_lengths_wp = wp.from_numpy(lengths, dtype=wp.int32, device=dev)
        self._default_human_heights_wp = wp.from_numpy(heights.astype(np.float32), dtype=wp.float32, device=dev)
        limits = robot.spec.actuated_joint_limits.astype(np.float32)
        self._joint_limits_wp = wp.from_numpy(limits, dtype=wp.float32, device=dev)
        velocity_limits = (
            np.array(config.velocity_limit_override, dtype=np.float32)
            if config.velocity_limit_override is not None
            else robot.spec.actuated_joint_velocity_limits.astype(np.float32)
        )
        self._output_wp = wp.empty((batch_size, num_frames, 7 + robot.spec.num_actuated_joints), device=dev)
        self._no_smoothing_wp = wp.ones(1, dtype=wp.float32, device=dev)

        self._ik = IKSolver(self.config.warm_start, robot=robot, target_links=link_indices, device=dev)
        self._ik.warmup(flat)
        midrange = robot.spec.midrange_q.astype(np.float32)
        ik_init_q = wp.from_numpy(np.tile(midrange, (flat, 1)), dtype=wp.float32, device=dev)
        self._ik_init_state = robot.state(q=ik_init_q, T_world_base=self._T_world_base_target_wp)

        q_init = np.tile(midrange, (batch_size, num_frames, 1))
        self._state = robot.state(
            q=wp.from_numpy(q_init, dtype=wp.float32, device=dev),
            T_world_base=se3_identity(shape=(batch_size, num_frames), device=dev),
        )
        self._var = VarValues({VarKey.ROBOT: self._state})
        ctx = HumanoidContext
        context: Dict[Context, Any] = {
            ctx.TARGET_LINKS: link_indices,
            ctx.TARGETS: self._T_world_mapped_wp,
            ctx.TARGET_POSITIONS: self._target_buf_wp[:, :, :, 0:3],
            ctx.OVERRIDDEN_TARGETS: self._T_world_target_wp,
            ctx.VELOCITY_LIMITS: velocity_limits,
            ctx.STEP: config.velocity_limit_dt,
            ctx.SCENE: self._scene,
            ctx.HULLS: self._hulls,
        }
        self._terms = []
        for template in self.config.terms:
            if template.active:
                term = copy.copy(template)  # (resolved here, the config's template stays as is)
                term.resolve(self._var, context)
                if term.active:
                    term.init_buffers(dev)
                    term.set_valid_lengths(self._default_valid_lengths_wp)
                    self._terms.append(term)
        self._optimizer = self.config.solver.build(self._terms, dev)
        self._shape = (batch_size, num_frames)

    def solve(
        self,
        T_world_human: wp.array,
        valid_lengths: Optional[wp.array] = None,
        human_heights: Optional[wp.array] = None,
        *,
        out: Optional[wp.array] = None,
        target_overrides: Optional[Dict[str, np.ndarray]] = None,
    ) -> wp.array:
        """Retarget one padded `[B, T, J]` Warp trajectory batch of the shape `warmup` fixed.

        Args:
            T_world_human: Human joint transforms with shape `(batch, frames, joints)`.
            valid_lengths: Optional valid frame count for each padded batch element.
            human_heights: Optional human height in meters for each batch element.
            out: Optional caller-owned output with shape `(batch, frames, 7 + dofs)`.
            target_overrides: Optional `(batch, frames, 7)` tracks per robot link that move `TARGET_POSITIONS`.

        Returns:
            `out` when provided; otherwise a reusable helper-owned buffer overwritten by the next call.
        """
        # --- validate inputs ---
        if self._shape is None:
            raise RuntimeError("call warmup() before solve()")
        batch, length = cast(Tuple[int, int], self._shape)
        joints = len(self.human_joint_names)
        if T_world_human.shape != (batch, length, joints):
            raise ValueError(f"expected T_world_human shape {(batch, length, joints)}, got {T_world_human.shape}")
        lengths = self._default_valid_lengths_wp if valid_lengths is None else valid_lengths
        heights = self._default_human_heights_wp if human_heights is None else human_heights
        if lengths.shape != (batch,) or heights.shape != (batch,):
            raise ValueError(f"expected valid_lengths and human_heights of shape ({batch},)")

        # --- targets: one launch for every frame, then the overrides ---
        wp.launch(
            compute_targets_kernel,
            dim=(batch * length, self._num_targets + 1),
            inputs=[
                T_world_human.reshape((batch * length, joints)),
                heights,
                *self._target_arrays_wp,
                self._T_world_target_wp,
                self._T_world_base_target_wp,
                self._unused_vectors_wp,
                self._num_targets,
                0,
                self._targets.root_joint_index,
                self._targets.root_target_index,
                self._targets.root_scale,
                float(self.config.human_height_assumption),
                length,
            ],
            device=self._wp_device,
        )
        wp.copy(self._T_world_mapped_wp, self._T_world_target_wp)
        if target_overrides:
            target_names = list(self.config.link_mapping)
            targets = self._target_buf_wp.numpy()
            for name, track in target_overrides.items():
                if name not in target_names:
                    raise ValueError(f"unknown target link: {name}")
                if track.shape != (batch, length, 7):
                    raise ValueError(f"expected override {name!r} shape {(batch, length, 7)}, got {track.shape}")
                targets[:, :, target_names.index(name)] = track
            self._target_buf_wp.assign(targets)

        # --- per-frame IK seeds the trajectory ---
        ik_state = self._ik.solve(self._T_world_target_wp, init_state=self._ik_init_state)
        for term in self._terms:
            term.set_valid_lengths(lengths)
        wp.copy(self._state.q, ik_state.q.reshape((batch, length, self._robot.spec.num_actuated_joints)))
        wp.copy(self._state.T_world_base, self._T_world_base_target_wp.reshape((batch, length)))
        self._state.invalidate()

        # --- solve, then clamp and pack each frame as the stepping solver does ---
        optimized_var, _ = self._optimizer.solve(self._var)
        state = cast(RobotState, optimized_var.get(VarKey.ROBOT))
        dofs = self._robot.spec.num_actuated_joints
        starts = np.repeat(np.arange(batch) * length, length).astype(np.int32)
        ends = wp.from_numpy(starts + np.repeat(lengths.numpy(), length).astype(np.int32), device=self._wp_device)
        output = (self._output_wp if out is None else out).reshape((batch * length, 7 + dofs))
        wp.launch(
            post_kernel,
            dim=batch * length,
            inputs=[
                state.q.reshape((batch * length, dofs)),
                state.T_world_base.reshape((batch * length,)),
                wp.from_numpy(starts, device=self._wp_device),
                ends,
                self._no_smoothing_wp,
                self._joint_limits_wp,
            ],
            outputs=[output, output[:, 7:]],
            device=self._wp_device,
        )
        if self._robot is not self.robot:
            self._root_state = to_own_root(self._robot, self._root, output, self._root_state)
        wp.launch(pad_kernel, dim=output.shape, inputs=[ends], outputs=[output], device=self._wp_device)
        return self._output_wp if out is None else out

    def solve_numpy(
        self,
        T_world_human: np.ndarray,
        valid_lengths: Optional[np.ndarray] = None,
        human_heights: Optional[np.ndarray] = None,
        *,
        target_overrides: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Convert padded `[B, T, J, 7]` NumPy inputs, warm up for their shape, solve, and return a NumPy copy."""
        motions = np.ascontiguousarray(T_world_human, dtype=np.float32)
        if motions.ndim != 4 or motions.shape[-1] != 7 or motions.shape[2] != len(self.human_joint_names):
            raise ValueError(f"T_world_human must have shape [B, T, {len(self.human_joint_names)}, 7]")
        batch, length = motions.shape[:2]
        lengths = np.full(batch, length, np.int32) if valid_lengths is None else np.asarray(valid_lengths, np.int32)
        heights = (
            np.full(batch, self.config.human_height_assumption, np.float32)
            if human_heights is None
            else np.asarray(human_heights, np.float32)
        )
        if lengths.shape != (batch,) or not np.all((lengths >= 1) & (lengths <= length)):
            raise ValueError(f"valid_lengths must contain {batch} values in [1, {length}]")
        if heights.shape != (batch,) or np.any(heights <= 0):
            raise ValueError(f"human_heights must contain {batch} positive values")
        self.warmup(batch, length)
        output = self.solve(
            wp.from_numpy(motions, dtype=wp_vec7, device=self._wp_device),
            wp.from_numpy(lengths, dtype=wp.int32, device=self._wp_device),
            wp.from_numpy(heights, dtype=wp.float32, device=self._wp_device),
            target_overrides=target_overrides,
        )
        return output.numpy().copy()


__all__ = ["HumanoidTrajectoryRetargeter"]
